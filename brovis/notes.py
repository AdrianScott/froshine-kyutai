"""Record complete voice notes; pauses and spoken commands remain note content."""

from __future__ import annotations

import logging
import math
import os
import select
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import tty
import wave
from collections.abc import Callable
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from brovis.audio import (
    CAPTURE_FORMAT,
    CHANNELS,
    SAMPLE_WIDTH_BYTES,
    get_input_device_info,
    require_pyaudio,
)
from brovis.note_feedback import RecordingDisplay, file_only_logging, play_cue, status
from brovis.logging_utils import suppress_stderr
from brovis.private_files import display_path, private_directory, private_open
from brovis.automation import UnsupportedAutomationBackend, get_automation_backend


@contextmanager
def terminal_controls():
    """Read individual keys while retaining Ctrl+C and restoring terminal state."""
    fd = sys.stdin.fileno()
    previous = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd, termios.TCSANOW)
        yield
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, previous)


def read_control(timeout: float | None = None) -> str | None:
    """Return one key, an empty string on EOF, or None when no key is ready."""
    fd = sys.stdin.fileno()
    readable, _, _ = select.select([fd], [], [], timeout)
    if not readable:
        return None
    return os.read(fd, 1).decode("utf-8", errors="replace")


def wait_for_start() -> bool:
    status("MIC OFF — Press Space to start recording",
           "SPACE / ENTER  Start recording", "Q / Ctrl+C  Quit")
    try:
        while True:
            key = read_control()
            if key in {" ", "\n", "\r"}:
                return True
            if key in {"q", "Q", ""}:
                return False
    except KeyboardInterrupt:
        return False


def discard_pending_controls() -> None:
    """Discard keys queued during output, including accidental self-pastes."""
    if sys.stdin.isatty():
        termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)


class NoteTranscriber:
    """Transcribe only new audio at each pause, preserving the complete note."""

    def __init__(self, config, backend, audio_path: Path):
        self.config = config
        self.backend = backend
        self.audio_path = audio_path
        self.text_path = audio_path.with_suffix(".txt")
        self.processed_frames = 0
        self.transcript_created = False

    def flush(self) -> None:
        # The writer has stopped or acknowledged pause before this is called.
        with wave.open(str(self.audio_path), "rb") as recording:
            end_frame = recording.getnframes()
            if end_frame <= self.processed_frames:
                return
            status("TRANSCRIBING — MICROPHONE OFF", "Processing new audio; please wait.")
            if self.processed_frames == 0:
                event = self.backend.transcribe_file(str(self.audio_path))
            else:
                # Decode only the new portion; no text-prefix comparison or
                # retranscription that could duplicate earlier insertions.
                with tempfile.TemporaryDirectory(prefix="brovis-note-") as temp_dir:
                    segment_path = Path(temp_dir) / "segment.wav"
                    recording.setpos(self.processed_frames)
                    with private_open(segment_path, "xb") as raw, wave.open(raw, "wb") as segment:
                        segment.setparams(recording.getparams())
                        while frames := recording.readframes(16000):
                            segment.writeframes(frames)
                    event = self.backend.transcribe_file(str(segment_path))
        text = event.text.strip()
        mode = "a" if self.transcript_created else "x"
        with private_open(self.text_path, mode) as transcript:
            if text:
                transcript.write(text + "\n")
        self.transcript_created = True
        # Commit before output: interruption or output failure must not resend
        # already transcribed words on Enter after a pause.
        self.processed_frames = end_frame
        logging.info("Whisper note %s: %s", display_path(self.audio_path), event.metadata)
        print(text or "(No speech detected.)", flush=True)
        print(f"Transcript saved: {display_path(self.text_path)}", flush=True)
        if text and self.config.note_output == "type":
            self.insert_text(text)

    def insert_text(self, text: str) -> None:
        delay = self.config.note_paste_delay_sec
        status("INSERTING TEXT — MICROPHONE OFF",
               f"Inserting in {delay:g}s — click the destination text field now.",
               "Ctrl+C in this terminal cancels insertion.")
        try:
            time.sleep(delay)
            automation = get_automation_backend()
            if isinstance(automation, UnsupportedAutomationBackend):
                status("TEXT NOT INSERTED — TRANSCRIPT SAVED", "Text insertion is unavailable.")
                return
            automation.insert_text(text + " ")
            status("TEXT INSERTED — TRANSCRIPT SAVED",
                   "Return to this terminal to resume or start a note.")
        except KeyboardInterrupt:
            status("INSERTION CANCELED — TRANSCRIPT SAVED")
            raise
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            logging.error("Note insertion failed; transcript saved at %s: %s", display_path(self.text_path), exc)
            status("TEXT NOT INSERTED — TRANSCRIPT SAVED", str(exc), display_path(self.text_path))
        finally:
            discard_pending_controls()


def record_note(
    path: Path,
    preferred_device: str | None,
    *,
    sample_rate: int = 16000,
    frame_ms: int = 20,
    on_pause: Callable[[], None] | None = None,
) -> bool:
    """Save until Enter; Space pauses/resumes; q/Ctrl+C/EOF finish and exit.

    Capture runs in a background thread, independently of terminal input. Every
    written frame updates the WAV header, and normal/error exits close the file.
    Audio is never held in an unbounded in-memory note buffer. on_pause runs
    synchronously with capture stopped, before any subsequent resume is handled.
    """
    if sample_rate <= 0 or frame_ms <= 0:
        raise ValueError("--sample-rate and --frame-ms must be positive")
    pyaudio = require_pyaudio()
    device = get_input_device_info(preferred_device)
    if device is None:
        raise RuntimeError("No usable audio input device found.")
    frames_per_buffer = max(int(sample_rate * frame_ms / 1000), 1)
    with suppress_stderr():
        audio = pyaudio.PyAudio()
    stream = None
    stop = threading.Event()
    finished = threading.Event()
    recording_requested = threading.Event()
    recording_requested.set()
    state_changed = threading.Event()
    failures: list[Exception] = []
    exit_after = False
    captured_frames = 0
    peak = 0
    display = RecordingDisplay(str(device["name"]))
    try:
        play_cue("start")
        with suppress_stderr():
            stream = audio.open(
                format=CAPTURE_FORMAT,
                channels=CHANNELS,
                rate=sample_rate,
                input=True,
                input_device_index=int(device["index"]),
                frames_per_buffer=frames_per_buffer,
            )
        private_directory(path.parent)
        with private_open(path, "xb") as raw_file, wave.open(raw_file, "wb") as wav_file:
            wav_file.setnchannels(CHANNELS)
            wav_file.setsampwidth(SAMPLE_WIDTH_BYTES)
            wav_file.setframerate(sample_rate)

            def capture() -> None:
                nonlocal captured_frames, peak
                try:
                    while not stop.is_set():
                        if not recording_requested.is_set():
                            # Only the capture thread controls PortAudio. Confirm
                            # the stopped stream before displaying Paused.
                            stream.stop_stream()
                            state_changed.set()
                            while not recording_requested.wait(0.1):
                                if stop.is_set():
                                    return
                            if stop.is_set():
                                return
                            stream.start_stream()
                            state_changed.set()
                        # Report overflows rather than silently saving incomplete speech.
                        frame = stream.read(frames_per_buffer, exception_on_overflow=True)
                        wav_file.writeframes(frame)
                        raw_file.flush()
                        captured_frames += len(frame) // SAMPLE_WIDTH_BYTES
                        peak = max(
                            (abs(sample[0]) for sample in struct.iter_unpack("<h", frame)),
                            default=0,
                        )
                except Exception as exc:
                    failures.append(exc)
                finally:
                    finished.set()

            worker = threading.Thread(target=capture, name="voice-note-capture", daemon=True)
            worker.start()
            pause_callback_active = False
            try:
                display.update(captured_frames, sample_rate, peak)
                recording = True
                while not finished.is_set():
                    if recording:
                        display.update(captured_frames, sample_rate, peak)
                    key = read_control(0.1)
                    if key in {"\n", "\r", "q", "Q", ""}:
                        exit_after = key in {"q", "Q", ""}
                        break
                    if key == " ":
                        state_changed.clear()
                        if recording:
                            recording_requested.clear()
                        else:
                            play_cue("start")
                            recording_requested.set()
                        while not state_changed.wait(0.1):
                            if finished.is_set():
                                break
                        if finished.is_set():
                            break
                        recording = not recording
                        if recording:
                            display = RecordingDisplay(str(device["name"]))
                            display.update(captured_frames, sample_rate, peak)
                        else:
                            play_cue("pause")
                            status("Ⅱ PAUSED — MICROPHONE OFF",
                                   "SPACE  Resume recording", "ENTER  Finish note", "Q  Save note and quit")
                            if on_pause is not None:
                                pause_callback_active = True
                                on_pause()
                                pause_callback_active = False
                                status("Ⅱ PAUSED — MICROPHONE OFF",
                                       "Return to this terminal.", "SPACE  Resume recording",
                                       "ENTER  Finish note    Q  Save note and quit")
            except KeyboardInterrupt:
                if pause_callback_active:
                    raise
                exit_after = True
            finally:
                stop.set()
                recording_requested.set()
                worker.join()
            if failures:
                raise RuntimeError(f"Microphone recording failed: {failures[0]}") from failures[0]
    finally:
        try:
            if stream is not None:
                try:
                    stream.stop_stream()
                finally:
                    stream.close()
        finally:
            audio.terminate()
    play_cue("finish")
    status("RECORDING FINISHED — MICROPHONE OFF", "Saving note and processing any remaining audio…")
    return exit_after


def run_voice_notes(config, backend) -> int:
    """Save every recording and transcript; never route note text as commands."""
    if not sys.stdin.isatty():
        raise RuntimeError("Voice notes need an interactive terminal for keyboard controls.")
    if config.sample_rate <= 0 or config.frame_ms <= 0:
        raise ValueError("--sample-rate and --frame-ms must be positive")
    if not math.isfinite(config.note_paste_delay_sec) or config.note_paste_delay_sec < 0:
        raise ValueError("--paste-delay must be a finite, non-negative number of seconds")
    print(f"Loading Whisper {display_path(backend.model_name)}…", flush=True)
    backend.load()
    output_dir = Path(config.output_dir).expanduser()
    print(f"Voice notes: {backend.device}; saving audio and text in {display_path(output_dir)}")
    with terminal_controls(), file_only_logging():
        return voice_note_session(config, backend, output_dir)


def voice_note_session(config, backend, output_dir: Path) -> int:
    while wait_for_start():
        stem = datetime.now().strftime("%Y-%m-%d-whisper-%H%M%S-%f")
        audio_path = output_dir / f"{stem}.wav"
        transcriber = NoteTranscriber(config, backend, audio_path)
        try:
            exit_after = record_note(
                audio_path, config.audio_device,
                sample_rate=config.sample_rate, frame_ms=config.frame_ms,
                on_pause=transcriber.flush,
            )
            print(f"Audio saved: {display_path(audio_path)}", flush=True)
            transcriber.flush()
            if not transcriber.transcript_created:
                private_open(transcriber.text_path, "x").close()
            status("NOTE COMPLETE — AUDIO AND TRANSCRIPT SAVED",
                   f"Audio: {display_path(audio_path)}", f"Transcript: {display_path(transcriber.text_path)}")
        except BaseException:
            status("NOTE INTERRUPTED — MICROPHONE OFF",
                   "See the error below. Retained audio can be transcribed again.")
            if audio_path.exists():
                print(f"Recording retained: {display_path(audio_path)}", file=sys.stderr)
            raise
        if exit_after:
            return 0
    return 0
