import contextlib
import os
import pty
import tempfile
import termios
import threading
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from brovis.asr.base import AsrEvent
from brovis.asr.whisper import WhisperAsr, WhisperUnavailableError
from brovis.cli import build_parser, cmd_run, cmd_transcribe, main
from brovis.config import config_from_args
from brovis.notes import NoteTranscriber, read_control, record_note, run_voice_notes, terminal_controls, wait_for_start


class WhisperBackendTests(unittest.TestCase):
    def test_local_only_load_is_lazy_and_reused_with_cpu_int8(self):
        runtime = mock.Mock()
        ctranslate = mock.Mock()
        ctranslate.get_cuda_device_count.return_value = 0
        with mock.patch(
            "brovis.asr.whisper.importlib.import_module",
            side_effect=lambda name: runtime if name == "faster_whisper" else ctranslate,
        ):
            backend = WhisperAsr()
            runtime.WhisperModel.assert_not_called()
            backend.load()
            backend.load()
        runtime.WhisperModel.assert_called_once_with(
            "large-v3-turbo", device="cpu", compute_type="int8", local_files_only=True,
        )

    def test_download_requires_explicit_opt_in(self):
        runtime = mock.Mock()
        with mock.patch.object(WhisperAsr, "require_runtime", return_value=runtime):
            WhisperAsr(device="cuda", allow_download=True).load()
        runtime.WhisperModel.assert_called_once_with(
            "large-v3-turbo", device="cuda", compute_type="float16", local_files_only=False,
        )

    def test_telemetry_is_disabled_before_any_runtime_import(self):
        runtime = mock.Mock()

        def import_runtime(name):
            self.assertEqual(os.environ["ORT_DISABLE_TELEMETRY"], "1")
            self.assertEqual(os.environ["HF_HUB_DISABLE_TELEMETRY"], "1")
            return runtime

        with (
            mock.patch.dict(os.environ, {"ORT_DISABLE_TELEMETRY": "0"}),
            mock.patch("brovis.asr.whisper.importlib.import_module", side_effect=import_runtime),
        ):
            WhisperAsr.require_runtime()
        runtime.disable_telemetry_events.assert_called_once()

    def test_missing_runtime_has_install_instructions(self):
        with mock.patch(
            "brovis.asr.whisper.importlib.import_module", side_effect=ImportError("missing"),
        ):
            with self.assertRaisesRegex(WhisperUnavailableError, "requirements-whisper.txt"):
                WhisperAsr().load()

    def test_complete_file_consumes_all_segments_and_preserves_literal_commands(self):
        backend = WhisperAsr(language="auto")
        backend._model = mock.Mock()
        consumed = []

        def segments():
            for text in (" Flow enter.", " More thoughts after a long pause."):
                consumed.append(text)
                yield SimpleNamespace(text=text)

        backend._model.transcribe.return_value = (segments(), SimpleNamespace(language="en"))
        with tempfile.NamedTemporaryFile(suffix=".wav") as audio:
            event = backend.transcribe_file(audio.name)
        self.assertEqual(len(consumed), 2)
        self.assertEqual(event.text, "Flow enter. More thoughts after a long pause.")
        options = backend._model.transcribe.call_args.kwargs
        self.assertIsNone(options["language"])
        self.assertTrue(options["vad_filter"])
        self.assertFalse(options["condition_on_previous_text"])
        self.assertEqual(options["task"], "transcribe")

    def test_errors_during_lazy_inference_are_reported(self):
        def broken_segments():
            yield SimpleNamespace(text="partial")
            raise RuntimeError("GPU ran out of memory")

        backend = WhisperAsr()
        backend._model = mock.Mock()
        backend._model.transcribe.return_value = (broken_segments(), SimpleNamespace(language="en"))
        with tempfile.NamedTemporaryFile() as audio:
            with self.assertRaisesRegex(WhisperUnavailableError, "out of memory"):
                backend.transcribe_file(audio.name)


class WhisperCliTests(unittest.TestCase):
    def setUp(self):
        env = mock.patch.dict(os.environ, {}, clear=True)
        env.start()
        self.addCleanup(env.stop)

    def test_short_flag_selects_turbo_without_changing_kyutai_default(self):
        parser = build_parser()
        self.assertEqual(config_from_args(parser.parse_args(["run"])).asr, "kyutai")
        config = config_from_args(parser.parse_args(["run", "-x"]))
        self.assertEqual(config.asr, "whisper")
        self.assertEqual(config.whisper_model, "large-v3-turbo")
        self.assertFalse(config.whisper_download_model)

    def test_short_top_level_command_routes_to_notes_without_automation(self):
        with (
            mock.patch("brovis.cli.load_dotenv"),
            mock.patch("brovis.cli.PrivateFileHandler"),
            mock.patch("brovis.cli.logging.basicConfig"),
            mock.patch("brovis.cli.run_voice_notes", return_value=0) as notes,
            mock.patch("brovis.cli.cmd_run_kyutai") as kyutai,
            mock.patch("brovis.cli.get_automation_backend") as automation,
        ):
            self.assertEqual(main(["-x"]), 0)
        self.assertEqual(notes.call_args.args[0].asr, "whisper")
        kyutai.assert_not_called()
        automation.assert_not_called()

    def test_whisper_file_logging_respects_environment_and_cli(self):
        with (
            mock.patch.dict(os.environ, {"BROVIS_FILE_LOGGING": "0"}),
            mock.patch("brovis.cli.load_dotenv"),
            mock.patch("brovis.cli.PrivateFileHandler") as handler,
            mock.patch("brovis.cli.logging.basicConfig"),
            mock.patch("brovis.cli.run_voice_notes", return_value=0) as notes,
        ):
            self.assertEqual(main(["-x"]), 0)
            handler.assert_not_called()
            self.assertEqual(main(["-x", "--file-logging"]), 0)
            handler.assert_called_once_with("brovis_commands.log")
            self.assertEqual(notes.call_count, 2)

    def test_notes_use_kyutai_directory_and_explicit_override(self):
        with mock.patch.dict(os.environ, {
            "FROSHINE_OUTPUT_DIR": "/tmp/kyutai-notes",
            "BROVIS_OUTPUT_DIR": "/tmp/tts",
        }):
            parser = build_parser()
            whisper = config_from_args(parser.parse_args(["run", "-x"]))
            regular = config_from_args(parser.parse_args(["run"]))
            override = config_from_args(parser.parse_args(["run", "-x", "--output-dir", "/tmp/override"]))
        self.assertEqual(whisper.output_dir, "/tmp/kyutai-notes")
        self.assertEqual(regular.output_dir, "/tmp/tts")
        self.assertEqual(override.output_dir, "/tmp/override")

    def test_file_transcription_dispatches_to_whisper(self):
        args = build_parser().parse_args(["transcribe", "-x", "note.wav"])
        backend = mock.Mock()
        backend.transcribe_file.return_value = AsrEvent("hello")
        with (
            mock.patch("brovis.cli.build_whisper_backend", return_value=backend),
            mock.patch("builtins.print") as output,
        ):
            self.assertEqual(cmd_transcribe(args), 0)
        backend.transcribe_file.assert_called_once_with("note.wav")
        output.assert_called_once_with("hello")

    def test_command_mode_is_rejected_before_recording(self):
        args = build_parser().parse_args(["run", "-x", "--mode", "command"])
        with mock.patch("brovis.cli.run_voice_notes") as notes, mock.patch("sys.stderr"):
            self.assertEqual(cmd_run(args), 2)
        notes.assert_not_called()

    def test_whisper_shortcut_does_not_inherit_assistant_mode(self):
        with mock.patch.dict(os.environ, {"BROVIS_MODE": "assistant"}):
            parser = build_parser()
            self.assertEqual(config_from_args(parser.parse_args(["run", "-x"])).mode, "dictate")
            self.assertEqual(config_from_args(parser.parse_args(["run"])).mode, "assistant")

    def test_note_output_delay_defaults_and_overrides(self):
        parser = build_parser()
        config = config_from_args(parser.parse_args(["run", "-x"]))
        self.assertEqual(config.note_paste_delay_sec, 2.0)
        self.assertEqual(config.note_output, "type")
        with mock.patch.dict(os.environ, {"BROVIS_NOTE_PASTE_DELAY_SEC": "1.5"}):
            parser = build_parser()
            self.assertEqual(config_from_args(parser.parse_args(["run", "-x"])).note_paste_delay_sec, 1.5)
            config = config_from_args(parser.parse_args(["run", "-x", "--paste-delay", "0.5", "--note-output", "save"]))
        self.assertEqual(config.note_paste_delay_sec, 0.5)
        self.assertEqual(config.note_output, "save")


class VoiceNoteRecordingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "note.wav"
        self.audio = mock.Mock()
        self.stream = self.audio.open.return_value
        runtime = mock.Mock()
        runtime.PyAudio.return_value = self.audio
        patches = [
            mock.patch("brovis.notes.play_cue"),
            mock.patch("brovis.notes.require_pyaudio", return_value=runtime),
            mock.patch("brovis.notes.get_input_device_info", return_value={"name": "test mic", "index": 3}),
            mock.patch("brovis.notes.suppress_stderr", side_effect=lambda: contextlib.nullcontext()),
            mock.patch("brovis.notes.sys.stdin"),
            mock.patch("builtins.print"),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def run_recording(self, *, interrupt=False, eof=False):
        # More than the old 12-second limit, with a long silence in the middle.
        chunks = [b"\x01\x00" * 320] * 250 + [b"\x00\x00" * 320] * 200 + [b"\x02\x00" * 320] * 250
        source = iter(chunks)
        drained = threading.Event()

        def read(*args, **kwargs):
            try:
                return next(source)
            except StopIteration:
                drained.set()
                return b""

        def wait_for_input(*args):
            self.assertTrue(drained.wait(3), "capture did not finish")
            if interrupt:
                raise KeyboardInterrupt
            return "" if eof else "\n"

        self.stream.read.side_effect = read
        with (
            mock.patch("brovis.notes.read_control", side_effect=wait_for_input),
        ):
            stopped = record_note(self.path, "test mic")
        with wave.open(str(self.path), "rb") as recording:
            self.assertEqual(recording.getframerate(), 16000)
            self.assertEqual(recording.getnchannels(), 1)
            self.assertEqual(recording.readframes(recording.getnframes()), b"".join(chunks))
        self.stream.close.assert_called_once()
        self.audio.terminate.assert_called_once()
        return stopped

    def test_start_and_finish_sounds_surround_capture(self):
        def cue(kind):
            if kind == "start":
                self.audio.open.assert_not_called()
            elif kind == "finish":
                self.stream.close.assert_called_once()
            else:
                self.fail(f"Unexpected cue {kind}")

        with mock.patch("brovis.notes.play_cue", side_effect=cue) as sound:
            self.run_recording()
        self.assertEqual(sound.call_args_list, [mock.call("start"), mock.call("finish")])

    def test_pause_and_resume_sounds_play_while_capture_is_stopped(self):
        def cue(kind):
            if kind == "pause" or (kind == "start" and self.stream.stop_stream.called):
                self.stream.stop_stream.assert_called_once()
                self.stream.start_stream.assert_not_called()
                count = self.stream.read.call_count
                threading.Event().wait(0.02)
                self.assertEqual(self.stream.read.call_count, count)

        with mock.patch("brovis.notes.play_cue", side_effect=cue) as sound:
            self.exercise_pause()
        self.assertEqual(sound.call_args_list, [mock.call("start"), mock.call("pause"),
                                               mock.call("start"), mock.call("finish")])

    def test_enter_saves_all_audio_including_long_pauses(self):
        self.assertFalse(self.run_recording())

    def test_ctrl_c_preserves_complete_wav_and_requests_exit(self):
        self.assertTrue(self.run_recording(interrupt=True))

    def test_terminal_eof_finalizes_recording(self):
        self.assertTrue(self.run_recording(eof=True))

    def test_device_failure_preserves_readable_partial_recording(self):
        self.stream.read.side_effect = [b"\x01\x00" * 320, OSError("device disconnected")]
        with mock.patch("brovis.notes.read_control", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "device disconnected"):
                record_note(self.path, None)
        with wave.open(str(self.path), "rb") as recording:
            self.assertEqual(recording.getnframes(), 320)
        self.audio.terminate.assert_called_once()

    def exercise_pause(self, finish_while_paused=None, on_pause=None):
        first_read = threading.Event()
        resumed_read = threading.Event()
        resumed = threading.Event()
        self.stream.start_stream.side_effect = resumed.set

        def read(*args, **kwargs):
            if not first_read.is_set():
                first_read.set()
                return b"\x01\x00" * 320
            if resumed.is_set() and not resumed_read.is_set():
                resumed_read.set()
                return b"\x02\x00" * 320
            return b""

        keys = iter((" ", finish_while_paused or " ", "\n"))

        def control(*args):
            self.assertTrue(first_read.wait(3))
            key = next(keys)
            if self.stream.stop_stream.called and not resumed.is_set():
                count = self.stream.read.call_count
                size = self.path.stat().st_size
                # Capture must stay stopped while the user is taking a break.
                self.assertFalse(resumed_read.wait(0.03))
                self.assertEqual(self.stream.read.call_count, count)
                self.assertEqual(self.path.stat().st_size, size)
            if resumed.is_set():
                self.assertTrue(resumed_read.wait(3))
            return key

        self.stream.read.side_effect = read
        with mock.patch("brovis.notes.read_control", side_effect=control):
            result = record_note(self.path, None, on_pause=on_pause)
        with wave.open(str(self.path), "rb") as recording:
            expected = b"\x01\x00" * 320
            if finish_while_paused is None:
                expected += b"\x02\x00" * 320
            self.assertEqual(recording.readframes(recording.getnframes()), expected)
        return result

    def test_pause_stops_capture_and_resume_continues_same_wav(self):
        def transcribe_pause():
            self.stream.stop_stream.assert_called_once()
            self.stream.start_stream.assert_not_called()
            with wave.open(str(self.path), "rb") as audio:
                self.assertEqual(audio.getnframes(), 320)

        callback = mock.Mock(side_effect=transcribe_pause)
        self.assertFalse(self.exercise_pause(on_pause=callback))
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        callback.assert_called_once()
        self.stream.start_stream.assert_called_once()

    def test_interrupted_pause_transcription_exits_without_retrying(self):
        callback = mock.Mock(side_effect=KeyboardInterrupt)
        with self.assertRaises(KeyboardInterrupt):
            self.exercise_pause(on_pause=callback)
        callback.assert_called_once()
        self.stream.close.assert_called_once()
        with wave.open(str(self.path), "rb") as audio:
            self.assertEqual(audio.getnframes(), 320)

    def test_enter_finishes_a_paused_note_without_resuming_microphone(self):
        self.assertFalse(self.exercise_pause(finish_while_paused="\n"))
        self.stream.start_stream.assert_not_called()

    def test_quit_from_pause_keeps_audio_without_resuming(self):
        self.assertTrue(self.exercise_pause(finish_while_paused="q"))
        self.stream.start_stream.assert_not_called()

    def test_existing_recording_is_never_overwritten(self):
        self.path.write_bytes(b"keep me")
        with self.assertRaises(FileExistsError):
            record_note(self.path, None)
        self.assertEqual(self.path.read_bytes(), b"keep me")
        self.audio.terminate.assert_called_once()


class VoiceNoteSessionTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.config = SimpleNamespace(
            output_dir=self.directory.name, audio_device="mic", sample_rate=16000, frame_ms=20,
            note_paste_delay_sec=2.0, note_output="save",
        )
        self.backend = mock.Mock(model_name="large-v3-turbo", device="cpu")
        self.backend.transcribe_file.return_value = AsrEvent("Flow enter. Save this idea.")
        for patch in (
            mock.patch("brovis.notes.terminal_controls", side_effect=contextlib.nullcontext),
            mock.patch("brovis.notes.wait_for_start", return_value=True),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    @staticmethod
    def fake_record(path, *args, **kwargs):
        with wave.open(str(path), "wb") as recording:
            recording.setnchannels(1)
            recording.setsampwidth(2)
            recording.setframerate(16000)
            recording.writeframes(b"\x01\x00" * 16000)
        return True

    def test_audio_and_matching_literal_transcript_are_saved(self):
        with (
            mock.patch("brovis.notes.sys.stdin.isatty", return_value=True),
            mock.patch("brovis.notes.record_note", side_effect=self.fake_record),
            mock.patch("builtins.print"),
        ):
            self.assertEqual(run_voice_notes(self.config, self.backend), 0)
        audio = list(Path(self.directory.name).glob("*.wav"))
        self.assertEqual(len(audio), 1)
        self.assertEqual(audio[0].with_suffix(".txt").read_text(), "Flow enter. Save this idea.\n")
        self.backend.transcribe_file.assert_called_once_with(str(audio[0]))

    def test_failed_or_interrupted_inference_keeps_original_audio(self):
        for error in (WhisperUnavailableError("failed"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__):
                self.backend.transcribe_file.side_effect = error
                with (
                    mock.patch("brovis.notes.sys.stdin.isatty", return_value=True),
                    mock.patch("brovis.notes.record_note", side_effect=self.fake_record),
                    mock.patch("builtins.print"),
                ):
                    with self.assertRaises(type(error)):
                        run_voice_notes(self.config, self.backend)
        self.assertEqual(len(list(Path(self.directory.name).glob("*.wav"))), 2)
        self.assertEqual(list(Path(self.directory.name).glob("*.txt")), [])

    def test_noninteractive_input_fails_before_model_load(self):
        with mock.patch("brovis.notes.sys.stdin.isatty", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "interactive terminal"):
                run_voice_notes(self.config, self.backend)
        self.backend.load.assert_not_called()

    def test_invalid_paste_delays_fail_before_model_load(self):
        for delay in (-1, float("inf"), float("nan")):
            with self.subTest(delay=delay):
                self.config.note_paste_delay_sec = delay
                with mock.patch("brovis.notes.sys.stdin.isatty", return_value=True):
                    with self.assertRaisesRegex(ValueError, "--paste-delay"):
                        run_voice_notes(self.config, self.backend)
        self.backend.load.assert_not_called()

    def test_quitting_initial_idle_state_never_opens_microphone_or_creates_files(self):
        with (
            mock.patch("brovis.notes.sys.stdin.isatty", return_value=True),
            mock.patch("brovis.notes.wait_for_start", return_value=False),
            mock.patch("brovis.notes.record_note") as record,
            mock.patch("builtins.print"),
        ):
            self.assertEqual(run_voice_notes(self.config, self.backend), 0)
        record.assert_not_called()
        self.assertEqual(list(Path(self.directory.name).iterdir()), [])

    def test_returns_to_idle_after_finishing_each_note(self):
        def finish(path, *args, **kwargs):
            self.fake_record(path)
            return False

        with (
            mock.patch("brovis.notes.sys.stdin.isatty", return_value=True),
            mock.patch("brovis.notes.wait_for_start", side_effect=[True, False]) as start,
            mock.patch("brovis.notes.record_note", side_effect=finish) as record,
            mock.patch("builtins.print"),
        ):
            self.assertEqual(run_voice_notes(self.config, self.backend), 0)
        self.assertEqual(start.call_count, 2)
        record.assert_called_once()


class NoteInsertionTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "note.wav"
        self.backend = mock.Mock()
        self.config = SimpleNamespace(note_output="type", note_paste_delay_sec=2.0)
        self.transcriber = NoteTranscriber(self.config, self.backend, self.path)
        self.automation = mock.Mock()
        for patch in (
            mock.patch("brovis.notes.get_automation_backend", return_value=self.automation),
            mock.patch("brovis.notes.discard_pending_controls"),
            mock.patch("builtins.print"),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def write_audio(self, samples=b"\x01\x00" * 320):
        with wave.open(str(self.path), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(samples)

    def test_pause_resume_finish_transcribes_and_inserts_each_audio_portion_once(self):
        chunks = [b"\x01\x00" * 320, b"\x02\x00" * 640]
        seen_audio = []

        def transcribe(path):
            with wave.open(path, "rb") as audio:
                seen_audio.append(audio.readframes(audio.getnframes()))
            return AsrEvent(["First thought.", "Second thought."][len(seen_audio) - 1])

        self.backend.transcribe_file.side_effect = transcribe
        with mock.patch("brovis.notes.time.sleep") as delay:
            with self.path.open("wb") as raw, wave.open(raw, "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(16000)
                for chunk in chunks:
                    audio.writeframes(chunk)
                    raw.flush()
                    self.transcriber.flush()
            # Enter immediately after the last pause must not resend anything.
            self.transcriber.flush()
        self.assertEqual(seen_audio, chunks)
        self.assertEqual(self.path.with_suffix(".txt").stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.path.with_suffix(".txt").read_text(), "First thought.\nSecond thought.\n")
        self.assertEqual(self.automation.insert_text.call_args_list, [
            mock.call("First thought. "), mock.call("Second thought. "),
        ])
        self.assertEqual(delay.call_args_list, [mock.call(2.0), mock.call(2.0)])

    def test_transcript_saved_before_delay_and_target_chosen_after_delay(self):
        self.write_audio()
        self.backend.transcribe_file.return_value = AsrEvent("hello")
        focused_window = ["recording terminal"]

        def focus_destination(seconds):
            self.assertEqual(self.path.with_suffix(".txt").read_text(), "hello\n")
            self.automation.insert_text.assert_not_called()
            focused_window[0] = "editor"

        def insert(text):
            self.assertEqual(focused_window[0], "editor")

        self.automation.insert_text.side_effect = insert
        with mock.patch("brovis.notes.time.sleep", side_effect=focus_destination):
            self.transcriber.flush()
        self.automation.insert_text.assert_called_once_with("hello ")

    def test_canceling_delay_preserves_transcript_without_resending_on_finish(self):
        self.write_audio()
        self.backend.transcribe_file.return_value = AsrEvent("keep this")
        with mock.patch("brovis.notes.time.sleep", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.transcriber.flush()
        self.transcriber.flush()
        self.automation.insert_text.assert_not_called()
        self.backend.transcribe_file.assert_called_once()
        self.assertEqual(self.path.with_suffix(".txt").read_text(), "keep this\n")

    def test_save_only_and_silence_never_insert_or_wait(self):
        for text, output in (("saved note", "save"), ("", "type")):
            with self.subTest(text=text):
                self.path.with_suffix(".txt").unlink(missing_ok=True)
                self.write_audio()
                self.backend.transcribe_file.return_value = AsrEvent(text)
                self.config.note_output = output
                transcriber = NoteTranscriber(self.config, self.backend, self.path)
                with mock.patch("brovis.notes.time.sleep") as delay:
                    transcriber.flush()
                delay.assert_not_called()
        self.automation.insert_text.assert_not_called()

    def test_failed_insertion_keeps_saved_text_and_does_not_retry_on_finish(self):
        self.write_audio()
        self.backend.transcribe_file.return_value = AsrEvent("recover this")
        self.automation.insert_text.side_effect = OSError("display unavailable")
        with mock.patch("brovis.notes.time.sleep"), self.assertLogs(level="ERROR"):
            self.transcriber.flush()
        self.transcriber.flush()
        self.automation.insert_text.assert_called_once()
        self.assertEqual(self.path.with_suffix(".txt").read_text(), "recover this\n")


class TerminalControlTests(unittest.TestCase):
    def test_idle_ignores_other_keys_until_explicit_start_or_quit(self):
        for key, starts in ((" ", True), ("\n", True), ("q", False), ("", False)):
            with (
                self.subTest(key=key),
                mock.patch("brovis.notes.read_control", side_effect=["z", key]),
                mock.patch("builtins.print"),
            ):
                self.assertEqual(wait_for_start(), starts)

    def test_terminal_restored_after_interruption(self):
        master, slave = pty.openpty()
        try:
            previous = termios.tcgetattr(slave)
            with os.fdopen(os.dup(slave)) as terminal, mock.patch("brovis.notes.sys.stdin", terminal):
                with self.assertRaises(KeyboardInterrupt):
                    with terminal_controls():
                        current = termios.tcgetattr(slave)
                        self.assertFalse(current[3] & termios.ICANON)
                        self.assertFalse(current[3] & termios.ECHO)
                        self.assertTrue(current[3] & termios.ISIG)
                        os.write(master, b" ")
                        self.assertEqual(read_control(0.5), " ")
                        raise KeyboardInterrupt
                self.assertEqual(termios.tcgetattr(slave), previous)
        finally:
            os.close(master)
            os.close(slave)


if __name__ == "__main__":
    unittest.main()
