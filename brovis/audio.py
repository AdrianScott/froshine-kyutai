from __future__ import annotations

import logging
import os
import wave
import importlib
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from brovis.logging_utils import suppress_stderr

CHANNELS = 1
CAPTURE_FORMAT = 8  # pyaudio.paInt16
SAMPLE_WIDTH_BYTES = 2


class MissingAudioDependency(RuntimeError):
    pass


def require_pyaudio():
    try:
        return importlib.import_module("pyaudio")
    except ModuleNotFoundError as exc:
        raise MissingAudioDependency(
            "PyAudio is required for microphone capture. Install it with "
            "`pip install pyaudio` after installing PortAudio headers, e.g. "
            "`sudo apt install portaudio19-dev python3-dev`."
        ) from exc


def get_input_device_info(preferred: str | None, list_only: bool = False):
    pyaudio = require_pyaudio()
    with suppress_stderr(os.getenv("BROVIS_AUDIO_DEBUG", "0").lower() not in ("1", "true", "yes")):
        audio = pyaudio.PyAudio()

    def device_dict(index: int):
        info = audio.get_device_info_by_index(index)
        info["index"] = index
        return info

    try:
        if list_only:
            for index in range(audio.get_device_count()):
                try:
                    info = device_dict(index)
                except Exception:
                    continue
                if info.get("maxInputChannels", 0) <= 0:
                    continue
                print(
                    f"{index}: {info['name']} "
                    f"(inputs={info['maxInputChannels']}, rate={info['defaultSampleRate']})"
                )
            return None

        selected = None
        if preferred:
            try:
                if preferred.isdigit():
                    info = device_dict(int(preferred))
                else:
                    info = None
                    for index in range(audio.get_device_count()):
                        candidate = device_dict(index)
                        if preferred.lower() in candidate["name"].lower():
                            info = candidate
                            break
                if info and info.get("maxInputChannels", 0) > 0:
                    selected = info
                    logging.info("Using configured input device: %s", info["name"])
            except Exception as exc:
                logging.warning("Error using configured device '%s': %s", preferred, exc)

        if not selected:
            try:
                with suppress_stderr():
                    info = audio.get_default_input_device_info()
                info["index"] = int(info.get("index", 0))
                if info.get("maxInputChannels", 0) > 0:
                    selected = info
                    logging.info("Using system default input device: %s", info["name"])
            except Exception as exc:
                logging.warning("Could not get system default input device: %s", exc)

        if not selected:
            for index in range(audio.get_device_count()):
                try:
                    info = device_dict(index)
                except Exception:
                    continue
                if info.get("maxInputChannels", 0) > 0:
                    selected = info
                    logging.info("Using first available input device: %s", info["name"])
                    break
        return selected
    finally:
        audio.terminate()


def env_audio_device() -> str | None:
    return os.getenv("BROVIS_AUDIO_DEVICE")


def rms_float32(frame: bytes) -> float:
    if not frame:
        return 0.0
    samples = np.frombuffer(frame, dtype=np.int16)
    if samples.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(samples.astype(np.float32) / 32768.0))))


def write_wav(path: Path, frames: list[bytes], sample_rate: int) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(SAMPLE_WIDTH_BYTES)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(b"".join(frames))


def frames_to_float32(frames: list[bytes]) -> np.ndarray:
    if not frames:
        return np.array([], dtype=np.float32)
    samples = np.frombuffer(b"".join(frames), dtype=np.int16)
    return samples.astype(np.float32) / 32768.0


def iter_microphone_utterances(
    preferred_device: str | None,
    *,
    sample_rate: int,
    frame_ms: int,
    speech_threshold: float,
    silence_sec: float,
    min_utterance_sec: float,
    max_utterance_sec: float,
) -> Iterator[tuple[np.ndarray, float]]:
    pyaudio = require_pyaudio()
    device_info = get_input_device_info(preferred_device)
    if not device_info:
        raise RuntimeError("No usable audio input device found.")

    frames_per_buffer = max(int(sample_rate * frame_ms / 1000), 1)
    silence_frames_needed = max(int(silence_sec * 1000 / frame_ms), 1)
    min_frames_needed = max(int(min_utterance_sec * 1000 / frame_ms), 1)
    max_frames_allowed = max(int(max_utterance_sec * 1000 / frame_ms), min_frames_needed)
    pre_roll_frames = max(int(0.25 * 1000 / frame_ms), 1)

    with suppress_stderr():
        audio = pyaudio.PyAudio()
    stream = None
    try:
        with suppress_stderr():
            stream = audio.open(
                format=CAPTURE_FORMAT,
                channels=CHANNELS,
                rate=sample_rate,
                input=True,
                input_device_index=int(device_info["index"]),
                frames_per_buffer=frames_per_buffer,
            )
        logging.info(
            "Listening on %s at %s Hz; speech_threshold=%s silence_sec=%s",
            device_info["name"],
            sample_rate,
            speech_threshold,
            silence_sec,
        )
        print(f"Listening on {device_info['name']} at {sample_rate} Hz. Press Ctrl+C to stop.")

        pre_roll: list[bytes] = []
        utterance: list[bytes] = []
        silence_count = 0
        in_speech = False

        while True:
            try:
                frame = stream.read(frames_per_buffer, exception_on_overflow=False)
            except OSError as exc:
                logging.warning("Audio read failed: %s", exc)
                continue

            level = rms_float32(frame)
            if not in_speech:
                pre_roll.append(frame)
                if len(pre_roll) > pre_roll_frames:
                    pre_roll.pop(0)
                if level >= speech_threshold:
                    in_speech = True
                    utterance = list(pre_roll)
                    silence_count = 0
                continue

            utterance.append(frame)
            if level < speech_threshold:
                silence_count += 1
            else:
                silence_count = 0

            should_flush = (
                silence_count >= silence_frames_needed
                and len(utterance) >= min_frames_needed
            ) or len(utterance) >= max_frames_allowed
            if not should_flush:
                continue

            if len(utterance) >= min_frames_needed:
                duration_sec = len(utterance) * frame_ms / 1000.0
                yield frames_to_float32(utterance), duration_sec

            utterance = []
            pre_roll = []
            silence_count = 0
            in_speech = False
    finally:
        if stream is not None:
            stream.stop_stream()
            stream.close()
        audio.terminate()


def iter_microphone_frames(
    preferred_device: str | None,
    *,
    sample_rate: int,
    frame_ms: int,
) -> Iterator[tuple[np.ndarray, float]]:
    pyaudio = require_pyaudio()
    device_info = get_input_device_info(preferred_device)
    if not device_info:
        raise RuntimeError("No usable audio input device found.")

    frames_per_buffer = max(int(sample_rate * frame_ms / 1000), 1)
    audio = None
    stream = None
    with suppress_stderr():
        audio = pyaudio.PyAudio()
    try:
        with suppress_stderr():
            stream = audio.open(
                format=CAPTURE_FORMAT,
                channels=CHANNELS,
                rate=sample_rate,
                input=True,
                input_device_index=int(device_info["index"]),
                frames_per_buffer=frames_per_buffer,
            )
        logging.info("Streaming from %s at %s Hz", device_info["name"], sample_rate)
        print(f"Streaming from {device_info['name']} at {sample_rate} Hz. Press Ctrl+C to stop.")

        while True:
            try:
                frame = stream.read(frames_per_buffer, exception_on_overflow=False)
            except OSError as exc:
                logging.warning("Audio read failed: %s", exc)
                continue
            yield frames_to_float32([frame]), frame_ms / 1000.0
    finally:
        if stream is not None:
            stream.stop_stream()
            stream.close()
        if audio is not None:
            audio.terminate()
