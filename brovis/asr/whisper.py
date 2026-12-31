"""Optional, local Faster Whisper transcription for complete voice notes."""

from __future__ import annotations

import importlib
import logging
import os
import time
from pathlib import Path

from brovis.asr.base import AsrEvent
from brovis.private_files import display_path


class WhisperUnavailableError(RuntimeError):
    pass


class WhisperAsr:
    name = "whisper"

    def __init__(
        self,
        model_name: str = "large-v3-turbo",
        device: str = "auto",
        *,
        language: str = "en",
        compute_type: str = "auto",
        allow_download: bool = False,
    ):
        self.model_name = model_name
        self.device = device
        self.language = None if language == "auto" else language
        self.compute_type = compute_type
        self.allow_download = allow_download
        self._model = None

    @staticmethod
    def require_runtime():
        # Set these before importing dependencies: ONNX Runtime can otherwise
        # emit an initialization event before its telemetry API can be called.
        os.environ["ORT_DISABLE_TELEMETRY"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        try:
            onnxruntime = importlib.import_module("onnxruntime")
            onnxruntime.disable_telemetry_events()
            return importlib.import_module("faster_whisper")
        except (ImportError, OSError) as exc:
            raise WhisperUnavailableError(
                "Whisper requires optional dependencies: "
                "pip install -r requirements-whisper.txt"
            ) from exc

    def load(self) -> None:
        if self._model is not None:
            return
        runtime = self.require_runtime()
        try:
            if self.device == "auto":
                ctranslate2 = importlib.import_module("ctranslate2")
                self.device = "cuda" if ctranslate2.get_cuda_device_count() else "cpu"
            if self.compute_type == "auto":
                self.compute_type = "float16" if self.device == "cuda" else "int8"
            model_name = str(Path(self.model_name).expanduser())
            self._model = runtime.WhisperModel(
                model_name,
                device=self.device,
                compute_type=self.compute_type,
                local_files_only=not self.allow_download,
            )
        except Exception as exc:
            raise WhisperUnavailableError(
                f"Could not load Whisper {display_path(self.model_name)!r}: {exc}\n"
                "For first-time setup, add --download-model (downloads model weights). "
                "For GPU runtime errors, try --asr-device cpu or check CUDA/cuDNN."
            ) from exc
        logging.info(
            "Whisper loaded: model=%s device=%s compute_type=%s",
            display_path(self.model_name), self.device, self.compute_type,
        )

    def transcribe_file(self, path: str) -> AsrEvent:
        audio_path = Path(path).expanduser()
        if not audio_path.is_file():
            raise FileNotFoundError(display_path(audio_path))
        self.load()
        started_at = time.monotonic()
        try:
            segments, info = self._model.transcribe(
                str(audio_path),
                language=self.language,
                task="transcribe",
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
            )
            # Inference is lazy: exhaust the generator before measuring elapsed time.
            text = " ".join(segment.text.strip() for segment in segments).strip()
        except Exception as exc:
            raise WhisperUnavailableError(f"Whisper transcription failed: {exc}") from exc
        return AsrEvent(
            text=text,
            metadata={
                "backend": self.name,
                "model": display_path(self.model_name),
                "device": self.device,
                "language": info.language,
                "elapsed_sec": time.monotonic() - started_at,
            },
        )
