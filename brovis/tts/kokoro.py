from __future__ import annotations

import importlib
import logging
from datetime import datetime
from pathlib import Path

import numpy as np

from brovis.audio import require_pyaudio
from brovis.diagnostics import detect_vram_mb
from brovis.private_files import display_path, private_directory, private_open

SAMPLE_RATE = 24000
DEFAULT_MIN_FREE_VRAM_MB = 512


class KokoroUnavailableError(RuntimeError):
    pass


class KokoroTts:
    def __init__(
        self,
        *,
        model: str,
        voice: str,
        lang: str,
        device: str,
        speed: float,
        output: str,
        output_dir: str,
        min_free_vram_mb: int = DEFAULT_MIN_FREE_VRAM_MB,
    ):
        self.model = model
        self.voice = voice
        self.lang = lang
        self.device = device
        self.speed = speed
        self.output = output
        self.output_dir = Path(output_dir)
        self.min_free_vram_mb = min_free_vram_mb
        self._pipeline = None

    def load(self) -> None:
        if self._pipeline is not None:
            return
        self._apply_vram_preflight()
        try:
            kokoro = importlib.import_module("kokoro")
        except ModuleNotFoundError as exc:
            raise KokoroUnavailableError(
                "Kokoro TTS is not installed. Run `pip install kokoro>=0.9.4 "
                "soundfile` and install `espeak-ng`."
            ) from exc
        try:
            self._pipeline = self._create_pipeline(kokoro)
        except RuntimeError as exc:
            if self.device != "cuda":
                raise
            self._fallback_to_cpu(exc)
            self._pipeline = self._create_pipeline(kokoro)
        logging.info("Kokoro TTS loaded: model=%s device=%s", self.model, self.device)

    def synthesize(self, text: str) -> np.ndarray:
        self.load()
        try:
            return self._synthesize_loaded(text)
        except RuntimeError as exc:
            if self.device != "cuda":
                raise
            self._fallback_to_cpu(exc)
            self.load()
            return self._synthesize_loaded(text)

    def _synthesize_loaded(self, text: str) -> np.ndarray:
        chunks = []
        for result in self._pipeline(text, voice=self.voice, speed=self.speed):
            audio = result[-1]
            if audio is not None:
                chunks.append(np.asarray(audio, dtype=np.float32).reshape(-1))
        if not chunks:
            raise RuntimeError("Kokoro produced no audio.")
        return np.concatenate(chunks)

    def _create_pipeline(self, kokoro):
        kwargs = {"lang_code": self.lang, "repo_id": self.model}
        if self.device != "auto":
            kwargs["device"] = self.device
        return kokoro.KPipeline(**kwargs)

    def _fallback_to_cpu(self, exc: RuntimeError) -> None:
        logging.warning("Kokoro CUDA failed; retrying on CPU: %s", exc)
        self._pipeline = None
        self.device = "cpu"
        try:
            torch = importlib.import_module("torch")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except (ModuleNotFoundError, AttributeError):
            pass

    def _apply_vram_preflight(self) -> None:
        if self.device != "cuda" or self.min_free_vram_mb <= 0:
            return
        readings = detect_vram_mb()
        if not readings:
            logging.warning(
                "Could not read free VRAM before loading Kokoro; attempting CUDA."
            )
            return
        free_mb = max(reading["free_mb"] for reading in readings)
        if free_mb >= self.min_free_vram_mb:
            logging.info(
                "Kokoro CUDA preflight: free_vram=%s MiB threshold=%s MiB",
                free_mb,
                self.min_free_vram_mb,
            )
            return
        logging.warning(
            "Kokoro CUDA preflight found %s MiB free, below the %s MiB "
            "threshold; using CPU.",
            free_mb,
            self.min_free_vram_mb,
        )
        self.device = "cpu"

    def speak(self, text: str) -> Path | None:
        audio = self.synthesize(text)
        output_path = None
        if self.output in {"file", "both"}:
            output_path = self._write_audio(audio)
        if self.output in {"speaker", "both"}:
            self._play_audio(audio)
        return output_path

    def _write_audio(self, audio: np.ndarray) -> Path:
        try:
            soundfile = importlib.import_module("soundfile")
        except ModuleNotFoundError as exc:
            raise KokoroUnavailableError(
                "Saving Kokoro audio requires `soundfile`."
            ) from exc
        private_directory(self.output_dir)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        path = self.output_dir / f"assistant-{stamp}.wav"
        with private_open(path, "xb") as output:
            soundfile.write(output, audio, SAMPLE_RATE, format="WAV")
        logging.info("Saved assistant audio: %s", display_path(path))
        return path

    def _play_audio(self, audio: np.ndarray) -> None:
        pyaudio = require_pyaudio()
        player = pyaudio.PyAudio()
        stream = None
        try:
            stream = player.open(
                format=pyaudio.paFloat32,
                channels=1,
                rate=SAMPLE_RATE,
                output=True,
            )
            stream.write(audio.astype(np.float32, copy=False).tobytes())
        finally:
            if stream is not None:
                stream.stop_stream()
                stream.close()
            player.terminate()
