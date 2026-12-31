from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from brovis.asr.base import AsrEvent
from brovis.diagnostics import log_vram
from brovis.private_files import display_path, private_directory
from brovis.logging_utils import quiet_nemo, suppress_stderr


class ParakeetUnavailableError(RuntimeError):
    pass


class ParakeetAsr:
    name = "parakeet"

    def __init__(self, model_name: str, device: str = "auto"):
        self.model_name = model_name
        self.device = self._resolve_device(device)
        self._model = None

    @staticmethod
    def _resolve_device(device: str) -> str:
        try:
            import torch
        except Exception:
            if device == "cuda":
                raise ParakeetUnavailableError(
                    "CUDA was requested but PyTorch could not be imported."
                )
            return "cpu"
        if device == "cuda" and not torch.cuda.is_available():
            raise ParakeetUnavailableError(
                "CUDA was requested but PyTorch does not see a CUDA device."
            )
        if device != "auto":
            return device
        return "cuda" if torch.cuda.is_available() else "cpu"

    @staticmethod
    def configure_runtime_environment() -> None:
        cache = Path(os.getenv("XDG_CACHE_HOME") or Path.home() / ".cache") / "brovis"
        for key, folder in (("NUMBA_CACHE_DIR", "numba"), ("MPLCONFIGDIR", "matplotlib")):
            location = os.environ.setdefault(key, str(cache / folder))
            private_directory(Path(location))

    def load(self) -> None:
        if self._model is not None:
            return
        self.configure_runtime_environment()
        try:
            with suppress_stderr(self._quiet_dependencies()):
                from nemo.collections.asr import models as nemo_asr_models
        except Exception as exc:
            raise ParakeetUnavailableError(
                "Parakeet ASR requires NeMo. Install optional dependencies with "
                "`pip install -r requirements.txt`."
            ) from exc

        log_vram("before_asr_load")
        started_at = time.monotonic()
        with quiet_nemo(self._quiet_dependencies()), suppress_stderr(
            self._quiet_dependencies()
        ):
            model = self._load_pretrained_model(nemo_asr_models)
        try:
            model = model.to(self.device)
        except Exception as exc:
            raise ParakeetUnavailableError(
                f"Failed to move Parakeet model to device {self.device!r}. "
                "Try `--asr-device cpu` or free GPU memory."
            ) from exc
        model.eval()
        self._model = model
        log_vram("after_asr_load")
        self.load_seconds = time.monotonic() - started_at

    @staticmethod
    def _quiet_dependencies() -> bool:
        return os.getenv("BROVIS_VERBOSE_DEPS", "0").lower() not in (
            "1",
            "true",
            "yes",
        )

    def _load_pretrained_model(self, nemo_asr_models):
        class_names = (
            "EncDecRNNTBPEModel",
            "EncDecHybridRNNTCTCBPEModel",
            "EncDecHybridRNNTCTCBPEModelWithPrompt",
            "EncDecMultiTaskModel",
            "EncDecCTCModelBPE",
        )
        errors: list[str] = []
        for class_name in class_names:
            model_class = getattr(nemo_asr_models, class_name, None)
            if model_class is None:
                continue
            try:
                return self._load_with_model_class(model_class)
            except Exception as exc:
                errors.append(f"{class_name}: {exc}")
        detail = "\n".join(errors) if errors else "No compatible NeMo ASR model classes found."
        raise ParakeetUnavailableError(
            f"Failed to load {display_path(self.model_name)!r} with supported NeMo ASR classes.\n{detail}"
        )

    def _load_with_model_class(self, model_class):
        if self._prefers_normalized_config():
            return self._load_with_normalized_config(model_class)
        try:
            return model_class.from_pretrained(model_name=self.model_name)
        except Exception as exc:
            if "att_chunk_context_size" not in str(exc):
                raise
            return self._load_with_normalized_config(model_class, exc)

    def _prefers_normalized_config(self) -> bool:
        return "parakeet-unified" in self.model_name.lower()

    def _load_with_normalized_config(self, model_class, original_exc: Exception | None = None):
        try:
            from nemo.collections.asr.modules import ConformerEncoder

            cfg = model_class.from_pretrained(
                model_name=self.model_name,
                return_config=True,
            )
            removed = self._normalize_encoder_context(cfg)
            removed += self._ensure_transcribe_dataset_configs(cfg)
            removed += self._remove_incompatible_config_keys(cfg)
            removed += self._remove_unsupported_encoder_keys(
                cfg,
                set(self._callable_parameter_names(ConformerEncoder.__init__)),
            )
            if not removed and original_exc is not None:
                raise original_exc
            model_file = model_class.from_pretrained(
                model_name=self.model_name,
                return_model_file=True,
            )
            return model_class.restore_from(
                restore_path=model_file,
                override_config_path=cfg,
            )
        except Exception as exc:
            raise ParakeetUnavailableError(
                "NeMo rejected the Parakeet config key `att_chunk_context_size`, "
                "and the compatibility retry with a normalized config also failed. "
                "This usually means the installed NeMo package and the downloaded "
                "Parakeet checkpoint config are out of sync."
            ) from exc

    @classmethod
    def _remove_incompatible_config_keys(cls, cfg: Any) -> int:
        removed = 0
        if cls._mapping_contains(cfg, "att_chunk_context_size"):
            cls._mapping_pop(cfg, "att_chunk_context_size")
            removed += 1
        for value in cls._mapping_values(cfg):
            if cls._is_mapping(value):
                removed += cls._remove_incompatible_config_keys(value)
            elif isinstance(value, list):
                for item in value:
                    if cls._is_mapping(item):
                        removed += cls._remove_incompatible_config_keys(item)
        return removed

    @classmethod
    def _normalize_encoder_context(cls, cfg: Any) -> int:
        if not cls._mapping_contains(cfg, "encoder"):
            return 0
        encoder = cfg["encoder"]
        if not cls._is_mapping(encoder):
            return 0
        changed = 0
        if encoder.get("att_context_style") == "chunked_limited_with_rc":
            encoder["att_context_style"] = "chunked_limited"
            changed += 1
        if cls._mapping_contains(encoder, "att_chunk_context_size"):
            context_size = cls._context_size_from_chunk_context(
                encoder["att_chunk_context_size"]
            )
            if context_size is not None:
                encoder["att_context_size"] = context_size
                changed += 1
        return changed

    @classmethod
    def _ensure_transcribe_dataset_configs(cls, cfg: Any) -> int:
        changed = 0
        for key in ("validation_ds", "test_ds"):
            if not cls._mapping_contains(cfg, key):
                continue
            if cfg[key] is None:
                cfg[key] = {}
                changed += 1
        return changed

    @staticmethod
    def _context_size_from_chunk_context(value: Any) -> list[int] | None:
        try:
            left_contexts = list(value[0])
            right_contexts = list(value[1])
        except (IndexError, TypeError):
            return None
        if not left_contexts or not right_contexts:
            return None
        return [int(max(left_contexts)), int(max(right_contexts))]

    @classmethod
    def _remove_unsupported_encoder_keys(cls, cfg: Any, allowed_keys: set[str]) -> int:
        if not cls._mapping_contains(cfg, "encoder"):
            return 0
        encoder = cfg["encoder"]
        if not cls._is_mapping(encoder):
            return 0
        allowed = set(allowed_keys)
        allowed.add("_target_")
        removed = 0
        for key in list(encoder.keys()):
            if key not in allowed:
                cls._mapping_pop(encoder, key)
                removed += 1
        return removed

    @staticmethod
    def _callable_parameter_names(callable_obj) -> list[str]:
        import inspect

        return list(inspect.signature(callable_obj).parameters)

    @staticmethod
    def _is_mapping(value: Any) -> bool:
        return hasattr(value, "keys") and hasattr(value, "__getitem__")

    @staticmethod
    def _mapping_contains(value: Any, key: str) -> bool:
        try:
            return key in value
        except TypeError:
            return False

    @staticmethod
    def _mapping_pop(value: Any, key: str) -> Any:
        try:
            return value.pop(key)
        except Exception:
            del value[key]

    @classmethod
    def _mapping_values(cls, value: Any) -> list[Any]:
        if not cls._is_mapping(value):
            return []
        values = []
        for key in list(value.keys()):
            try:
                values.append(value[key])
            except Exception:
                continue
        return values

    def transcribe_file(self, path: str) -> AsrEvent:
        audio_path = Path(path).expanduser()
        if not audio_path.exists():
            raise FileNotFoundError(display_path(audio_path))
        self.load()
        started_at = time.monotonic()
        with quiet_nemo(self._quiet_dependencies()), suppress_stderr(
            self._quiet_dependencies()
        ):
            result = self._model.transcribe(
                [str(audio_path)],
                batch_size=1,
                use_lhotse=False,
                verbose=False,
            )
        text = self._extract_text(result)
        return AsrEvent(
            text=text,
            is_final=True,
            metadata={
                "backend": self.name,
                "model": self.model_name,
                "device": self.device,
                "elapsed_sec": time.monotonic() - started_at,
                "load_sec": getattr(self, "load_seconds", None),
            },
        )

    def transcribe_samples(self, samples) -> AsrEvent:
        self.load()
        started_at = time.monotonic()
        with quiet_nemo(self._quiet_dependencies()), suppress_stderr(
            self._quiet_dependencies()
        ):
            result = self._model.transcribe(
                samples,
                batch_size=1,
                use_lhotse=False,
                verbose=False,
            )
        text = self._extract_text(result)
        return AsrEvent(
            text=text,
            is_final=True,
            metadata={
                "backend": self.name,
                "model": self.model_name,
                "device": self.device,
                "elapsed_sec": time.monotonic() - started_at,
                "load_sec": getattr(self, "load_seconds", None),
                "input": "samples",
            },
        )

    def create_streaming_session(
        self,
        *,
        chunk_sec: float | None = None,
        left_context_sec: float | None = None,
    ):
        self.load()
        self.configure_streaming(
            chunk_sec=chunk_sec,
            left_context_sec=left_context_sec,
        )
        return ParakeetStreamingSession(self)

    def configure_streaming(
        self,
        *,
        chunk_sec: float | None = None,
        left_context_sec: float | None = None,
    ) -> None:
        if self._model is None or chunk_sec is None:
            return
        encoder = self._model.encoder
        encoded_step_sec = max(float(getattr(encoder, "subsampling_factor", 8)) * 0.01, 0.01)
        chunk_steps = max(int(round(chunk_sec / encoded_step_sec)), 1)
        left_chunks = None
        if left_context_sec is not None and chunk_sec > 0:
            left_chunks = max(int(round(left_context_sec / chunk_sec)), 1)
        with quiet_nemo(self._quiet_dependencies()), suppress_stderr(
            self._quiet_dependencies()
        ):
            encoder.setup_streaming_params(
                chunk_size=chunk_steps,
                shift_size=chunk_steps,
                left_chunks=left_chunks,
            )

    @staticmethod
    def _extract_text(result) -> str:
        if result is None:
            return ""
        if isinstance(result, str):
            return result.strip()
        if isinstance(result, (list, tuple)):
            if not result:
                return ""
            return ParakeetAsr._extract_text(result[0])
        if hasattr(result, "text"):
            return str(result.text).strip()
        return str(result).strip()


class ParakeetStreamingSession:
    def __init__(self, backend: ParakeetAsr):
        self.backend = backend
        self.model = backend._model
        self.stream_id = -1
        self.cache_last_channel = None
        self.cache_last_time = None
        self.cache_last_channel_len = None
        self.previous_hypotheses = None
        self.previous_pred_out = None
        self.step_num = 0
        self.last_text = ""
        self._buffer = self._create_buffer()
        self._init_cache()

    def _create_buffer(self):
        with quiet_nemo(self.backend._quiet_dependencies()), suppress_stderr(
            self.backend._quiet_dependencies()
        ):
            from nemo.collections.asr.parts.utils.streaming_utils import (
                CacheAwareStreamingAudioBuffer,
            )

            return CacheAwareStreamingAudioBuffer(model=self.model)

    def _init_cache(self) -> None:
        self.cache_last_channel, self.cache_last_time, self.cache_last_channel_len = (
            self.model.encoder.get_initial_cache_state(batch_size=1)
        )

    def add_samples(self, samples) -> AsrEvent | None:
        started_at = time.monotonic()
        with quiet_nemo(self.backend._quiet_dependencies()), suppress_stderr(
            self.backend._quiet_dependencies()
        ):
            _, _, self.stream_id = self._buffer.append_audio(
                samples,
                stream_id=self.stream_id,
            )
            if self.stream_id < 0:
                self.stream_id = 0
            latest_text = None
            for chunk_audio, chunk_lengths in self._buffer:
                drop_extra = (
                    self.model.encoder.streaming_cfg.drop_extra_pre_encoded
                    if self.step_num != 0
                    else 0
                )
                result = self.model.conformer_stream_step(
                    processed_signal=chunk_audio,
                    processed_signal_length=chunk_lengths,
                    cache_last_channel=self.cache_last_channel,
                    cache_last_time=self.cache_last_time,
                    cache_last_channel_len=self.cache_last_channel_len,
                    keep_all_outputs=self._buffer.is_buffer_empty(),
                    previous_hypotheses=self.previous_hypotheses,
                    previous_pred_out=self.previous_pred_out,
                    drop_extra_pre_encoded=drop_extra,
                    return_transcription=True,
                    return_log_probs=False,
                )
                (
                    self.previous_pred_out,
                    transcribed,
                    self.cache_last_channel,
                    self.cache_last_time,
                    self.cache_last_channel_len,
                    self.previous_hypotheses,
                ) = result
                latest_text = ParakeetAsr._extract_text(transcribed)
                self.step_num += 1

        if latest_text is None or latest_text == self.last_text:
            return None
        previous = self.last_text
        self.last_text = latest_text
        delta = latest_text[len(previous) :] if latest_text.startswith(previous) else latest_text
        return AsrEvent(
            text=latest_text,
            is_final=False,
            metadata={
                "backend": self.backend.name,
                "model": self.backend.model_name,
                "device": self.backend.device,
                "elapsed_sec": time.monotonic() - started_at,
                "delta": delta,
                "input": "stream",
            },
        )
