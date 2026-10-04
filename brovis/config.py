from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from dataclasses import fields


VALID_ASR_BACKENDS = ("kyutai", "parakeet", "whisper")
VALID_MODES = ("dictate", "command", "assistant", "hybrid")
VALID_LLM_BACKENDS = ("off", "openai-compatible", "ollama", "llama-cpp", "subprocess")
VALID_ASSISTANT_OUTPUTS = ("speak-log", "speak", "log", "type", "type-log", "all")
VALID_TTS_BACKENDS = ("off", "kokoro")
VALID_DEVICES = ("auto", "cuda", "cpu")


def env(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return value


def env_any(names: tuple[str, ...], default: str) -> str:
    for name in names:
        value = os.getenv(name)
        if value is not None and value != "":
            return value
    return default


@dataclass(slots=True)
class BrovisConfig:
    asr: str
    kyutai_ws_url: str
    kyutai_api_key: str
    kyutai_auto_server: bool
    kyutai_auto_server_stop: bool
    kyutai_config: str
    kyutai_ready_timeout: float
    kyutai_ready_interval: float
    kyutai_vad_head: int
    kyutai_vad_threshold: float
    kyutai_assistant_silence_sec: float
    kyutai_moshi_log_level: str
    kyutai_moshi_server_args: str
    parakeet_model: str
    parakeet_mode: str
    whisper_model: str
    whisper_language: str
    whisper_compute_type: str
    whisper_download_model: bool
    note_paste_delay_sec: float
    note_output: str
    asr_left_context_sec: float
    asr_chunk_sec: float
    asr_right_context_sec: float
    asr_device: str
    min_free_vram_streaming_mb: int
    mode: str
    assistant_word: str
    command_word: str
    no_wake_word: bool
    audio_device: str | None
    llm_backend: str
    llm_base_url: str
    llm_model: str
    llm_system_prompt: str
    llm_timeout_sec: float
    llm_max_tokens: int
    llm_temperature: float
    assistant_output: str
    tts: str
    tts_model: str
    tts_voice: str
    tts_lang: str
    tts_device: str
    tts_min_free_vram_mb: int
    tts_speed: float
    tts_output: str
    output_dir: str
    sample_rate: int
    frame_ms: int
    speech_threshold: float
    silence_sec: float
    min_utterance_sec: float
    max_utterance_sec: float


def add_common_run_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--asr", choices=VALID_ASR_BACKENDS, default=env("BROVIS_ASR", "kyutai"))
    parser.add_argument(
        "-x", "--whisper", dest="asr", action="store_const", const="whisper",
        help="Whisper Turbo notes: Space starts/pauses/resumes, Enter finishes",
    )
    parser.add_argument(
        "--whisper-model", default=env("BROVIS_WHISPER_MODEL", "large-v3-turbo"),
        help="Faster Whisper model name or local CTranslate2 model directory",
    )
    parser.add_argument(
        "--whisper-language", default=env("BROVIS_WHISPER_LANGUAGE", "en"),
        help="Spoken language code, or auto for language detection (default: en)",
    )
    parser.add_argument(
        "--whisper-compute-type", choices=("auto", "float16", "float32", "int8", "int8_float16"),
        default=env("BROVIS_WHISPER_COMPUTE_TYPE", "auto"),
        help="auto uses float16 on CUDA and int8 on CPU",
    )
    parser.add_argument(
        "--download-model", dest="whisper_download_model", action="store_true",
        help="Allow a one-time Whisper model download; otherwise use local files only",
    )
    parser.add_argument(
        "-d", "--paste-delay", dest="note_paste_delay_sec", type=float, metavar="SECONDS",
        default=float(env("BROVIS_NOTE_PASTE_DELAY_SEC", "2")),
        help="Whisper: seconds to select the destination after transcription (default: 2)",
    )
    parser.add_argument(
        "--note-output", choices=("type", "save"),
        default=env("BROVIS_NOTE_OUTPUT", "type"),
        help="Whisper: type into the focused window and save, or only save",
    )
    parser.add_argument(
        "--kyutai-ws-url",
        default=env_any(
            ("BROVIS_KYUTAI_WS_URL", "FROSHINE_KYUTAI_WS_URL"),
            "ws://127.0.0.1:8908/api/asr-streaming",
        ),
    )
    parser.add_argument(
        "--kyutai-api-key",
        default=env_any(("BROVIS_KYUTAI_API_KEY", "FROSHINE_KYUTAI_API_KEY"), "public_token"),
    )
    parser.add_argument(
        "--kyutai-auto-server",
        action=argparse.BooleanOptionalAction,
        default=env_any(("BROVIS_KYUTAI_AUTO_SERVER", "FROSHINE_AUTO_SERVER"), "1").lower()
        not in ("0", "false", "no"),
    )
    parser.add_argument(
        "--kyutai-auto-server-stop",
        action=argparse.BooleanOptionalAction,
        default=env_any(("BROVIS_KYUTAI_AUTO_SERVER_STOP", "FROSHINE_AUTO_SERVER_STOP"), "1").lower()
        not in ("0", "false", "no"),
    )
    parser.add_argument(
        "--kyutai-config",
        default=env_any(("BROVIS_KYUTAI_CONFIG", "FROSHINE_KYUTAI_CONFIG"), ""),
    )
    parser.add_argument(
        "--kyutai-ready-timeout",
        type=float,
        default=float(env_any(("BROVIS_KYUTAI_READY_TIMEOUT", "FROSHINE_MOSHI_READY_TIMEOUT"), "30")),
    )
    parser.add_argument(
        "--kyutai-ready-interval",
        type=float,
        default=float(env_any(("BROVIS_KYUTAI_READY_INTERVAL", "FROSHINE_MOSHI_READY_INTERVAL"), "0.5")),
    )
    parser.add_argument(
        "--kyutai-vad-head",
        type=int,
        default=int(env_any(("BROVIS_KYUTAI_VAD_HEAD", "FROSHINE_KYUTAI_VAD_HEAD"), "2")),
    )
    parser.add_argument(
        "--kyutai-vad-threshold",
        type=float,
        default=float(
            env_any(
                ("BROVIS_KYUTAI_VAD_THRESHOLD", "FROSHINE_KYUTAI_VAD_THRESHOLD"),
                "0.5",
            )
        ),
    )
    parser.add_argument(
        "--kyutai-assistant-silence-sec",
        type=float,
        default=float(env("BROVIS_KYUTAI_ASSISTANT_SILENCE_SEC", "1.2")),
        help="Sustained Kyutai semantic pause required to submit an assistant prompt",
    )
    parser.add_argument(
        "--kyutai-moshi-log-level",
        default=env_any(("BROVIS_KYUTAI_MOSHI_LOG_LEVEL", "FROSHINE_MOSHI_LOG_LEVEL"), "warn"),
    )
    parser.add_argument(
        "--kyutai-moshi-server-args",
        default=env_any(("BROVIS_KYUTAI_MOSHI_SERVER_ARGS", "FROSHINE_MOSHI_SERVER_ARGS"), ""),
    )
    parser.add_argument(
        "--parakeet-model",
        default=env("BROVIS_PARAKEET_MODEL", "nvidia/parakeet-unified-en-0.6b"),
    )
    parser.add_argument(
        "--parakeet-mode",
        choices=("streaming", "utterance", "offline"),
        default=env("BROVIS_PARAKEET_MODE", "utterance"),
    )
    parser.add_argument("--asr-left-context-sec", type=float, default=float(env("BROVIS_ASR_LEFT_CONTEXT_SEC", "5.6")))
    parser.add_argument("--asr-chunk-sec", type=float, default=float(env("BROVIS_ASR_CHUNK_SEC", "0.56")))
    parser.add_argument("--asr-right-context-sec", type=float, default=float(env("BROVIS_ASR_RIGHT_CONTEXT_SEC", "0.56")))
    parser.add_argument("--asr-device", choices=VALID_DEVICES, default=env("BROVIS_ASR_DEVICE", "auto"))
    parser.add_argument(
        "--min-free-vram-streaming-mb",
        type=int,
        default=int(env("BROVIS_MIN_FREE_VRAM_STREAMING_MB", "6000")),
        help="Minimum free CUDA VRAM after model load before enabling Parakeet streaming; use 0 to disable",
    )
    parser.add_argument("--mode", choices=VALID_MODES)
    parser.add_argument("--assistant-word", default=env("BROVIS_ASSISTANT_WORD", "ask"))
    parser.add_argument(
        "--word",
        dest="command_word",
        default=env_any(("BROVIS_COMMAND_WORD", "FROSHINE_COMMAND_WORD"), "flow"),
    )
    parser.add_argument(
        "--no-wake-word",
        action="store_true",
        default=env_any(
            ("BROVIS_REQUIRE_WAKE_WORD", "FROSHINE_REQUIRE_WAKE_WORD"),
            "1",
        ).lower()
        in ("0", "false", "no"),
    )
    parser.add_argument(
        "--device",
        dest="audio_device",
        default=env_any(("BROVIS_AUDIO_DEVICE", "FROSHINE_AUDIO_DEVICE"), "") or None,
    )
    parser.add_argument(
        "--llm",
        dest="llm_backend",
        choices=VALID_LLM_BACKENDS,
        default=env("BROVIS_LLM_BACKEND", "llama-cpp"),
    )
    parser.add_argument(
        "--llm-base-url",
        default=env("BROVIS_LLM_BASE_URL", "http://127.0.0.1:8001/v1"),
    )
    parser.add_argument("--llm-model", default=env("BROVIS_LLM_MODEL", "auto"))
    parser.add_argument("--llm-system-prompt", default=env("BROVIS_LLM_SYSTEM_PROMPT", "prompts/default_assistant.txt"))
    parser.add_argument("--llm-timeout-sec", type=float, default=float(env("BROVIS_LLM_TIMEOUT_SEC", "60")))
    parser.add_argument("--llm-max-tokens", type=int, default=int(env("BROVIS_LLM_MAX_TOKENS", "256")))
    parser.add_argument("--llm-temperature", type=float, default=float(env("BROVIS_LLM_TEMPERATURE", "0.4")))
    parser.add_argument("--assistant-output", choices=VALID_ASSISTANT_OUTPUTS, default=env("BROVIS_ASSISTANT_OUTPUT", "speak-log"))
    parser.add_argument(
        "--tts",
        choices=VALID_TTS_BACKENDS,
        default=env("BROVIS_TTS", "kokoro"),
    )
    parser.add_argument("--tts-model", default=env("BROVIS_TTS_MODEL", "hexgrad/Kokoro-82M"))
    parser.add_argument("--tts-voice", default=env("BROVIS_TTS_VOICE", "af_heart"))
    parser.add_argument("--tts-lang", default=env("BROVIS_TTS_LANG", "a"))
    parser.add_argument(
        "--tts-device",
        choices=VALID_DEVICES,
        default=env("BROVIS_TTS_DEVICE", "cuda"),
    )
    parser.add_argument(
        "--tts-min-free-vram-mb",
        type=int,
        default=int(env("BROVIS_TTS_MIN_FREE_VRAM_MB", "512")),
        help="Minimum free VRAM required before Kokoro attempts CUDA; use 0 to disable",
    )
    parser.add_argument("--tts-speed", type=float, default=float(env("BROVIS_TTS_SPEED", "1.0")))
    parser.add_argument("--tts-output", choices=("speaker", "file", "both"), default=env("BROVIS_TTS_OUTPUT", "speaker"))
    parser.add_argument(
        "--output-dir",
        help="Output directory; Whisper defaults to FROSHINE_OUTPUT_DIR, then BROVIS_OUTPUT_DIR, then outputs",
    )
    parser.add_argument("--sample-rate", type=int, default=int(env("BROVIS_SAMPLE_RATE", "16000")))
    parser.add_argument("--frame-ms", type=int, default=int(env("BROVIS_FRAME_MS", "20")))
    parser.add_argument("--speech-threshold", type=float, default=float(env("BROVIS_SPEECH_THRESHOLD", "0.012")))
    parser.add_argument("--silence-sec", type=float, default=float(env("BROVIS_SILENCE_SEC", "0.45")))
    parser.add_argument("--min-utterance-sec", type=float, default=float(env("BROVIS_MIN_UTTERANCE_SEC", "0.25")))
    parser.add_argument("--max-utterance-sec", type=float, default=float(env("BROVIS_MAX_UTTERANCE_SEC", "12.0")))


def config_from_args(args: argparse.Namespace) -> BrovisConfig:
    values = vars(args).copy()
    if values["mode"] is None:
        values["mode"] = "dictate" if values["asr"] == "whisper" else env("BROVIS_MODE", "dictate")
    if values["output_dir"] is None:
        names = ("BROVIS_OUTPUT_DIR",)
        if values["asr"] == "whisper":
            names = ("FROSHINE_OUTPUT_DIR", *names)
        values["output_dir"] = env_any(names, "outputs")
    return BrovisConfig(
        **{field.name: values[field.name] for field in fields(BrovisConfig)}
    )
