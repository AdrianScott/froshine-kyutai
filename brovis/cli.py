from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import time

from dotenv import load_dotenv

from brovis.assistant import AssistantSession
from brovis.assistant_output import output_assistant_response
from brovis.asr.kyutai import KyutaiAsr
from brovis.asr.parakeet import ParakeetAsr, ParakeetUnavailableError
from brovis.asr.whisper import WhisperAsr, WhisperUnavailableError
from brovis.audio import (
    MissingAudioDependency,
    env_audio_device,
    get_input_device_info,
    iter_microphone_frames,
    iter_microphone_utterances,
)
from brovis.automation import get_automation_backend
from brovis.commands import CommandConfig, CommandParser, normalize_word
from brovis.config import add_common_run_args, config_from_args
from brovis.diagnostics import detect_vram_mb
from brovis.logging_utils import add_file_logging_argument
from brovis.notes import run_voice_notes
from brovis.private_files import PrivateFileHandler, display_path
from brovis.router import Router
from brovis.tts.kokoro import KokoroTts, KokoroUnavailableError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="brovis", description="Brovis v2 voice runtime",
        epilog=(
            "Whisper shortcut: python -m brovis -x [-d SECONDS]. "
            "-d / --paste-delay sets the insertion delay (default: 2 seconds). "
            "Use --note-output save to disable insertion, or --download-model "
            "for first-time setup. Full Whisper options: python -m brovis -x -h."
        ),
    )
    parser.add_argument("--log-level", default="INFO", choices=("DEBUG", "INFO", "WARNING", "ERROR"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    devices = subparsers.add_parser("devices", help="List available audio input devices")
    devices.set_defaults(func=cmd_devices)

    doctor = subparsers.add_parser("doctor", help="Check model/runtime compatibility")
    add_common_run_args(doctor)
    doctor.add_argument(
        "--load-model",
        action="store_true",
        help="Also load the full ASR model; slower and uses GPU/CPU memory",
    )
    doctor.add_argument(
        "--check-llm",
        action="store_true",
        help="Check the configured OpenAI-compatible LLM endpoint and model",
    )
    doctor.set_defaults(func=cmd_doctor)

    transcribe = subparsers.add_parser("transcribe", help="Transcribe an audio file")
    add_common_run_args(transcribe)
    transcribe.add_argument("file", help="Audio file to transcribe")
    transcribe.set_defaults(func=cmd_transcribe)

    run = subparsers.add_parser("run", help="Run the v2 microphone runtime")
    add_common_run_args(run)
    run.add_argument("--list-devices", action="store_true", help="List input devices and exit")
    run.set_defaults(func=cmd_run)
    for command in (doctor, transcribe, run):
        add_file_logging_argument(command)
    return parser


def cmd_devices(args: argparse.Namespace) -> int:
    try:
        get_input_device_info(env_audio_device(), list_only=True)
        return 0
    except MissingAudioDependency as exc:
        print(str(exc), file=sys.stderr)
        return 2


def cmd_transcribe(args: argparse.Namespace) -> int:
    config = config_from_args(args)
    if config.asr not in {"parakeet", "whisper"}:
        print("File transcription supports --asr parakeet or -x (Whisper).", file=sys.stderr)
        return 2
    try:
        backend = (
            build_whisper_backend(config) if config.asr == "whisper"
            else ParakeetAsr(config.parakeet_model, config.asr_device)
        )
        event = backend.transcribe_file(args.file)
    except (ParakeetUnavailableError, WhisperUnavailableError, OSError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(event.text)
    elapsed = event.metadata.get("elapsed_sec")
    if elapsed is not None:
        logging.info("Transcribed %s in %.2fs", display_path(args.file), elapsed)
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    config = config_from_args(args)
    if args.check_llm:
        assistant = build_assistant_session(config)
        try:
            models = assistant.list_models()
        except RuntimeError as exc:
            print(f"LLM check failed: {exc}", file=sys.stderr)
            return 2
        print(f"LLM endpoint: {config.llm_base_url}")
        print(f"LLM models: {', '.join(models) if models else '(none advertised)'}")
        if (
            models
            and config.llm_model not in {"", "auto", "local-model"}
            and config.llm_model not in models
        ):
            print(
                f"Configured model {config.llm_model!r} is not advertised by the server.",
                file=sys.stderr,
            )
            return 2
    if config.asr == "kyutai":
        backend = build_kyutai_backend(config)
        print(f"Kyutai websocket: {backend.ws_url}")
        print(f"Kyutai auto-server: {backend.auto_server}")
        print(f"Kyutai config: {display_path(backend.config_path or 'auto')}")
        print("Kyutai model load is managed by moshi-server, not this Python process.")
        return 0
    if config.asr == "whisper":
        backend = build_whisper_backend(config)
        try:
            runtime = backend.require_runtime()
            print(f"Faster Whisper: {getattr(runtime, '__version__', 'unknown')}")
            print(f"Whisper model: {display_path(backend.model_name)}")
            if args.load_model:
                backend.load()
                print(f"Whisper model load: ok; device={backend.device} compute_type={backend.compute_type}")
        except WhisperUnavailableError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return 0
    if config.asr != "parakeet":
        raise SystemExit(f"Unsupported ASR backend: {config.asr}")
    try:
        backend = ParakeetAsr(config.parakeet_model, config.asr_device)
    except ParakeetUnavailableError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    ParakeetAsr.configure_runtime_environment()
    try:
        from nemo.collections.asr import models as nemo_asr_models
        from nemo.collections.asr.modules import ConformerEncoder
        import nemo
    except Exception as exc:
        print(f"NeMo import failed: {exc}", file=sys.stderr)
        return 2

    print(f"NeMo: {getattr(nemo, '__version__', 'unknown')}")
    model_class = getattr(nemo_asr_models, "EncDecRNNTBPEModel", None)
    if model_class is None:
        print("EncDecRNNTBPEModel: missing", file=sys.stderr)
        return 2
    try:
        cfg = model_class.from_pretrained(
            model_name=config.parakeet_model,
            return_config=True,
        )
    except Exception as exc:
        print(f"Parakeet config fetch failed: {exc}", file=sys.stderr)
        return 2
    normalized = backend._normalize_encoder_context(cfg)
    normalized += backend._ensure_transcribe_dataset_configs(cfg)
    normalized += backend._remove_incompatible_config_keys(cfg)
    normalized += backend._remove_unsupported_encoder_keys(
        cfg,
        set(backend._callable_parameter_names(ConformerEncoder.__init__)),
    )
    print(f"Parakeet config: ok; normalized_keys_changed={normalized}")
    if not args.load_model:
        return 0
    try:
        backend.load()
    except ParakeetUnavailableError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"Parakeet model load: ok; device={backend.device}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    config = config_from_args(args)
    if args.list_devices:
        try:
            get_input_device_info(config.audio_device, list_only=True)
            return 0
        except MissingAudioDependency as exc:
            print(str(exc), file=sys.stderr)
            return 2
    if config.asr == "whisper":
        if config.mode != "dictate":
            print("Whisper voice notes require --mode dictate; note text is saved literally.", file=sys.stderr)
            return 2
        try:
            return run_voice_notes(config, build_whisper_backend(config))
        except (RuntimeError, OSError, ValueError) as exc:
            logging.error("%s", exc)
            return 2
        except KeyboardInterrupt:
            print("\nStopped. Recorded audio is retained.")
            return 130
    if config.asr != "parakeet":
        if config.asr == "kyutai":
            return cmd_run_kyutai(config)
        raise SystemExit(f"Unsupported ASR backend: {config.asr}")
    if config.parakeet_mode == "offline":
        print("`brovis run` is reserved for streaming mode; use `brovis transcribe` for files.", file=sys.stderr)
        return 2

    try:
        backend = ParakeetAsr(config.parakeet_model, config.asr_device)
        backend.load()
    except ParakeetUnavailableError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    parser = build_command_parser(config)
    router = Router(get_automation_backend())

    if config.parakeet_mode == "streaming" and config.mode == "dictate":
        if not has_streaming_vram_headroom(backend.device, config.min_free_vram_streaming_mb):
            return 2
        return run_streaming_dictation(config, backend, router)
    if config.parakeet_mode == "streaming":
        print(
            "Streaming command/assistant routing is not finalized yet; using utterance mode for this run.",
            file=sys.stderr,
        )

    assistant = AssistantSession(
        backend=config.llm_backend,
        base_url=config.llm_base_url,
        model=config.llm_model,
        system_prompt_path=config.llm_system_prompt,
        timeout_sec=config.llm_timeout_sec,
        max_tokens=config.llm_max_tokens,
        temperature=config.llm_temperature,
    )
    tts = build_tts_session(config)

    try:
        print(
            f"Ready: asr={backend.name} device={backend.device} "
            f"silence={config.silence_sec:.2f}s frame={config.frame_ms}ms"
        )
        for samples, utterance_sec in iter_microphone_utterances(
            config.audio_device,
            sample_rate=config.sample_rate,
            frame_ms=config.frame_ms,
            speech_threshold=config.speech_threshold,
            silence_sec=config.silence_sec,
            min_utterance_sec=config.min_utterance_sec,
            max_utterance_sec=config.max_utterance_sec,
        ):
            started_at = time.monotonic()
            event = backend.transcribe_samples(samples)
            elapsed_sec = event.metadata.get("elapsed_sec", time.monotonic() - started_at)
            if not event.text:
                continue
            print(
                f"HEARD ({utterance_sec:.2f}s audio, {elapsed_sec:.2f}s asr): "
                f"{event.text}"
            )
            actions = parser.parse(event.text)
            actions = process_assistant_actions(actions, assistant, config, router, tts)
            if not router.route(actions):
                return 0
    except MissingAudioDependency as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0


def build_whisper_backend(config) -> WhisperAsr:
    return WhisperAsr(
        config.whisper_model, config.asr_device,
        language=config.whisper_language,
        compute_type=config.whisper_compute_type,
        allow_download=config.whisper_download_model,
    )


def build_kyutai_backend(config) -> KyutaiAsr:
    return KyutaiAsr(
        ws_url=config.kyutai_ws_url,
        api_key=config.kyutai_api_key,
        auto_server=config.kyutai_auto_server,
        auto_server_stop=config.kyutai_auto_server_stop,
        config_path=config.kyutai_config,
        ready_timeout=config.kyutai_ready_timeout,
        ready_interval=config.kyutai_ready_interval,
        vad_head=config.kyutai_vad_head,
        vad_threshold=config.kyutai_vad_threshold,
        assistant_silence_sec=config.kyutai_assistant_silence_sec,
        moshi_log_level=config.kyutai_moshi_log_level,
        moshi_server_args=config.kyutai_moshi_server_args,
    )


def build_command_parser(config) -> CommandParser:
    aliases = {
        alias.strip().lower()
        for alias in os.getenv("BROVIS_COMMAND_WORD_ALIASES", os.getenv("FROSHINE_COMMAND_WORD_ALIASES", "")).split(",")
        if alias.strip()
    }
    return CommandParser(
        CommandConfig(
            command_word=config.command_word,
            command_word_aliases=aliases,
            require_wake_word=not config.no_wake_word,
            mode=config.mode,
            assistant_word=config.assistant_word,
        )
    )


def build_assistant_session(config) -> AssistantSession:
    return AssistantSession(
        backend=config.llm_backend,
        base_url=config.llm_base_url,
        model=config.llm_model,
        system_prompt_path=config.llm_system_prompt,
        timeout_sec=config.llm_timeout_sec,
        max_tokens=config.llm_max_tokens,
        temperature=config.llm_temperature,
    )


def build_tts_session(config):
    if config.tts == "off":
        return None
    if config.tts != "kokoro":
        raise ValueError(f"Unsupported TTS backend: {config.tts}")
    return KokoroTts(
        model=config.tts_model,
        voice=config.tts_voice,
        lang=config.tts_lang,
        device=config.tts_device,
        min_free_vram_mb=config.tts_min_free_vram_mb,
        speed=config.tts_speed,
        output=config.tts_output,
        output_dir=config.output_dir,
    )


def process_assistant_actions(actions, assistant, config, router, tts=None):
    routed = []
    for action in actions:
        if action.kind == "command" and action.value == "reset conversation":
            assistant.reset()
            logging.info("Assistant conversation reset")
            print("Assistant conversation reset.")
        elif action.kind == "assistant":
            try:
                response = assistant.ask(str(action.value))
            except Exception as exc:
                logging.warning("Assistant request failed: %s", exc)
                print(f"ASSISTANT ERROR: {exc}", file=sys.stderr)
            else:
                try:
                    output_assistant_response(
                        response,
                        config.assistant_output,
                        router,
                        tts,
                    )
                except (KokoroUnavailableError, RuntimeError) as exc:
                    logging.warning("TTS failed: %s", exc)
                    print(f"TTS ERROR: {exc}", file=sys.stderr)
                    print(f"ASSISTANT: {response}")
        else:
            routed.append(action)
    return routed


def cmd_run_kyutai(config) -> int:
    backend = build_kyutai_backend(config)
    parser = build_command_parser(config)
    router = Router(get_automation_backend())
    assistant = build_assistant_session(config)
    tts = build_tts_session(config)
    print(f"Ready: asr={backend.name} url={backend.ws_url} mode={config.mode}")
    try:
        return asyncio.run(
            run_kyutai_events(config, backend, parser, router, assistant, tts)
        )
    except MissingAudioDependency as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0


async def run_kyutai_events(
    config,
    backend: KyutaiAsr,
    parser: CommandParser,
    router: Router,
    assistant: AssistantSession,
    tts=None,
) -> int:
    assistant_words: list[str] = []
    hybrid_assistant_active = False

    def submit_assistant() -> None:
        prompt = " ".join(assistant_words).strip()
        assistant_words.clear()
        if not prompt:
            return
        try:
            response = assistant.ask(prompt)
        except Exception as exc:
            logging.warning("Assistant request failed: %s", exc)
            print(f"ASSISTANT ERROR: {exc}", file=sys.stderr)
        else:
            try:
                output_assistant_response(
                    response,
                    config.assistant_output,
                    router,
                    tts,
                )
            except (KokoroUnavailableError, RuntimeError) as exc:
                logging.warning("TTS failed: %s", exc)
                print(f"TTS ERROR: {exc}", file=sys.stderr)
                print(f"ASSISTANT: {response}")

    async for event in backend.stream_microphone(config.audio_device):
        if event.metadata.get("semantic_pause"):
            if config.mode == "assistant" or hybrid_assistant_active:
                submit_assistant()
                hybrid_assistant_active = False
            continue
        if not event.text:
            continue
        print(f"HEARD: {event.text}")
        if config.mode == "assistant":
            assistant_words.append(event.text)
            continue
        if config.mode == "hybrid":
            if hybrid_assistant_active:
                assistant_words.append(event.text)
                continue
            if normalize_word(event.text) == normalize_word(config.assistant_word):
                hybrid_assistant_active = True
                continue
        actions = parser.parse(event.text)
        actions = process_assistant_actions(actions, assistant, config, router, tts)
        if not router.route(actions):
            return 0
    if assistant_words:
        submit_assistant()
    return 0


def has_streaming_vram_headroom(device: str, min_free_mb: int) -> bool:
    if device != "cuda" or min_free_mb <= 0:
        return True
    readings = detect_vram_mb()
    if not readings:
        return True
    free_mb = readings[0]["free_mb"]
    if free_mb >= min_free_mb:
        return True
    print(
        "Parakeet streaming skipped: CUDA free VRAM after model load is "
        f"{free_mb} MiB, below the configured {min_free_mb} MiB guard. "
        "Use default utterance mode, close GPU-heavy apps, set "
        "BROVIS_MIN_FREE_VRAM_STREAMING_MB=0 to bypass, or use the Kyutai "
        "runtime for continuous low-latency streaming.",
        file=sys.stderr,
    )
    return False


def run_streaming_dictation(config, backend: ParakeetAsr, router: Router) -> int:
    session = backend.create_streaming_session(
        chunk_sec=config.asr_chunk_sec,
        left_context_sec=config.asr_left_context_sec,
    )
    audio_sec = 0.0
    print(
        f"Ready: asr={backend.name} device={backend.device} "
        f"stream_frame={config.frame_ms}ms chunk={config.asr_chunk_sec:.2f}s"
    )
    try:
        for samples, frame_sec in iter_microphone_frames(
            config.audio_device,
            sample_rate=config.sample_rate,
            frame_ms=config.frame_ms,
        ):
            audio_sec += frame_sec
            event = session.add_samples(samples)
            if event is None:
                continue
            delta = event.metadata.get("delta", "")
            if delta:
                router.type_text(str(delta), add_space=False)
            elapsed = event.metadata.get("elapsed_sec", 0.0)
            print(
                f"STREAM ({audio_sec:.2f}s audio, {elapsed:.2f}s step): "
                f"{event.text}"
            )
    except MissingAudioDependency as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in {"-x", "--whisper"}:
        argv.insert(0, "run")
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers = [logging.StreamHandler()]
    if getattr(args, "asr", None) == "whisper" and args.file_logging:
        handlers.append(PrivateFileHandler("brovis_commands.log"))
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=handlers,
    )
    return args.func(args)
