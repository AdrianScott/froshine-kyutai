# Plan: Kyutai-First Brovis v2 with Optional Parakeet

Date: 2026-06-26

## Status Update: 2026-06-26

Current implementation state:

- Phase 1 is mostly complete:
  - `brovis/` package exists with `python -m brovis`.
  - CLI commands exist for `run`, `devices`, `doctor`, and `transcribe`.
  - Command parser, automation backend, audio capture helpers, config parsing,
    diagnostics, and router modules are split out.
  - Unit tests cover command parsing, CLI defaults, Parakeet config
    normalization, assistant output modes, and audio PCM conversion.
- Phase 2 is complete enough for local use:
  - `python -m brovis doctor --asr parakeet --load-model` loads Parakeet.
  - `python -m brovis transcribe <audio>` works with in-memory tensor
    transcription.
  - The loader normalizes NeMo 2.7.3/parakeet-unified config mismatches:
    `att_chunk_context_size`, `conv_context_style`,
    `chunked_limited_with_rc`, and missing `validation_ds`/`test_ds`.
  - Runtime cache dirs are set for numba/matplotlib to avoid cache failures.
- Phase 3 is redirected:
  - `python -m brovis run` now defaults to Kyutai streaming in v2.
  - `brovis/asr/kyutai.py` has the first Kyutai backend: websocket connection,
    msgpack `Audio` frame sending, `Word` message parsing into `AsrEvent`,
    local `moshi-server` auto-start command construction, ready checks, and
    24 kHz / 80 ms microphone capture.
  - Async transport tests now verify Kyutai audio payloads, word-event
    reception, stream termination, and word-at-a-time routing of a multiword
    command without firing it twice.
  - Websocket sender/receiver tasks are cancelled and awaited during
    disconnects, preventing abandoned tasks across reconnects.
  - The Parakeet and Kyutai paths now share command-parser construction, and
    v2 honors legacy `FROSHINE_AUDIO_DEVICE`, `FROSHINE_COMMAND_WORD`, wake-word,
    and alias settings when the corresponding `BROVIS_*` setting is absent.
  - `--parakeet-mode streaming` remains available as an experimental
    cache-aware dictation path using NeMo `conformer_stream_step`.
  - Explicit CUDA streaming is guarded by free VRAM after model load
    (`BROVIS_MIN_FREE_VRAM_STREAMING_MB`, default 6000) after real testing
    showed the NeMo RNN-T streaming decoder can OOM with about 4.8 GB free
    after loading Parakeet.
  - Decision: do not pursue Parakeet streaming as the default live dictation
    engine. It does not currently meet the app's continuous low-latency,
    12 GB GPU reliability goal.
  - Semantic-VAD rising edges now finalize buffered assistant prompts. Dictate
    and command modes remain word-streamed, while hybrid mode only buffers
    speech following the configured assistant word.
  - Assistant/hybrid finalization requires a sustained semantic pause
    (`BROVIS_KYUTAI_ASSISTANT_SILENCE_SEC`, default 1.2 seconds) so brief
    mid-sentence pauses do not prematurely submit the prompt.
  - Automated baseline: 55 unit/integration tests pass. Noninteractive
    `python -m brovis doctor` passes, and `moshi-server`, both checked-in Kyutai
    configs, and the batch-tuning script are present.
  - Next implementation target is live microphone parity testing against
    `voice_monitor_command_word.py`, followed by the LLM fake-server and TTS
    work in Phases 4 and 5.
- Phase 4 text path is complete:
  - OpenAI-compatible/llama.cpp chat completions preserve multi-turn history,
    load the configured system prompt, roll back failed turns, report HTTP
    response bodies, and reject empty responses.
  - `python -m brovis doctor --check-llm` discovers advertised model IDs and
    validates that the configured model exists.
  - `BROVIS_LLM_MODEL=auto` selects the server's only advertised model, so the
    normal CLI does not duplicate the model loaded by llama.cpp. An explicit
    model is required only when the server advertises multiple models.
  - Local defaults now match the validated stack: llama.cpp at
    `http://127.0.0.1:8001/v1`, automatic model discovery, Kokoro TTS, and
    `cuda` for TTS. These remain lazy in normal dictation; use
    `--tts-device cpu` if the combined models exceed GPU headroom.
  - Kokoro automatically retries once on CPU if CUDA model loading or initial
    synthesis raises a runtime error, clearing the CUDA cache before retrying.
  - A preflight VRAM check requires 512 MiB free by default before attempting
    Kokoro on CUDA (`BROVIS_TTS_MIN_FREE_VRAM_MB`); runtime fallback remains
    necessary because available memory can change after the check.
  - The client was validated against the running llama.cpp-compatible server
    at `127.0.0.1:8001`, model
    `unsloth/gemma-4-12B-it-qat-GGUF`.
  - A real one-word response required 62 generated tokens and about 10.9
    seconds because this model emitted extensive reasoning before visible
    content. The API path works; this model/runtime combination is not a
    low-latency voice default without further server/model tuning.
  - `flow reset conversation` clears history while preserving the system
    prompt. Assistant output modes (`speak-log`, `log`, `type`, `type-log`,
    `all`) are routed, with TTS still pending.
- Phase 5 is implemented but not live-validated:
  - The Kokoro adapter imports and loads the model lazily on the first spoken
    response, concatenates generated chunks, and supports 24 kHz PyAudio
    playback plus WAV output under the configured output directory.
  - `--tts-device cpu` avoids competing with Kyutai and the local LLM for GPU
    memory. `--tts-output speaker|file|both` is wired through assistant output.
  - Mocked tests cover lazy loading, model/voice/speed arguments, chunk
    concatenation, missing-package diagnostics, and file sample rate.
  - The current test interpreter does not have `kokoro` installed, so real
    synthesis/playback and interruption behavior remain to be validated.
- Phase 6 is partially complete:
  - Dependencies are consolidated in `requirements.txt`.
  - `.env.example` documents `BROVIS_*` knobs.
  - README documents current v2 commands and fallback modes.

Known issues and next priorities:

- PyAudio is required only for microphone/device commands. It is now imported
  lazily so non-audio CLI commands do not crash if PyAudio is missing. Audio
  commands print an install hint instead.
- Need live microphone/server validation of the new `brovis` Kyutai backend.
  Current finding: Kyutai remains the known-good continuous low-latency path;
  Parakeet utterance mode is reliable but less continuous; Parakeet streaming
  currently has unacceptable VRAM risk on the 12 GB test GPU.
- `python -m brovis run --list-devices` blocked in PortAudio device probing for
  more than 60 seconds in the current environment and was interrupted. Device
  discovery needs a bounded probe or a direct configured-device path before
  live parity can be considered reliable.
- Kyutai `Word` events are committed word-level output, so dictation and
  buffered multiword commands route immediately. Assistant and hybrid prompts
  are aggregated until a semantic-VAD rising edge. This is covered with mocked
  protocol tests but still needs a live pause-threshold smoke test.
- Need quieter NeMo logs in unit tests that intentionally import NeMo.
- LLM fake-server tests cover request shape, conversation history, reset,
  model discovery, HTTP failures, and failed-turn rollback. Kokoro mocked tests
  and the runtime adapter are next.

## Recommendation

Use Kyutai as the primary live ASR backend for Brovis v2. Keep Parakeet as an
optional offline/utterance backend for experiments, file transcription, and
quality comparison. Do not make Parakeet streaming the default unless a proven
runtime path fits the 12 GB RTX 3060 with stable continuous latency.

The existing `voice_monitor_command_word.py` is useful reference code, but it is
now doing too many jobs in one file: CLI parsing, audio capture, Kyutai
websocket transport, command parsing, IDE automation, transcript persistence,
audio persistence, VRAM config selection, and `moshi-server` lifecycle
management. Parakeet-unified is not a drop-in replacement for Kyutai's
`moshi-server` websocket protocol, and local testing showed the NeMo streaming
path has too much VRAM risk for the primary app goal. A fresh runtime should
now wrap Kyutai cleanly, then layer assistant and TTS behavior on top of that
working stream.

Proposed shape:

- Keep `voice_monitor_command_word.py` as the known-good Kyutai fallback until
  the `brovis` Kyutai backend reaches parity.
- Add a package-style v2 implementation, for example `brovis/` plus
  `brovis_cli.py` or `python -m brovis`.
- Reuse proven pieces from the current script: device selection, command word
  parsing, command dictionaries, IDE automation backend, transcript/audio
  saving, and environment variable conventions.
- Replace the ASR transport layer with a model-agnostic event stream:
  `AudioFrame -> AsrEvent(text, is_final, confidence, timestamps) -> Router`.
- Carry Kyutai support into v2 as the primary live backend.
- Keep Parakeet support optional and explicit; do not let it block the core
  continuous dictation workflow.

## Model Facts Checked

Parakeet-unified-en-0.6b:

- Source: https://huggingface.co/nvidia/parakeet-unified-en-0.6b
- English ASR model with unified offline and streaming inference.
- Architecture: Unified FastConformer encoder plus RNN-T decoder.
- Size: 600M parameters.
- Supports punctuation and capitalization in output text.
- Streaming latency can be configured from 2080 ms down to 160 ms, with the
  model card showing recommended left/chunk/right context settings.
- Current streaming support is buffered streaming, where left context is
  recomputed for each chunk, so implementation latency and GPU load need local
  measurement.
- Runtime listed by the model card: NeMo 2.7.3.
- Preferred OS listed by the model card: Linux.
- Hardware compatibility includes NVIDIA Ampere, which covers the RTX 3060.
- License: NVIDIA Open Model License.

Kokoro-82M:

- Sources:
  - https://huggingface.co/hexgrad/Kokoro-82M
  - https://github.com/hexgrad/kokoro
- Open-weight TTS model with 82M parameters.
- License: Apache 2.0.
- Python usage is via the `kokoro` package and `KPipeline`.
- The current GitHub README shows `kokoro>=0.9.4`, `soundfile`, and system
  `espeak-ng` for English fallback and non-English support.
- Example output rate is 24000 Hz, which matches the current Kyutai capture
  rate and should simplify playback and saved response audio.

## 12 GB RTX 3060 Constraint

Default behavior should assume a 12 GB VRAM GPU and avoid requiring all models
to stay resident on GPU at full precision.

Policy:

- Make Kyutai the primary live ASR runtime because it already fits the target
  machine for continuous transcription.
- Do not keep Parakeet resident during the normal live dictation workflow.
  Load it only for explicit offline/utterance commands or experiments.
- Keep Kokoro small and lazy-loaded; load it only when spoken response mode is
  enabled or first used.
- Make the LLM backend pluggable instead of hard-coding one local model.
- Default LLM backend should be an OpenAI-compatible local HTTP endpoint or a
  llama.cpp-focused adapter. The primary supported local runtime is llama.cpp;
  generic OpenAI-compatible HTTP should remain available because llama.cpp server
  can expose that shape and it keeps the client decoupled.
- For an offline 12 GB default, prefer a small quantized instruct model
  initially. A 7B/8B quantized model may be feasible, but should be treated as a
  benchmarked option rather than assumed safe while ASR/TTS are also active.
- Add a startup VRAM probe and log:
  - total/free VRAM before loading ASR
  - free VRAM after loading ASR
  - free VRAM after loading TTS
  - optional LLM backend memory notes if locally managed
- If VRAM is tight, allow `--tts-device cpu` and `--llm-device cpu` or route LLM
  to an external local service.

## User Modes

The new CLI should separate dictation, command execution, and assistant replies.

Suggested modes:

- `dictate`: current default behavior; transcribed non-command speech is typed
  into the active app.
- `command`: command mode; recognized command phrases drive keys, clicks, and
  macros.
- `assistant`: utterances are sent to an LLM, and the response is spoken and
  logged by default. Typing the assistant response into the current window should
  be optional and off by default.
- `hybrid`: command word routes intent:
  - `flow <command>` executes local commands.
  - `ask <utterance>` or configurable assistant word sends text to the LLM.
  - plain speech remains dictation.

This avoids surprising behavior where normal dictation suddenly becomes an LLM
prompt.

## Proposed CLI

Initial commands:

```bash
python -m brovis run
python -m brovis run --asr kyutai
python -m brovis run --asr parakeet --parakeet-mode utterance
python -m brovis run --mode dictate
python -m brovis run --mode assistant
python -m brovis run --mode hybrid --assistant-word ask
```

ASR options:

```bash
--asr kyutai|parakeet
--kyutai-ws-url ws://127.0.0.1:8908/api/asr-streaming
--kyutai-api-key public_token
--kyutai-auto-server / --no-kyutai-auto-server
--kyutai-config configs/config1-stt-en-hf.toml
--parakeet-model nvidia/parakeet-unified-en-0.6b
--parakeet-mode utterance|offline|streaming
--asr-left-context-sec 5.6
--asr-chunk-sec 0.56
--asr-right-context-sec 0.56
--asr-device cuda|cpu|auto
```

LLM options:

```bash
--llm off|openai-compatible|ollama|llama-cpp|subprocess
--llm-base-url http://127.0.0.1:8080/v1
--llm-model <model-name>
--llm-system-prompt prompts/default_assistant.txt
--llm-timeout-sec 60
--llm-max-tokens 256
--llm-temperature 0.4
--assistant-output speak-log|speak|log|type|type-log|all
```

TTS options:

```bash
--tts off|kokoro
--tts-model hexgrad/Kokoro-82M
--tts-voice af_heart
--tts-lang a
--tts-device cuda|cpu|auto
--tts-speed 1.0
--tts-output speaker|file|both
```

Compatibility options to preserve:

```bash
--device
--list-devices
--word
--no-wake-word
--save-audio / --no-save-audio
--save-transcript / --no-save-transcript
--output-dir
--text-input-mode clipboard|type
--input-target auto|linux-terminal|linux-gui|mac|windows
```

## Architecture

Modules:

- `brovis/audio.py`
  - PyAudio device discovery and capture.
  - Frame queue with overflow logging.
  - Optional resampling for backend-specific sample rates.
- `brovis/asr/base.py`
  - `AsrBackend` interface.
  - `AsrEvent` dataclass with text, final/partial state, confidence, timestamps,
    and backend metadata.
- `brovis/asr/kyutai.py`
  - Websocket client for `moshi-server` streaming ASR.
  - Auto-start/ready-check support ported from `voice_monitor_command_word.py`.
  - Batch/config selection and reconnect handling.
  - Primary live dictation backend.
- `brovis/asr/parakeet.py`
  - NeMo model loading.
  - Offline file transcription for smoke tests.
  - Utterance-mode transcription for optional local experiments.
  - Experimental buffered streaming adapter remains guarded and non-default.
- `brovis/commands.py`
  - Wake word handling, command aliases, flow command parsing, macros.
- `brovis/automation.py`
  - Existing output automation backend moved out of the monolithic script.
- `brovis/assistant.py`
  - LLM client interface.
  - Conversation state.
  - Prompt templates and response limits.
- `brovis/tts/kokoro.py`
  - Kokoro lazy load.
  - Streaming or chunked synthesis.
  - Playback through PyAudio and optional WAV/OGG output.
- `brovis/router.py`
  - Routes ASR events to command execution, dictation, assistant prompt, or logs.
- `brovis/config.py`
  - CLI/env merging and validation.
- `brovis/diagnostics.py`
  - VRAM checks, model load timings, audio latency metrics.

## Implementation Phases

### Phase 0: Baseline and Safety

- Add a small sample audio fixture or document a local fixture path outside git.
- Capture baseline Kyutai behavior:
  - startup time
  - first word latency
  - command recognition behavior
  - VRAM use on the 3060
- Keep all generated audio/transcripts under ignored `outputs/`.

### Phase 1: Fresh v2 Skeleton

- Create `brovis/` package and a thin CLI.
- Move or copy the low-risk reusable pieces:
  - command parser
  - automation backend
  - output manager
  - device listing
- Add unit tests for command parsing before changing behavior.
- Keep the current script runnable.

### Phase 2: Parakeet Offline Proof

- Add `brovis/asr/parakeet.py` with offline file transcription first.
- Add install notes for NeMo 2.7.3 and CUDA/PyTorch compatibility.
- Smoke test with a short WAV:
  - load model
  - transcribe file
  - log VRAM and elapsed time
  - compare punctuation/capitalization quality with Kyutai on the same clip

Exit criteria:

- `python -m brovis transcribe input.wav --asr parakeet` works locally.
- Model load and inference fit on the 12 GB 3060.
- Failure mode is clear when CUDA/NeMo dependencies are missing.

### Phase 3: Kyutai Backend for Brovis v2

- Port the known-good Kyutai websocket client behavior from
  `voice_monitor_command_word.py` into `brovis/asr/kyutai.py`.
- Preserve auto-start, ready checks, config selection, API key/header handling,
  reconnect behavior, and continuous partial transcript events.
- Emit Kyutai partial/final events through the generic `AsrEvent` interface.
- Keep `voice_monitor_command_word.py` runnable until v2 reaches behavior
  parity.
- Leave Parakeet streaming behind `--parakeet-mode streaming` for experiments
  only; it is not part of the default live dictation acceptance path.

Exit criteria:

- Continuous microphone transcription works through Kyutai in `brovis`.
- Latency and VRAM are comparable to the legacy Kyutai script.
- Commands do not double-fire across partial/final updates.
- Reconnect/server lifecycle behavior matches or improves the legacy script.

### Phase 4: Assistant Text Path

- Add `--mode assistant` and `--mode hybrid`.
- Add LLM client abstraction with an OpenAI-compatible HTTP implementation
  first, tested against llama.cpp server. This keeps llama.cpp as the default
  target without coupling the app to one Python binding or process manager.
- Add prompt/session controls:
  - system prompt file
  - max response tokens
  - timeout
  - reset conversation command
- In assistant mode, do not type user speech into the IDE unless explicitly
  configured.
- Assistant responses should speak and log by default. Add an explicit option
  to type responses into the current window for workflows that want generated
  text inserted into the IDE.

Exit criteria:

- Spoken utterance becomes text.
- Text is sent to configured LLM.
- Response is printed/logged deterministically.
- Timeout and backend errors do not crash the audio loop.

### Phase 5: Kokoro TTS Path

- Add `--tts kokoro`.
- Install/runtime requirements:
  - `kokoro>=0.9.4`
  - `soundfile`
  - `espeak-ng`
- Lazy-load Kokoro on first assistant response.
- Play audio through PyAudio to avoid adding a separate playback dependency.
- Add `--tts-output file|speaker|both`.
- Save assistant response audio under `outputs/` when requested.

Exit criteria:

- LLM response is spoken locally.
- TTS can run on CPU if GPU memory is tight.
- Playback can be interrupted by quit/pause.

### Phase 6: Default Install Profile

- Keep dependencies consolidated in `requirements.txt` unless install weight
  becomes a practical blocker again.
- Update README with a 12 GB RTX 3060 default install path.
- Add `.env.example` entries for:
  - `BROVIS_ASR`
  - `BROVIS_KYUTAI_WS_URL`
  - `BROVIS_KYUTAI_API_KEY`
  - `BROVIS_KYUTAI_AUTO_SERVER`
  - `BROVIS_KYUTAI_CONFIG`
  - `BROVIS_PARAKEET_MODEL`
  - `BROVIS_MODE`
  - `BROVIS_LLM_BACKEND`
  - `BROVIS_LLM_BASE_URL`
  - `BROVIS_LLM_MODEL`
  - `BROVIS_ASSISTANT_OUTPUT`
  - `BROVIS_TTS`
  - `BROVIS_TTS_VOICE`
  - `BROVIS_TTS_DEVICE`
- Use the `brovis` package and `BROVIS_*` environment variable names for new
  settings.
- Preserve compatibility aliases for important existing Kyutai `FROSHINE_*`
  settings during migration, especially websocket URL, API key, audio device,
  auto-server, command word, and output automation settings.

## Testing Plan

Automated:

- Command parser unit tests:
  - wake word exact match
  - aliases
  - partial command buffering
  - command mode
  - assistant word routing
- Config parsing tests:
  - CLI overrides env
  - invalid model/backend values fail clearly
- LLM adapter tests with a fake HTTP server.
- TTS adapter tests with Kokoro mocked for fast CI.

Manual smoke tests:

- `python -m brovis devices`
- `python -m brovis transcribe input.wav --asr parakeet`
- `python -m brovis run --asr kyutai --mode dictate`
- `python -m brovis run --asr kyutai --mode hybrid --assistant-word ask --tts off`
- `python -m brovis run --asr kyutai --mode hybrid --assistant-word ask --tts kokoro`
- `python -m brovis run --asr parakeet --parakeet-mode utterance --mode dictate`
- Restart microphone stream and confirm the app exits cleanly.
- Watch `nvidia-smi` during:
  - ASR only
  - ASR + TTS
  - ASR + TTS + local LLM

## Main Risks

- NeMo install weight and CUDA/PyTorch compatibility may be the largest
  practical blocker. Keep Parakeet dependencies optional until proven.
- Parakeet's buffered streaming has already shown unacceptable VRAM risk on the
  12 GB test GPU. Do not remove or replace Kyutai based on Parakeet until a
  better runtime path is proven.
- Kyutai server lifecycle complexity still needs careful packaging in v2.
- Partial/final transcript behavior can double-type or double-trigger commands
  if the router is not stateful.
- Running ASR, TTS, and a local LLM all on a 12 GB GPU may fit only with careful
  model choices and quantization. The default should not assume this.
- TTS playback needs interruption support so assistant responses do not block
  urgent commands like quit/pause.
- The NVIDIA Open Model License needs review before any redistribution or
  packaging decision.

## Decisions

- Assistant responses speak and log by default; typing them into the IDE/current
  window is available as an explicit opt-in.
- llama.cpp is the first-class local LLM runtime.
- The new project/package name is `brovis`.
- Kyutai is the primary live ASR backend for `brovis`.
- Parakeet remains optional for offline/utterance transcription and guarded
  streaming experiments.
