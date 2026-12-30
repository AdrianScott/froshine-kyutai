# Froshine VoiceCommander: Offline Voice-to-Text IDE Integration

A privacy-focused voice command system for developers that works entirely offline. It streams microphone audio to a local Kyutai STT server for transcription and injects the resulting text/commands directly into your editor.

Copyright 2025 Adrian Scott

## Quickstart (Kyutai)

Run the client; it will auto-start `moshi-server` locally (with batch tuning) if it is not already running. The auto-start uses the host/port from `FROSHINE_KYUTAI_WS_URL`.

Startup batch tuning prints the selected Kyutai `lm_model_file` path or Hugging
Face URI for easy reference in both the main client and `brovis run`.

```bash
python3 voice_monitor_command_word.py
```

The main program is the only root-level file beginning with `voice_`, so
`python3 voice_<Tab>` completes its filename. The recording helper is
`dictate_to_ide.sh`, and the client writes logs to `brovis_commands.log`.

## Whisper Turbo voice notes (`-x`)

Press **Space** to start recording a thought. Pause with **Space**, or finish
with **Enter**, to transcribe new audio locally with **faster-whisper large-v3-turbo**.
Click your destination text field: after transcription, Brovis waits **2 seconds**
then inserts the new text into the currently focused window. Natural silences do
not end a note, and
there is no 12-second utterance limit. This is live microphone recording with
transcription at explicit pauses and when you finish the note.

One-time setup in the project's activated virtual environment:

```bash
pip install -r requirements-whisper.txt
python -m brovis -x --download-model
```

`--download-model` explicitly permits downloading model weights from Hugging Face.
Brovis disables ONNX Runtime and Hugging Face telemetry before loading Whisper
dependencies.
After setup, normal runs use cached/local model files without downloading:

```bash
python -m brovis -x
```

The existing entry point also accepts the shortcut:

```bash
python3 voice_monitor_command_word.py -x
```

Use `python -m brovis` for the shorter entry point. General help is
`python -m brovis -h`; all Whisper options are shown by `python -m brovis -x -h`.
The legacy script's `-h` also points to these commands.

Common switches (also accepted by the existing entry point with `-x`):

| Switch | Behavior |
| --- | --- |
| `-x`, `--whisper` | Use Whisper Turbo voice notes. |
| `-d SECONDS`, `--paste-delay SECONDS` | Wait after transcription before insertion; default `2`. |
| `--note-output type` | Insert into the focused field and save audio/text (default). |
| `--note-output save` | Print/save without inserting text. |
| `--download-model` | Allow a model download for first-time setup. |
| `-h`, `--help` | Show help; use `-x -h` for all Whisper options. |

Short examples:

```bash
python -m brovis -x -d 1.5
python3 voice_monitor_command_word.py -x -d 1.5
python -m brovis -x -h
```

Recording feedback stays in the terminal; no extra window opens. Blank lines and
bordered status blocks separate microphone state and controls from earlier output.
While recording, the display updates in place with **RECORDING — MICROPHONE ON**,
recorded duration (excluding pauses), the selected microphone, and a live input
level meter. A zero level shows **No signal**. Keep the terminal visible to see
these indicators; controls still require terminal focus.

Short rising tones play **before** initial capture and each resume. Pause and
finish tones play **after** capture stops, so the cues are not deliberately added
to the saved audio. There are no loading or ready sounds. Playback uses local
`paplay` (Ubuntu: `pulseaudio-utils`) or `aplay` (`alsa-utils`) when installed,
falling back to the terminal bell if neither exists; terminal bells may be muted.
Speaker playback failures do not prevent recording. No sound files are downloaded.

Paused, transcribing, insertion, and completion states explicitly identify the
microphone as off or report the saved result. After pause transcription, the
**PAUSED** controls reappear. Insertion failures explicitly report that text was
not inserted and the transcript is saved. Routine console logging is suppressed
during the note session and continues in `brovis_commands.log`. Redirected output
gets a recording snapshot without cursor-control sequences or repeated meter lines.

- The microphone starts **off**. Press **Space** (or Enter) to start a note,
  then speak after the **Recording** message. Press **Space** to pause/resume
  within the same note. While paused, microphone capture stops and no audio is
  added to the recording. Pausing transcribes and inserts only the new audio
  since the previous pause. Return to the Brovis terminal to resume after output
  completes. These are single-key controls in the focused terminal.
- Press **Enter** to finish and transcribe any remaining audio, including while
  paused. Finishing immediately after a pause does not insert the same text again. After the
  transcript, the microphone stays off until you start another note. Press `q`
  to quit; during a note this saves/transcribes it before quitting.
  Ctrl+C during recording finishes/transcribes that note and exits;
  Ctrl+C during transcription exits while retaining the WAV for retry.
- Audio is always saved as a mono PCM **WAV**, including natural silences while
  recording but excluding manually paused intervals, with a matching
  UTF-8 `.txt` transcript. Filenames include date/time and `whisper` so notes do
  not overwrite Kyutai recordings. This first version retains WAV even when
  Kyutai uses Opus. Failed transcription keeps the audio.
- The directory is `--output-dir`, otherwise `FROSHINE_OUTPUT_DIR` (the legacy
  Kyutai setting), otherwise `BROVIS_OUTPUT_DIR`, otherwise `outputs/`. `.env`
  settings are loaded by both entry points. Keep custom recording directories
  outside version control.
- Text is printed and saved literally, including phrases such as “flow enter.”
  It is also inserted literally using the existing clipboard/xdotool automation;
  spoken command phrases are not interpreted. Click the destination field to
  focus it—hovering the mouse over a window is not enough. Brovis does not switch
  windows automatically. This uses the existing Linux/X11 text insertion backend.
  Audio and text are saved before insertion; output failure or cancellation
  retains the transcript without automatically retrying the paste.
  An interactive terminal is required; use `transcribe` for existing files.
- `-d SECONDS` / `--paste-delay SECONDS` changes the delay **after transcription completes**
  (default `2`; `0` inserts immediately). For example:
  `python -m brovis -x -d 1.5`. `--note-output save` disables insertion
  and keeps the print/save workflow. Keys typed during insertion are discarded;
  Ctrl+C in the Brovis terminal cancels pending insertion and exits.
- English is the default; use `--whisper-language auto` for language detection
  or a language code such as `fr`. `--device` selects the microphone.
- `--asr-device auto` selects CUDA when available, otherwise CPU.
  `--whisper-compute-type auto` uses float16 on CUDA and int8 on CPU. GPU usage
  requires compatible CUDA 12/cuDNN 9 libraries for current Faster Whisper;
  `--asr-device cpu` is available if GPU setup fails. See the
  [Faster Whisper installation documentation](https://github.com/SYSTRAN/faster-whisper#requirements).
- `--whisper-model` accepts a Faster Whisper model name or local CTranslate2
  model directory. The default is `large-v3-turbo`. `--sample-rate` and
  `--frame-ms` control capture (16000 Hz / 20 ms by default); utterance silence
  and length flags do not stop voice notes.

Check the optional runtime or retry a saved recording:

```bash
python -m brovis doctor -x
python -m brovis doctor -x --load-model
python -m brovis transcribe -x outputs/your-note.wav
```

`BROVIS_WHISPER_MODEL`, `BROVIS_WHISPER_LANGUAGE`, and
`BROVIS_WHISPER_COMPUTE_TYPE` configure these defaults; see `.env.example`.
`BROVIS_NOTE_PASTE_DELAY_SEC` and `BROVIS_NOTE_OUTPUT` configure delayed insertion.
`BROVIS_ASR=whisper` also selects notes for `brovis run`. Kyutai remains the
default without `-x` or an ASR override. Whisper notes require `--mode dictate`.
`BROVIS_MODE` applies to the other backends; `-x` defaults to literal notes even
when an assistant or command mode is configured in `.env`.

## Brovis v2 Preview (Kyutai-first)

The new `brovis` package is being built beside the existing Kyutai runtime. The legacy `voice_monitor_command_word.py` remains the known-good streaming fallback while v2 ports Kyutai streaming into a cleaner package structure and keeps Parakeet available for optional file/utterance experiments.

List audio devices:

```bash
python -m brovis devices
```

Check the configured ASR backend without opening the microphone:

```bash
python -m brovis doctor
```

To check the Parakeet/NeMo install, select Parakeet explicitly:

```bash
python -m brovis doctor --asr parakeet
```

To force a CUDA model-load check:

```bash
python -m brovis doctor --asr parakeet --load-model --asr-device cuda
```

Install dependencies, then run the offline proof:

```bash
pip install -r requirements.txt
python -m brovis transcribe --asr parakeet input.wav
```

The v2 CLI already accepts the planned mode/model flags:

```bash
python -m brovis run
python -m brovis run --mode hybrid --assistant-word ask --tts off
```

`brovis run` now defaults to Kyutai streaming, matching the known-good continuous transcription path while moving the runtime into the v2 package structure. Parakeet remains available for file transcription and explicit utterance-mode experiments.

The Parakeet loader normalizes known NeMo/checkpoint config mismatches for `nvidia/parakeet-unified-en-0.6b`. If model loading still fails, run `python -m brovis doctor --asr parakeet --load-model` and include the printed error in the report.

Live microphone run:

```bash
python -m brovis run
```

`kyutai` and `dictate` are the live defaults. The Kyutai backend uses the existing `moshi-server` websocket protocol, auto-starts the server for local URLs by default, and streams 24 kHz / 80 ms audio frames like the legacy script.

Kyutai v2 run:

```bash
python -m brovis run
python -m brovis run --asr kyutai --mode dictate
```

Important Kyutai options:

```bash
python -m brovis run \
  --kyutai-ws-url ws://127.0.0.1:8908/api/asr-streaming \
  --kyutai-api-key public_token \
  --kyutai-config configs/config1-stt-en-hf.toml
```

Parakeet utterance mode:

```bash
python -m brovis run --asr parakeet --parakeet-mode utterance
```

Assistant mode with a local llama.cpp-compatible server:

```bash
python -m brovis doctor --check-llm
python -m brovis run --mode assistant
```

In hybrid mode, say `ask` followed by a prompt. Brovis sends the complete
prompt after Kyutai detects a semantic pause; other speech remains immediate
dictation. Say `flow reset conversation` to clear LLM history while preserving
the system prompt. Assistant prompt submission requires a sustained 1.2-second
semantic pause by default; tune it with `--kyutai-assistant-silence-sec`.

Kokoro speech and CUDA are the defaults after installing `kokoro>=0.9.4`,
`soundfile`, and the system `espeak-ng` package:

```bash
python -m brovis run --mode assistant
```

Kokoro loads only after the first assistant response. Use
`--tts-output file` to write 24 kHz WAV files under `--output-dir` without
opening an output device, or `both` to save and play. If CUDA loading or first
synthesis fails, Brovis clears the CUDA cache and retries Kokoro once on CPU.
Before loading, Brovis also requires 512 MiB free VRAM by default; configure
this with `--tts-min-free-vram-mb` or `BROVIS_TTS_MIN_FREE_VRAM_MB`. Use
`--tts-device cpu` to skip the CUDA attempt entirely.

`BROVIS_LLM_MODEL` defaults to `auto`. Brovis uses the model advertised by the
server when exactly one is available; `--llm-model` is needed only when the
server exposes multiple models.

Experimental Parakeet streaming dictation:

```bash
python -m brovis run --asr parakeet --parakeet-mode streaming
```

Lower-latency streaming chunks:

```bash
python -m brovis run --asr parakeet --parakeet-mode streaming --asr-chunk-sec 0.24 --asr-left-context-sec 5.6
```

The Parakeet streaming prototype currently routes dictation only. If you use `--mode command`, `--mode assistant`, or `--mode hybrid`, Brovis falls back to utterance routing so partial hypotheses do not double-fire commands. On CUDA, explicit Parakeet streaming also checks free VRAM after model load; `BROVIS_MIN_FREE_VRAM_STREAMING_MB` defaults to `6000` and can be set to `0` to bypass the guard.

For continuous low-latency transcription today, use the legacy Kyutai runtime:

```bash
python3 voice_monitor_command_word.py
```

Useful live-audio tuning flags:

- `--device` selects the microphone/webcam by index or name.
- `--sample-rate` defaults to `16000` for Parakeet utterance mode; Kyutai streaming uses 24000 Hz.
- `--frame-ms` defaults to `20` for Parakeet paths; Kyutai streaming uses 80 ms frames.
- `--speech-threshold` raises or lowers the RMS trigger level.
- `--silence-sec` controls how much silence ends an utterance; default `0.45`.
- `--min-utterance-sec` and `--max-utterance-sec` bound utterance length.
- `BROVIS_VERBOSE_DEPS=1` shows suppressed NeMo dependency logs.
- `BROVIS_AUDIO_DEBUG=1` shows suppressed ALSA/JACK/PortAudio probe logs.

Key v2 environment variables use the `BROVIS_*` prefix:

- `BROVIS_ASR`
- `BROVIS_KYUTAI_WS_URL`, `BROVIS_KYUTAI_API_KEY`, `BROVIS_KYUTAI_AUTO_SERVER`, `BROVIS_KYUTAI_CONFIG`
- `BROVIS_KYUTAI_VAD_HEAD`, `BROVIS_KYUTAI_VAD_THRESHOLD`
- `BROVIS_PARAKEET_MODEL`, `BROVIS_PARAKEET_MODE`, `BROVIS_ASR_DEVICE`
- `BROVIS_MIN_FREE_VRAM_STREAMING_MB`
- `BROVIS_MODE`, `BROVIS_COMMAND_WORD`, `BROVIS_ASSISTANT_WORD`, `BROVIS_REQUIRE_WAKE_WORD`
- `BROVIS_LLM_BACKEND`, `BROVIS_LLM_BASE_URL`, `BROVIS_LLM_MODEL`, `BROVIS_ASSISTANT_OUTPUT`
- `BROVIS_TTS`, `BROVIS_TTS_VOICE`, `BROVIS_TTS_DEVICE`, `BROVIS_OUTPUT_DIR`
- `BROVIS_SAMPLE_RATE`, `BROVIS_SPEECH_THRESHOLD`, `BROVIS_SILENCE_SEC`

## Tests

Run the automated suite in the activated virtual environment:

```bash
python -m unittest discover -s tests -v
```

Tests use fake ASR/TTS models and audio devices. Assistant integration tests
start a temporary HTTP server on localhost, so the test environment must allow
local socket binding. The suite covers command routing, Kyutai transport and
startup failures, paused audio persistence, assistant requests, TTS fallback,
and Whisper note recording/insertion. Real microphone capture, GPU inference,
speaker playback, and focused-window insertion still need manual smoke tests.

## Features 

- **100% Offline** - No audio data leaves your machine (Kyutai server runs locally)
- **Real-time Monitoring** - Continuous voice input detection with semantic VAD from Kyutai
- **IDE Integration** - Direct text insertion into code editors
- **Voice Commands** - Custom commands for common actions
- **Command Word Support** - "Flow" prefix for commands (configurable)
- **Pause/Unpause Transcription** - Say "Flow pause" or "Flow unpause"
- **Streaming Output** - Words appear instantly without waiting for local silence detection

## Requirements 

- Ubuntu 20.04+ (other Linux distros may work)
- Python 3.8+
- Working microphone or audio input device
- xdotool (`sudo apt install xdotool` on Ubuntu/Debian)
- PortAudio libraries (`sudo apt install portaudio19-dev`)
- Rust toolchain for installing `moshi-server`

## Installation 

1. Clone the repository
2. Install system + Python dependencies:
   ```bash
   sudo apt install portaudio19-dev python3-dev xdotool ffmpeg
   pip install -r requirements.txt
   ```
3. Install the Kyutai streaming server (requires cargo):
   ```bash
   cargo install --features cuda moshi-server   # omit --features cuda for CPU-only
   ```

## Configuration 

Froshine can be configured using either:
1. Command-line arguments
2. Environment variables in a `.env` file
3. System environment variables

Command-line arguments take precedence over environment variables.

### Environment File

Copy the example configuration file to create your own:
```bash
cp .env.example .env
```

Then edit `.env` to customize your settings. See `.env.example` for available options.

### Audio Input Configuration

By default, Froshine uses your system's default audio input device. You can configure the audio input using environment variables:

- `FROSHINE_AUDIO_DEVICE`: Specify a preferred audio device by name or index
- `FROSHINE_LIST_DEVICES`: Set to "1" to list all available audio devices

Examples:
```bash
# List all available audio devices
FROSHINE_LIST_DEVICES=1 python voice_monitor_command_word.py

# Use a specific device by name (partial match)
FROSHINE_AUDIO_DEVICE="USB" python voice_monitor_command_word.py

# Use a specific device by index
FROSHINE_AUDIO_DEVICE="2" python voice_monitor_command_word.py
```

### Kyutai Streaming Setup

1. Copy or customize the provided TOML config at `configs/config1-stt-en-hf.toml` (English-only, default). A multilingual `configs/config1-stt-en_fr-hf.toml` is also included if you need it. The client can auto-select a smaller config when free VRAM is low. If `log_dir` uses `$HOME` or `~`, auto-start will expand it into a sibling `.expanded.toml` file for portability.
2. Auto-tune the server batch size based on your free GPU memory (defaults: 16 for < 23 GB free VRAM, 32 otherwise):
   ```bash
   python3 scripts/tune_kyutai_batch.py
   ```
   You can override the choice with `FROSHINE_FORCE_BATCH_SIZE` or target a config via `--config` / `FROSHINE_KYUTAI_CONFIG`.
3. Start the Kyutai server locally:
   ```bash
   moshi-server worker --config configs/config1-stt-en-hf.toml
   ```
   Or use the one-shot helper (tunes, then starts the server):
   ```bash
   python3 scripts/run_kyutai_server.py
   ```
4. By default the client expects `ws://127.0.0.1:8908/api/asr-streaming` and the `kyutai-api-key: public_token` header. Override these with `FROSHINE_KYUTAI_WS_URL` and `FROSHINE_KYUTAI_API_KEY` if you are connecting to a remote host or a protected deployment. If your server is listening on a different port, update the websocket URL (auto-start will match it).

## Usage with voice_monitor_command_word.py

This script continuously streams microphone audio (24 kHz float frames) to the Kyutai STT server over websockets and types the transcribed text directly into your active window. Semantic pauses are detected via Kyutai Step messages rather than local silence detection, so words appear as soon as the server decodes them.

Start the script:

```bash
python3 voice_monitor_command_word.py
```

Begin speaking: The system will detect speech and automatically type the transcribed text into your currently focused application.

**Issue commands:**

- Say "Flow enter" to press Enter (use `--word` or `FROSHINE_COMMAND_WORD` to change it).
- Say "Flow save file" to simulate Ctrl+S.
- Say "Flow pause" to stop typing text and stop adding frames to saved microphone
  audio. Capture and local transcription continue so commands still work.
- Say "Flow unpause" or "Flow continue" to resume typing text.
- Stop the script: Say "Flow quit" or "Flow stop", or press Ctrl+C in the terminal to exit.
- Command mode:
  - Say "Flow mode command" to enter command mode (no wake word required for flow commands).
  - Say "Flow mode stop" to exit command mode.

**Flow commands (say "Flow <command>" outside command mode):**

- **Punctuation:** comma, period, colon, semicolon, dash, quote, double quote, question mark, exclamation, newline.
- **Keys:** letters A–Z, digits 0–9 (also zero–nine), space, tab, enter, backspace, escape.
- **Arrows:** up, down, left, right.
- **Mouse:** click left, click right.

**Macros:**

- **Quick save:** say "Flow quick save" (or "quick save" in command mode). Executes right click, short pause, `v`, short pause, Enter, short pause.

Environment / CLI parameters:

- `FROSHINE_AUDIO_DEVICE` or `--device`: select a microphone (name or index).
- `FROSHINE_LIST_DEVICES=1` or `--list-devices`: enumerate inputs.
- `FROSHINE_KYUTAI_WS_URL` or `--ws-url`: websocket endpoint.
- `FROSHINE_KYUTAI_API_KEY` or `--api-key`: API key header for `moshi-server`.
- `FROSHINE_KYUTAI_VAD_HEAD` and `FROSHINE_KYUTAI_VAD_THRESHOLD`: tweak semantic pause detection.
- `FROSHINE_COMMAND_WORD`, `FROSHINE_COMMAND_WORD_ALIASES`, `FROSHINE_COMMAND_WORD_SIMILARITY`, `FROSHINE_REQUIRE_WAKE_WORD`, `--word`, or `--no-wake-word`: configure or disable the wake word requirement. When disabled, commands such as “pause” execute as soon as they are recognized, no prefix needed. The default `flow` setup now includes built-in fallback aliases such as `flo`, `glow`, `flowe`, `fro`, `hello`, and `helo`, and uses a slightly more permissive default similarity threshold (`0.65`).
- `FROSHINE_KYUTAI_CONFIG` (or `--config` in the tuning/server helpers): choose which Kyutai TOML config to tune/run.
- `FROSHINE_AUTO_SERVER=1` (or `--no-auto-server` to disable): auto-start a local `moshi-server` when the websocket is unavailable.
- `FROSHINE_MOSHI_SERVER_ARGS`: extra args forwarded to `moshi-server` when auto-starting (overrides auto-selected `--addr`/`--port` if provided).
- `FROSHINE_AUTO_SERVER_STOP=1`: stop the auto-started server when the client exits.
- `FROSHINE_MOSHI_LOG_LEVEL` (default: `warn`): log level for auto-started `moshi-server` unless overridden in `FROSHINE_MOSHI_SERVER_ARGS`.
- `FROSHINE_MOSHI_READY_TIMEOUT` (default: 30): seconds to wait for the auto-started server to listen.
- `FROSHINE_MOSHI_READY_INTERVAL` (default: 0.5): poll interval while waiting for auto-started readiness.
- Auto-start expands `$HOME`/`~` in the Kyutai config `log_dir`, writing a `.expanded.toml` copy alongside the original config.
- `FROSHINE_KYUTAI_AUTO_CONFIG=1`: auto-select a smaller config when free VRAM is below the threshold.
- `FROSHINE_MIN_FREE_VRAM_EN_MB` (default: 12000): minimum free VRAM to use the 2.6B English model; otherwise the 1B en_fr config is selected.
- `FROSHINE_SAVE_AUDIO` or `--save-audio/--no-save-audio`: save microphone audio to file.
- `FROSHINE_SAVE_TRANSCRIPT` or `--save-transcript/--no-save-transcript`: save transcriptions to a text file.
- `FROSHINE_OUTPUT_DIR` or `--output-dir`: directory for saved audio/transcripts (default: `outputs`).
- `FROSHINE_AUDIO_ROTATE_HOURS` or `--audio-rotate-hours`: rotate audio WAV files every N hours (0 disables; default: 1).
- `FROSHINE_AUDIO_FORMAT` or `--audio-format`: saved audio format (`opus` default, or `wav`).
- `FROSHINE_AUDIO_BITRATE_KBPS` or `--audio-bitrate-kbps`: target bitrate when using Opus (default: 16).
- While transcription is paused, saved microphone audio does not grow. Live capture
  and Kyutai streaming remain active so the spoken unpause command can be recognized.
- `FROSHINE_TEXT_INPUT_MODE` (default: `clipboard`): dictated text injection mode. `clipboard` pastes text via the system clipboard and falls back to typed keystrokes if clipboard tooling is unavailable; `type` keeps the old `xdotool type` behavior.
- `FROSHINE_INPUT_TARGET` (default: `auto`): target profile for dictated text insertion. Supported values are `linux-terminal`, `linux-gui`, `mac`, `windows`, or `auto`. On Linux, `auto` now inspects the focused window class and uses terminal paste shortcuts for common terminal apps, otherwise it uses GUI-editor paste behavior.
- `FROSHINE_PASTE_SHORTCUT`: key chord used after copying dictated text to the clipboard. The default comes from `FROSHINE_INPUT_TARGET`: `ctrl+shift+v` for `linux-terminal`, `ctrl+v` for `linux-gui` and `windows`, and `cmd+v` for `mac`. Override this directly for app-specific behavior.
- Text insertion, key presses, clicks, and window activation now route through an automation backend in the Python client. The current implementation is Linux/X11-first, but this backend seam is intended for future macOS and Windows adapters.
- Saved files are named like `2026-02-21-audio-1.ogg` (Opus) or `2026-02-21-audio-1.wav`, and `2026-02-21-text-1.txt`.

## Troubleshooting 

**Common Issues:**

- **`CUDA_ERROR_COMPAT_NOT_SUPPORTED_ON_DEVICE` / server exits before startup**:
  Run `nvidia-smi` first. If it reports **Driver/library version mismatch**, the
  running NVIDIA kernel driver and installed libraries differ, commonly after a
  driver update. Save your work and reboot, then confirm `nvidia-smi` succeeds
  before starting the client again. Compare the loaded driver with the installed
  module using `cat /proc/driver/nvidia/version` and `modinfo -F version nvidia`.
  If they still differ after reboot, repair the NVIDIA driver installation for
  the running kernel.
  If `nvidia-smi` works but CUDA still reports this error, check whether
  `LD_LIBRARY_PATH` selects a CUDA `compat` directory; forward compatibility
  only supports certain hardware. See
  [NVIDIA's compatibility guide](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html).
  The main client exits with status 1 if its auto-started server dies before the
  first websocket connection, and reports a detected driver/library mismatch.
  A server that is still loading past the readiness timeout is retried, as are
  dropped connections after a working session.
- **ALSA/JACK warnings**: Normal and safe to ignore
- **No audio input**:
  ```bash
  # Check recording devices
  arecord -l
  ```
- **Permission issues**:
  ```bash
  sudo usermod -a -G audio $USER
  # Reboot after running
  ```

## Privacy & Security 

- All audio processing happens locally
- No internet connection required
- No tracking or data collection

## Copyright

Copyright 2025 Adrian Scott

---

**Acknowledgements**:

- Kyutai delayed-stream STT models and `moshi-server`
- PyAudio for audio capture
- websockets/msgpack communities for solid streaming primitives

````
early work in progress

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt

sudo apt install xdotool
````

```
WINDOW_ID=$(xdotool search --name "\(Workspace\) \- Windsurf")
echo $WINDOW_ID
xdotool windowactivate --sync $WINDOW_ID; xdotool type --window $WINDOW_ID --delay 0 "windsurf test froshine"

```

Current mechanism is to start voice recorder, dictate_to_ide.sh, then click in the field of Windsurf I want it to go into.

Next step: voice detection to automatically fire up the recorder.

After that: voice commands to choose window, and especially use Freepoprompt and o1-xml-parser to update files.
