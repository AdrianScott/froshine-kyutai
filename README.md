# Brovis — Voice dictation, commands and a local AI assistant

Brovis lets you write, control your editor, and talk to an AI assistant by
voice. Speech recognition and the assistant can both run locally.

## Choose a mode

- **Dictation** types into the focused window as you speak. Say “Flow enter”
  to press Enter or “Flow save file” to save your work.
- **Command mode** lets you skip “Flow” when giving a series of commands.
  Say “tab”, “enter”, or “save file” directly. Brovis still types words it
  doesn’t recognize as commands.
- **Assistant mode** sends what you say to a language model when you pause.
  Ask a question directly and Brovis reads the answer aloud by default.
- **Hybrid mode** combines dictation and the assistant. While drafting a
  message, say “ask how can I politely decline an invitation?” Pause for
  the reply, then keep dictating.
- **Whisper voice notes** are a good first choice when accuracy matters more
  than seeing words appear immediately. Whisper transcribes each passage
  when you pause or finish. Press **Space** to record or pause and **Enter**
  to finish. Brovis saves the audio and text
  and can paste each new passage. “Flow enter” stays literal text.

The first four modes use **Kyutai** streaming by default. Voice notes use
**Whisper** (`-x`), which can also transcribe an existing audio file.

## Command reference

| Task | Command after installation |
| --- | --- |
| Dictate continuously with Flow commands and macros | `python3 voice_monitor_command_word.py` |
| Record a note and paste the transcript | `python -m brovis -x` |
| Save a note without pasting | `python -m brovis -x --note-output save` |
| Stream Kyutai dictation with Brovis v2 | `python -m brovis run` |
| Give commands without saying “Flow” | `python -m brovis run --mode command` |
| Ask the assistant questions | `python -m brovis run --mode assistant` |
| Dictate and say “ask” to start a question | `python -m brovis run --mode hybrid` |
| Transcribe your own audio file | `python -m brovis transcribe -x recording.wav` |
| List microphones | `python -m brovis devices` |
| Inspect the configured speech backend | `python -m brovis doctor` |

## Installation

Use Ubuntu with Python 3.12, the version used for the test suite. Live recording
requires a microphone. Text insertion and desktop commands use Linux/X11.

Run these commands from the repository root. Activate the virtual environment
again with `source venv/bin/activate` whenever you open a new terminal.

```bash
sudo apt install python3-venv python3-dev portaudio19-dev xdotool xclip ffmpeg
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

### Whisper setup

Install Faster Whisper and cache the default `large-v3-turbo` model.
The doctor command loads the model without starting a recording session.

```bash
python -m pip install -r requirements-whisper.txt
python -m brovis doctor -x --download-model --load-model
```

`--download-model` permits a download from Hugging Face. Subsequent runs
use cached files. You can also supply a local CTranslate2 model directory
with `--whisper-model`. Whisper notes work independently of Kyutai.

### Kyutai setup

Install the Rust toolchain with Cargo, then install the streaming server.
For a CPU build, omit `--features cuda`.

```bash
cargo install --features cuda moshi-server
```

Both Kyutai clients can start a local server automatically. For manual startup,
see [Kyutai streaming setup](#kyutai-streaming-setup).

## Quickstart

**Try a voice note first.** Run `python -m brovis -x --note-output save` in an
interactive terminal. Press **Space**, wait for **MICROPHONE ON**, speak,
then press **Enter**. Check the printed transcript and saved paths. Press
**q** to exit. Run `python -m brovis -x` to enable pasting.

**For continuous dictation**, run `python3 voice_monitor_command_word.py`.
Wait for “ready to transcribe audio” and the elapsed startup time. Click
in a scratch document, speak a sentence, then say “Flow enter” to start a
new line. Say “Flow quit” to stop.

Review [privacy and saved files](#privacy-and-saved-files) before dictating
sensitive material.

## Whisper voice notes

Natural silences stay in the recording. There is no 12-second limit.
Brovis treats phrases such as “Flow enter” as literal text.

| Key in the focused terminal | Action |
| --- | --- |
| **Space** or **Enter** while idle | Start a note with the microphone initially off. |
| **Space** while recording | Stop capture and transcribe only the new audio. |
| **Space** while paused | Resume the same note after output completes. |
| **Enter** during a note | Finish and transcribe any remaining audio once. |
| **q** | Finish any active note and quit. |
| **Ctrl+C** | Finish and quit during capture, retain the WAV during transcription, or cancel a pending paste. |

By default, Brovis saves the transcript and waits **2 seconds after transcription**
before pasting. Click the destination field during the delay. Return to the
terminal to resume. Brovis discards controls entered during insertion and
keeps the transcript if insertion fails or you cancel it.

```bash
python -m brovis -x -d 1.5
python3 voice_monitor_command_word.py -x -d 1.5
python -m brovis -x -h
```

Both entry points accept `-x` or `--whisper`. Set `-d` (`--paste-delay`)
to `0` for immediate insertion. Choose `--note-output type` for the default
behavior or `--note-output save` to print and save only.

### Recording feedback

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
during the note session and continues in `brovis_commands.log` by default. Redirected output
gets a recording snapshot without cursor-control sequences or repeated meter lines.

### Model and audio options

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

## Continuous dictation and voice commands

Use the legacy script for the Flow commands and macros below. For assistant
and hybrid modes, use the Brovis v2 client. Both stream 24 kHz audio in
80 ms frames and use Kyutai Step messages to detect semantic pauses.
Startup batch tuning reports the selected `lm_model_file` path or model URI.

### Legacy Flow commands

Say “Flow flow” in normal dictation to type the word “flow” once.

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

### Brovis v2 streaming

`python -m brovis run` defaults to Kyutai and dictate mode. To specify the
server and model configuration explicitly, run

```bash
python -m brovis run \
  --kyutai-ws-url ws://127.0.0.1:8908/api/asr-streaming \
  --kyutai-api-key public_token \
  --kyutai-config configs/config1-stt-en-hf.toml
```

## Assistant and hybrid modes

Start a llama.cpp-compatible server with a model loaded. Brovis expects
`http://127.0.0.1:8001/v1` by default. Set `BROVIS_LLM_BASE_URL` to change it.
Install `espeak-ng` for Kokoro speech. The base requirements include Kokoro
and soundfile.

```bash
sudo apt install espeak-ng
python -m brovis doctor --check-llm
python -m brovis run --mode assistant
python -m brovis run --mode hybrid --tts off
```

In assistant mode, speak a prompt directly. Use `--tts off` for text replies.

In hybrid mode, say `ask` followed by a prompt. Brovis sends the complete
prompt after Kyutai detects a semantic pause; other speech remains immediate
dictation. Say `flow reset conversation` to clear LLM history while preserving
the system prompt. Assistant prompt submission requires a sustained 1.2-second
semantic pause by default; tune it with `--kyutai-assistant-silence-sec`.

Kokoro uses CUDA by default. Kokoro loads only after the first assistant response. Use
`--tts-output file` to write 24 kHz WAV files under `--output-dir` without
opening an output device, or `both` to save and play. If CUDA loading or first
synthesis fails, Brovis clears the CUDA cache and retries Kokoro once on CPU.
Before loading, Brovis also requires 512 MiB free VRAM by default; configure
this with `--tts-min-free-vram-mb` or `BROVIS_TTS_MIN_FREE_VRAM_MB`. Use
`--tts-device cpu` to skip the CUDA attempt entirely.

`BROVIS_LLM_MODEL` defaults to `auto`. Brovis uses the model advertised by the
server when exactly one is available; `--llm-model` is needed only when the
server exposes multiple models.

## Experimental Parakeet backend

The base requirements include NeMo. Replace `recording.wav` with your own file.

```bash
python -m brovis doctor --asr parakeet
python -m brovis doctor --asr parakeet --load-model --asr-device cuda
python -m brovis transcribe --asr parakeet recording.wav
python -m brovis run --asr parakeet --parakeet-mode utterance
```

The Parakeet loader normalizes known NeMo/checkpoint config mismatches for `nvidia/parakeet-unified-en-0.6b`. If model loading still fails, run `python -m brovis doctor --asr parakeet --load-model` and include the printed error in the report.

Experimental Parakeet streaming dictation:

```bash
python -m brovis run --asr parakeet --parakeet-mode streaming
```

Lower-latency streaming chunks:

```bash
python -m brovis run --asr parakeet --parakeet-mode streaming --asr-chunk-sec 0.24 --asr-left-context-sec 5.6
```

The Parakeet streaming prototype currently routes dictation only. If you use `--mode command`, `--mode assistant`, or `--mode hybrid`, Brovis falls back to utterance routing so partial hypotheses do not double-fire commands. On CUDA, explicit Parakeet streaming also checks free VRAM after model load; `BROVIS_MIN_FREE_VRAM_STREAMING_MB` defaults to `6000` and can be set to `0` to bypass the guard.

Useful live-audio tuning flags:

- `--device` selects the microphone/webcam by index or name.
- `--sample-rate` defaults to `16000` for Parakeet utterance mode; Kyutai streaming uses 24000 Hz.
- `--frame-ms` defaults to `20` for Parakeet paths; Kyutai streaming uses 80 ms frames.
- `--speech-threshold` raises or lowers the RMS trigger level.
- `--silence-sec` controls how much silence ends an utterance; default `0.45`.
- `--min-utterance-sec` and `--max-utterance-sec` bound utterance length.
- `BROVIS_VERBOSE_DEPS=1` shows suppressed NeMo dependency logs.
- `BROVIS_AUDIO_DEBUG=1` shows suppressed ALSA/JACK/PortAudio probe logs.

## Configuration

Command-line options override environment settings. Both entry points load
`.env`. If you do not already have one, copy [.env.example](.env.example)
and uncomment the settings you need.

```bash
cp .env.example .env
```

The legacy script uses `FROSHINE_*` settings. The v2 package uses `BROVIS_*`
and accepts some legacy settings. Check `python -m brovis run -h` or
`python3 voice_monitor_command_word.py -h` for the options for each client.

### Brovis v2 settings

- `BROVIS_ASR`
- `BROVIS_KYUTAI_WS_URL`, `BROVIS_KYUTAI_API_KEY`, `BROVIS_KYUTAI_AUTO_SERVER`, `BROVIS_KYUTAI_CONFIG`
- `BROVIS_KYUTAI_VAD_HEAD`, `BROVIS_KYUTAI_VAD_THRESHOLD`
- `BROVIS_PARAKEET_MODEL`, `BROVIS_PARAKEET_MODE`, `BROVIS_ASR_DEVICE`
- `BROVIS_MIN_FREE_VRAM_STREAMING_MB`
- `BROVIS_MODE`, `BROVIS_COMMAND_WORD`, `BROVIS_ASSISTANT_WORD`, `BROVIS_REQUIRE_WAKE_WORD`
- `BROVIS_LLM_BACKEND`, `BROVIS_LLM_BASE_URL`, `BROVIS_LLM_MODEL`, `BROVIS_ASSISTANT_OUTPUT`
- `BROVIS_TTS`, `BROVIS_TTS_VOICE`, `BROVIS_TTS_DEVICE`, `BROVIS_OUTPUT_DIR`
- `BROVIS_SAMPLE_RATE`, `BROVIS_SPEECH_THRESHOLD`, `BROVIS_SILENCE_SEC`

### Legacy microphone selection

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
3. Start the server using the launcher so it expands `$HOME` in the supplied
   configs and creates the private log directory. Use the same config you tuned.

   ```bash
   python3 scripts/run_kyutai_server.py --no-tune --config configs/config1-stt-en-hf.toml
   ```
   Or use the one-shot helper (tunes, then starts the server):
   ```bash
   python3 scripts/run_kyutai_server.py
   ```
4. By default the client expects `ws://127.0.0.1:8908/api/asr-streaming` and the `kyutai-api-key: public_token` header. Override these with `FROSHINE_KYUTAI_WS_URL` and `FROSHINE_KYUTAI_API_KEY` if you are connecting to a remote host or a protected deployment. If your server is listening on a different port, update the websocket URL (auto-start will match it).

### Legacy client options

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
- `FROSHINE_SAVE_AUDIO` or `--save-audio` / `--no-save-audio` (`-n`): save microphone audio to file.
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

## Privacy and saved files

### File logging and transcript saving

**File logging is on by default for legacy Kyutai and Whisper.** Legacy
Kyutai logs dictated text and commands to `brovis_commands.log` in the
working directory, even when transcript saving is off. Whisper logs session
diagnostics, including note paths and transcription metadata.

| Legacy Kyutai setting | Default | What it controls |
| --- | --- | --- |
| `--file-logging` / `--no-file-logging` | On | Client log, including commands and dictated text |
| `--save-transcript` / `--no-save-transcript` | Off | Separate text file of dictation |
| `--save-audio` / `--no-save-audio` (`-n`) | Off | Microphone recording |

Set `BROVIS_FILE_LOGGING=0` in `.env` to disable the client log across sessions.
Use `--file-logging` to enable it for one run or `--no-file-logging` to disable it.

```bash
# Keep a separate transcript without writing the client log
python3 voice_monitor_command_word.py --no-file-logging --save-transcript

# Keep the client log without saving a separate transcript
python3 voice_monitor_command_word.py --file-logging --no-save-transcript

# Whisper still saves the note WAV and transcript
python -m brovis -x --no-file-logging
```

Disabling file logging leaves existing logs, terminal output, and server logs
unchanged. Other Brovis v2 backends already log to the terminal by default.

### Local files and permissions

Brovis creates new client logs, transcripts and recordings with owner-only
permissions (`0600`). New output directories use `0700`. Existing files and
directories keep their permissions. Check older logs and recordings separately,
especially if other users can access the working directory.

- Kyutai logs go to `~/.local/state/brovis/kyutai/` with the supplied configs.
  Auto-start and the standalone launcher write a private `.expanded.toml`
  beside the source config. This copy contains the full local path.
- Parakeet uses `~/.cache/brovis/` for Numba and Matplotlib. It honors
  `XDG_CACHE_HOME` and the more specific `NUMBA_CACHE_DIR` and `MPLCONFIGDIR`.
- Routine file status messages show paths relative to the working directory,
  abbreviate the home directory as `~`, or show just the final name after `…/`.
  Errors and third-party output can still contain full paths. Review logs and
  screenshots before sharing them.
- Git ignores WAV, Ogg, Opus, generated transcript names, `.key` and `.pem`
  files even in custom directories. Renamed files may fall outside these rules.

### Recordings and network access

- With local models and local servers, speech processing can run offline after
  setup. Initial model downloads may require internet access. Remote Kyutai
  servers receive microphone audio, and remote language models receive prompts
  and conversation context. Brovis disables ONNX Runtime and Hugging Face
  telemetry before loading Whisper dependencies.
- **Whisper** saves a timestamped mono PCM WAV and a matching UTF-8 transcript.
  Paused intervals are excluded. Failed transcription leaves the WAV for retry.
  The output directory follows `--output-dir`, `FROSHINE_OUTPUT_DIR`,
  `BROVIS_OUTPUT_DIR`, then `outputs/` in descending priority.
- In **legacy Kyutai**, saying “Flow pause”
  stops typing and audio saving while streaming continues to detect “Flow unpause”.
- **Assistant** replies are spoken and logged by default (`speak-log`).
  Use `--assistant-output speak` for speech alone.
- Pasting uses the system clipboard by default. Check which window has focus
  before insertion. Keep recordings, transcripts, logs and `.env` out of Git.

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

## Copyright

Copyright 2025 Adrian Scott

---

**Acknowledgements**:

- Kyutai delayed-stream STT models and `moshi-server`
- PyAudio for audio capture
- websockets/msgpack communities for solid streaming primitives
