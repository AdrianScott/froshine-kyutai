# Repository Guidelines

## Project Structure & Module Organization
Core runtime logic lives in `voice_monitor_command_word.py`, which streams microphone audio to a Kyutai STT server over websockets and then emits keystrokes via `xdotool`. Kyutai server configs reside in `configs/`, and helper scripts such as `record_voice.sh` and `dictate_to_ide.sh` orchestrate local recording and IDE injection. Experimental ASR ideas (e.g., `transcribe_froshine.py`) live at the root alongside assets like `input.wav`, rolling logs (`brovis_commands.log`), and plan notes; keep large captures out of version control.

## Build, Test, and Development Commands
Create an isolated environment and install toolchains before coding:
```bash
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
sudo apt install xdotool portaudio19-dev ffmpeg
```
Run the primary loop locally with `python3 voice_monitor_command_word.py [--ws-url ws://...] [--api-key ...] [--no-wake-word]` and point `FROSHINE_AUDIO_DEVICE` via `.env` when testing custom hardware. Before launching the Kyutai server, run `python3 scripts/tune_kyutai_batch.py` to set the `configs/config1-stt-en-hf.toml` batch size (16 for <23 GB free VRAM, otherwise 32), then start it with `moshi-server worker --config configs/config1-stt-en-hf.toml` (or let the client auto-start it). For one-off file transcription use `python3 transcribe_froshine.py input.wav` (depends on torch/transformers). Keep `dictate_to_ide.sh` executable (`chmod +x`) so agents can trigger IDE typing flows during manual validation.

## Coding Style & Naming Conventions
Python modules follow standard PEP 8 conventions: 4-space indentation, snake_case functions, and upper-case constants for configuration (`COMMAND_WORD`, `SEMANTIC_VAD_HEAD`). Import order mirrors stdlib → third-party → local modules. Keep websocket/audio streaming logic non-blocking (asyncio for network, background thread for audio) and document new env/CLI knobs when extending it. When adding commands or environment knobs, update both the `COMMANDS` dictionaries and related docstrings so the speech workflow stays discoverable. Favor explicit logging via the configured `logging` module writing to `brovis_commands.log`.

## Testing Guidelines
Run `python -m unittest discover -s tests -v` in the activated virtual environment. The suite uses fake models and audio devices; assistant integration tests bind a temporary localhost HTTP server. Also perform manual smoke tests for hardware changes: (1) launch `moshi-server` with the provided config (or let the client auto-start it), (2) run `python3 voice_monitor_command_word.py --ws-url ws://127.0.0.1:8908/api/asr-streaming`, (3) speak commands and verify immediate IDE output plus Step-event logs. When touching the streaming client, simulate drop/reconnect scenarios by restarting `moshi-server`, and describe reproduction steps (including audio devices/env vars) in the PR so others can re-run them.

## Commit & Pull Request Guidelines
Commits in `git log` use concise, sentence-style summaries (`fix install instructions; Update README.md`). Keep subject lines under ~72 chars, describe both code and doc impact, and group related changes. Pull requests should include: purpose, bullet list of key changes, testing steps (commands/output), and any screenshots demonstrating IDE automation. Link to tracking issues when available, and call out new dependencies or environment variables so downstream agents update their local `.env` and installation scripts accordingly.

## Security & Configuration Tips
Never check sensitive `.env` data or WAV captures into git. Use `.env.example` as the contract for configurable settings; whenever you introduce a new knob, document it there and in `README.md`. The application is intentionally offline—avoid adding telemetry or network calls without explicit approval, and double-check that new dependencies respect local-only execution.

## Cross-Platform Considerations (macOS/Windows)
If asked to expand platform support, assess:
- Input automation replacements for `xdotool` (macOS: AppleScript/Quartz; Windows: PowerShell/SendInput/AutoHotkey).
- Audio capture stack parity (PyAudio/PortAudio availability and device enumeration).
- Kyutai server availability on macOS/Windows (native build vs. Docker/WSL2) and GPU backend constraints.
- Whether platform support should be in the same codebase with adapters or split into per-platform launchers.
