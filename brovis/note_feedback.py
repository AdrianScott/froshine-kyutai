"""Terminal-only feedback for voice notes; tones always run with capture off."""

from __future__ import annotations

import logging
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import wave
from contextlib import contextmanager


def status(title: str, *details: str) -> None:
    """Separate state changes from transcript and diagnostic output."""
    divider = "─" * min(60, max(20, shutil.get_terminal_size().columns - 1))
    print(f"\n\n{divider}\n  {title}\n", flush=True)
    for detail in details:
        print(f"  {detail}", flush=True)
    print(divider, flush=True)


class RecordingDisplay:
    def __init__(self, device: str):
        self.device = device
        self.live = sys.stdout.isatty() and os.environ.get("TERM") != "dumb"
        self.drawn = False

    def update(self, frames: int, sample_rate: int, peak: int) -> None:
        if self.drawn and not self.live:
            return
        seconds = frames // sample_rate
        bars = min(10, round(10 * math.sqrt(peak / 32768)))
        meter = "█" * bars + "░" * (10 - bars)
        width = max(1, shutil.get_terminal_size().columns - 1)
        lines = [
            "─" * min(60, width),
            f"  ● RECORDING — MICROPHONE ON    {seconds // 60:02}:{seconds % 60:02}",
            f"  Microphone: {self.device}",
            f"  Audio level: {meter}" + ("  No signal" if peak == 0 else ""),
            "",
            "  SPACE  Pause recording",
            "  ENTER  Finish note    Q / Ctrl+C  Save note and quit",
            "─" * min(60, width),
        ]
        if self.drawn:
            print(f"\033[{len(lines)}A", end="")
        else:
            print("\n\n", end="")
        for line in lines:
            print(("\033[2K" if self.live else "") + line[:width])
        sys.stdout.flush()
        self.drawn = True


def play_cue(kind: str) -> None:
    """Play a short local PCM tone synchronously, before capture can resume."""
    player = shutil.which("paplay") or shutil.which("aplay")
    if player is None:
        # Terminal bell is the dependency-free fallback (may be muted by terminal).
        print("\a", end="", flush=True)
        return
    frequencies = {"start": (660, 880), "pause": (660, 440), "finish": (880, 440, 330)}[kind]
    rate = 16000
    samples = []
    for frequency in frequencies:
        for index in range(1280):
            envelope = min(index / 160, (1279 - index) / 160, 1)
            samples.append(int(5000 * envelope * math.sin(2 * math.pi * frequency * index / rate)))
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav") as tone:
            with wave.open(tone.name, "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(rate)
                audio.writeframes(struct.pack(f"<{len(samples)}h", *samples))
            subprocess.run([player, tone.name], stdin=subprocess.DEVNULL,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=3, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        logging.warning("Recording sound unavailable: %s", exc)


@contextmanager
def file_only_logging():
    """Keep console log records from disrupting the live recording display."""
    handlers = list(logging.getLogger().handlers)
    console = [handler for handler in handlers
               if isinstance(handler, logging.StreamHandler)
               and not isinstance(handler, logging.FileHandler)]
    filters = []
    for handler in console:
        quiet = lambda record: False
        handler.addFilter(quiet)
        filters.append((handler, quiet))
    try:
        yield
    finally:
        for handler, quiet in filters:
            handler.removeFilter(quiet)
