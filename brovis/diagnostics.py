from __future__ import annotations

import logging
import subprocess


def detect_vram_mb() -> list[dict[str, int]] | None:
    try:
        output = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
    except Exception:
        return None

    readings: list[dict[str, int]] = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            readings.append({"total_mb": int(float(parts[0])), "free_mb": int(float(parts[1]))})
        except ValueError:
            continue
    return readings or None


def log_vram(label: str) -> None:
    readings = detect_vram_mb()
    if not readings:
        logging.info("VRAM %s: nvidia-smi unavailable", label)
        return
    for index, reading in enumerate(readings):
        logging.info(
            "VRAM %s gpu=%s total_mb=%s free_mb=%s",
            label,
            index,
            reading["total_mb"],
            reading["free_mb"],
        )
