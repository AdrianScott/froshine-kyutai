"""Private local storage and abbreviated paths for user-facing diagnostics."""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
from pathlib import Path


def private_directory(path: Path) -> None:
    """Create missing components privately without chmod on existing parents."""
    if path.is_dir():
        return
    if path.parent != path:
        private_directory(path.parent)
    path.mkdir(mode=0o700, exist_ok=True)


def private_open(path: Path, mode: str):
    """Apply owner-only permissions at creation, even under a permissive umask."""
    def opener(name: str, flags: int) -> int:
        return os.open(name, flags | os.O_NOFOLLOW, 0o600)

    return open(path, mode, encoding=None if "b" in mode else "utf-8", opener=opener)


class PrivateFileHandler(logging.FileHandler):
    def _open(self):
        return private_open(Path(self.baseFilename), self.mode)


def display_path(value: str | Path) -> str:
    """Keep relative names and model URIs intact, shorten absolute local paths."""
    path = Path(value)
    if not path.is_absolute():
        return str(value)
    if path.is_relative_to(Path.cwd()):
        return str(path.relative_to(Path.cwd()))
    if path.is_relative_to(Path.home()):
        return str(Path("~") / path.relative_to(Path.home()))
    return f"…/{path.name}"


def expand_config_log_dir(config_path: Path) -> Path:
    """Prepare the Kyutai log directory and atomically publish expanded TOML."""
    text = config_path.read_text(encoding="utf-8")
    match = re.search(r'^log_dir\s*=\s*("[^"]*")', text, flags=re.MULTILINE)
    if not match:
        return config_path
    original = match.group(1)[1:-1]
    expanded = os.path.expandvars(os.path.expanduser(original))
    if expanded == original:
        return config_path
    private_directory(Path(expanded))
    updated = text[:match.start(1)] + json.dumps(expanded, ensure_ascii=False) + text[match.end(1):]
    destination = config_path.with_suffix(".expanded.toml")
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=config_path.parent, delete=False
    ) as temp:
        try:
            temp.write(updated)
            temp.close()
            os.replace(temp.name, destination)
        finally:
            Path(temp.name).unlink(missing_ok=True)
    return destination
