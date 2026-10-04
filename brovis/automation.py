from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import time


TERMINAL_WINDOW_CLASSES = {
    "gnome-terminal",
    "gnome-terminal-server",
    "ptyxis",
    "kgx",
    "tilix",
    "xfce4-terminal",
    "konsole",
    "xterm",
    "uxterm",
    "rxvt",
    "urxvt",
    "alacritty",
    "kitty",
    "wezterm",
    "st",
    "tabby",
    "terminator",
    "io.elementary.terminal",
    "org.gnome.console",
}


class AutomationBackend:
    def insert_text(self, text: str) -> None:
        raise NotImplementedError

    def press_key(self, key: str) -> None:
        raise NotImplementedError

    def click(self, button: int) -> None:
        raise NotImplementedError

    def activate_window_by_name(self, name: str) -> None:
        raise NotImplementedError


class LinuxX11AutomationBackend(AutomationBackend):
    def __init__(self, text_input_mode: str = "clipboard", input_target: str = "auto"):
        self.text_input_mode = text_input_mode
        self.input_target = input_target

    def insert_text(self, text: str) -> None:
        if not text:
            return
        if self.text_input_mode == "clipboard" and paste_text_via_clipboard(text, self.input_target):
            return
        subprocess.run(
            ["xdotool", "type", "--clearmodifiers", "--delay", "0", "--", text],
            check=False,
        )

    def press_key(self, key: str) -> None:
        subprocess.run(["xdotool", "key", key], check=False)

    def click(self, button: int) -> None:
        subprocess.run(["xdotool", "click", str(button)], check=False)

    def activate_window_by_name(self, name: str) -> None:
        subprocess.run(["xdotool", "search", "--name", name, "windowactivate"], check=False)


class UnsupportedAutomationBackend(AutomationBackend):
    def insert_text(self, text: str) -> None:
        logging.warning("Text insertion unavailable on this platform: %r", text)

    def press_key(self, key: str) -> None:
        logging.warning("Key automation unavailable on this platform: %s", key)

    def click(self, button: int) -> None:
        logging.warning("Mouse automation unavailable on this platform: %s", button)

    def activate_window_by_name(self, name: str) -> None:
        logging.warning("Window activation unavailable on this platform: %s", name)


def get_automation_backend() -> AutomationBackend:
    if os.name != "nt" and sys.platform != "darwin" and shutil.which("xdotool"):
        return LinuxX11AutomationBackend(
            text_input_mode=os.getenv("BROVIS_TEXT_INPUT_MODE", "clipboard"),
            input_target=os.getenv("BROVIS_INPUT_TARGET", "auto"),
        )
    return UnsupportedAutomationBackend()


def get_clipboard_commands() -> tuple[list[str] | None, list[str] | None]:
    if sys.platform == "darwin":
        return (["pbcopy"] if shutil.which("pbcopy") else None, ["pbpaste"] if shutil.which("pbpaste") else None)
    if os.name == "nt":
        read_cmd = ["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"] if shutil.which("powershell") else None
        return (["clip.exe"] if shutil.which("clip.exe") else None, read_cmd)
    if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-copy"):
        return ["wl-copy", "--type", "text/plain"], ["wl-paste", "--no-newline"] if shutil.which("wl-paste") else None
    if shutil.which("xclip"):
        return ["xclip", "-selection", "clipboard", "-in"], ["xclip", "-selection", "clipboard", "-out"]
    if shutil.which("xsel"):
        return ["xsel", "--clipboard", "--input"], ["xsel", "--clipboard", "--output"]
    return None, None


def read_clipboard_text(read_cmd: list[str] | None) -> str | None:
    if not read_cmd:
        return None
    try:
        return subprocess.run(read_cmd, check=True, capture_output=True, text=True).stdout
    except Exception as exc:
        logging.warning("Failed to read clipboard for restore: %s", exc)
        return None


def write_clipboard_text(copy_cmd: list[str] | None, text: str) -> bool:
    if not copy_cmd:
        return False
    try:
        subprocess.run(copy_cmd, input=text, text=True, check=True)
        return True
    except Exception as exc:
        logging.warning("Failed to write clipboard text: %s", exc)
        return False


def get_active_window_class() -> str | None:
    if os.name == "nt" or sys.platform == "darwin":
        return None
    if not shutil.which("xdotool") or not shutil.which("xprop"):
        return None
    try:
        window_id = subprocess.run(["xdotool", "getactivewindow"], check=True, capture_output=True, text=True).stdout.strip()
        if not window_id:
            return None
        output = subprocess.run(["xprop", "-id", window_id, "WM_CLASS"], check=True, capture_output=True, text=True).stdout.strip()
        match = re.search(r'=\s*"([^"]+)"(?:,\s*"([^"]+)")?', output)
        if not match:
            return None
        classes = [part.lower() for part in match.groups() if part]
        for window_class in classes:
            if window_class in TERMINAL_WINDOW_CLASSES:
                return window_class
        return classes[0] if classes else None
    except Exception as exc:
        logging.debug("Failed to detect active window class: %s", exc)
        return None


def resolve_paste_shortcut(input_target: str) -> str:
    if input_target == "auto":
        window_class = get_active_window_class()
        input_target = "linux-terminal" if window_class in TERMINAL_WINDOW_CLASSES else "linux-gui"
    if input_target == "mac":
        return "cmd+v"
    if input_target == "linux-terminal":
        return "ctrl+shift+v"
    return "ctrl+v"


def paste_text_via_clipboard(text: str, input_target: str = "auto") -> bool:
    copy_cmd, read_cmd = get_clipboard_commands()
    if not copy_cmd:
        return False
    previous_clipboard = read_clipboard_text(read_cmd)
    if not write_clipboard_text(copy_cmd, text):
        return False
    try:
        subprocess.run(["xdotool", "key", "--clearmodifiers", resolve_paste_shortcut(input_target)], check=True)
        return True
    except Exception as exc:
        logging.warning("Clipboard paste failed; falling back to typed text: %s", exc)
        return False
    finally:
        if previous_clipboard is not None:
            time.sleep(0.1)
            if read_clipboard_text(read_cmd) == text:
                write_clipboard_text(copy_cmd, previous_clipboard)
