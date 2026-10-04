from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Literal


ActionKind = Literal["dictate", "command", "flow", "macro", "assistant"]


@dataclass(slots=True)
class RoutedAction:
    kind: ActionKind
    value: object
    source_text: str = ""


@dataclass(slots=True)
class CommandConfig:
    command_word: str = "flow"
    command_word_aliases: set[str] = field(default_factory=set)
    wake_word_ratio_threshold: float = 0.65
    require_wake_word: bool = True
    mode: str = "dictate"
    assistant_word: str = "ask"

    def aliases(self) -> set[str]:
        aliases = {normalize_word(self.command_word), *self.command_word_aliases}
        if self.command_word == "flow":
            aliases.update({"flo", "glow", "flowe", "fro", "hello", "helo"})
        return {normalize_word(alias) for alias in aliases if normalize_word(alias)}


CONTROL_PHRASES = {
    ("pause",): "pause",
    ("paws",): "pause",
    ("paus",): "pause",
    ("pawz",): "pause",
    ("unpause",): "unpause",
    ("on", "pause"): "unpause",
    ("onpause",): "unpause",
    ("un", "pause"): "unpause",
    ("continue",): "unpause",
    ("enter",): "enter",
    ("inner",): "enter",
    ("quit",): "quit",
    ("quick",): "quit",
    ("stop",): "quit",
    ("switch", "to", "browser"): "switch to browser",
    ("open", "browser"): "switch to browser",
    ("save", "file"): "save file",
    ("save", "document"): "save file",
    ("reset", "conversation"): "reset conversation",
    ("mode", "command"): "enter command mode",
    ("mode", "stop"): "exit command mode",
    ("flow", "mode", "command"): "enter command mode",
    ("flow", "mode", "stop"): "exit command mode",
}


def build_flow_commands() -> dict[tuple[str, ...], tuple[str, object]]:
    flow_commands: dict[tuple[str, ...], tuple[str, object]] = {}
    for char in "abcdefghijklmnopqrstuvwxyz":
        flow_commands[(char,)] = ("text", char)
    digit_words = {
        "zero": "0",
        "oh": "0",
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
    }
    for word, digit in digit_words.items():
        flow_commands[(word,)] = ("text", digit)
    for digit in "0123456789":
        flow_commands[(digit,)] = ("text", digit)
    for word, mark in {
        "comma": ",",
        "period": ".",
        "dot": ".",
        "colon": ":",
        "semicolon": ";",
        "dash": "-",
        "quote": "'",
    }.items():
        flow_commands[(word,)] = ("text", mark)
    flow_commands[("double", "quote")] = ("text", '"')
    flow_commands[("question", "mark")] = ("text", "?")
    flow_commands[("question",)] = ("text", "?")
    flow_commands[("exclamation", "mark")] = ("text", "!")
    flow_commands[("exclamation",)] = ("text", "!")
    flow_commands[("newline",)] = ("key", "Return")
    flow_commands[("space",)] = ("text", " ")
    flow_commands[("tab",)] = ("key", "Tab")
    flow_commands[("backspace",)] = ("key", "BackSpace")
    flow_commands[("escape",)] = ("key", "Escape")
    flow_commands[("esc",)] = ("key", "Escape")
    flow_commands[("up",)] = ("key", "Up")
    flow_commands[("down",)] = ("key", "Down")
    flow_commands[("left",)] = ("key", "Left")
    flow_commands[("right",)] = ("key", "Right")
    flow_commands[("click", "left")] = ("click", 1)
    flow_commands[("click", "right")] = ("click", 3)
    return flow_commands


FLOW_COMMANDS = build_flow_commands()
MACROS = {
    ("quick", "save"): [
        ("click", 3),
        ("sleep", 0.15),
        ("text", "v"),
        ("sleep", 0.1),
        ("key", "Return"),
        ("sleep", 0.1),
    ],
}

CONTROL_PHRASES_BY_LEN = sorted(CONTROL_PHRASES.keys(), key=len, reverse=True)
FLOW_COMMANDS_BY_LEN = sorted(FLOW_COMMANDS.keys(), key=len, reverse=True)
MACRO_PHRASES_BY_LEN = sorted(MACROS.keys(), key=len, reverse=True)
PHRASE_PREFIXES = {
    phrase[:index]
    for phrase in (*CONTROL_PHRASES.keys(), *FLOW_COMMANDS.keys(), *MACROS.keys())
    for index in range(1, len(phrase))
}


def normalize_word(word: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", word.lower())


def match_phrase(tokens: list[str], start: int, phrases, phrase_map):
    for phrase in phrases:
        length = len(phrase)
        if start + length <= len(tokens) and tokens[start : start + length] == list(phrase):
            return phrase_map[phrase], length
    return None, 0


class CommandParser:
    def __init__(self, config: CommandConfig):
        self.config = config
        self.command_mode = config.mode == "command"
        self.pending_command_word: str | None = None
        self.pending_command_tokens: list[str] = []
        self.pending_command_words: list[str] = []
        self.pending_mode_tokens: list[str] = []
        self.pending_mode_words: list[str] = []

    def is_wake_word(self, token: str) -> bool:
        norm = normalize_word(token)
        aliases = self.config.aliases()
        if not norm:
            return False
        if norm in aliases:
            return True
        command_word = normalize_word(self.config.command_word)
        if abs(len(norm) - len(command_word)) <= 1:
            return SequenceMatcher(None, norm, command_word).ratio() >= self.config.wake_word_ratio_threshold
        return False

    def parse(self, text: str) -> list[RoutedAction]:
        words = text.split()
        if not words:
            return []
        tokens = [normalize_word(word) for word in words]

        if self.config.mode == "assistant":
            return [RoutedAction("assistant", text, text)]

        if self.config.mode == "hybrid":
            assistant_token = normalize_word(self.config.assistant_word)
            if tokens and tokens[0] == assistant_token:
                prompt = " ".join(words[1:]).strip()
                return [RoutedAction("assistant", prompt, text)] if prompt else []

        if self.command_mode or not self.config.require_wake_word:
            return self._parse_direct(words, tokens)
        return self._parse_wake_scoped(words, tokens)

    def _parse_direct(self, words: list[str], tokens: list[str]) -> list[RoutedAction]:
        actions: list[RoutedAction] = []
        if self.pending_mode_tokens:
            words = self.pending_mode_words + words
            tokens = self.pending_mode_tokens + tokens
            self.pending_mode_tokens.clear()
            self.pending_mode_words.clear()
        if tokens and self.is_wake_word(tokens[0]):
            words = words[1:]
            tokens = tokens[1:]

        index = 0
        dictated: list[str] = []
        while index < len(tokens):
            action, consumed = self._match_action(tokens, words, index)
            if action:
                if dictated:
                    actions.append(RoutedAction("dictate", " ".join(dictated), " ".join(dictated)))
                    dictated.clear()
                actions.append(action)
                index += consumed
                continue
            remaining = tuple(tokens[index:])
            if remaining in PHRASE_PREFIXES:
                self.pending_mode_tokens[:] = list(remaining)
                self.pending_mode_words[:] = words[index:]
                break
            dictated.append(words[index])
            index += 1
        if dictated:
            text = " ".join(dictated)
            actions.append(RoutedAction("dictate", text, text))
        return actions

    def _parse_wake_scoped(self, words: list[str], tokens: list[str]) -> list[RoutedAction]:
        actions: list[RoutedAction] = []
        dictated: list[str] = []
        in_command_scope = False

        if self.pending_command_word:
            if tokens and self.is_wake_word(tokens[0]):
                dictated.append(self.config.command_word)
            else:
                in_command_scope = True
            self.pending_command_word = None
        if self.pending_command_tokens:
            in_command_scope = True
            words = self.pending_command_words + words
            tokens = self.pending_command_tokens + tokens
            self.pending_command_tokens.clear()
            self.pending_command_words.clear()

        index = 0
        while index < len(tokens):
            if self.is_wake_word(tokens[index]):
                if index < len(tokens) - 1:
                    if self.is_wake_word(tokens[index + 1]):
                        dictated.append(words[index])
                        index += 2
                        continue
                    in_command_scope = True
                    index += 1
                    continue
                self.pending_command_word = self.config.command_word
                index += 1
                continue

            if in_command_scope:
                action, consumed = self._match_action(tokens, words, index)
                if action:
                    if dictated:
                        text = " ".join(dictated)
                        actions.append(RoutedAction("dictate", text, text))
                        dictated.clear()
                    actions.append(action)
                    index += consumed
                    in_command_scope = False
                    continue
                remaining = tuple(tokens[index:])
                if remaining in PHRASE_PREFIXES:
                    self.pending_command_tokens[:] = list(remaining)
                    self.pending_command_words[:] = words[index:]
                    break
                dictated.append(words[index])
                in_command_scope = False
                index += 1
                continue

            dictated.append(words[index])
            index += 1

        if dictated:
            text = " ".join(dictated)
            actions.append(RoutedAction("dictate", text, text))
        return actions

    def _match_action(self, tokens: list[str], words: list[str], index: int) -> tuple[RoutedAction | None, int]:
        command, consumed = match_phrase(tokens, index, CONTROL_PHRASES_BY_LEN, CONTROL_PHRASES)
        if command:
            self._update_mode(command)
            return RoutedAction("command", command, " ".join(words[index : index + consumed])), consumed
        macro, consumed = match_phrase(tokens, index, MACRO_PHRASES_BY_LEN, MACROS)
        if macro:
            return RoutedAction("macro", macro, " ".join(words[index : index + consumed])), consumed
        flow, consumed = match_phrase(tokens, index, FLOW_COMMANDS_BY_LEN, FLOW_COMMANDS)
        if flow:
            return RoutedAction("flow", flow, " ".join(words[index : index + consumed])), consumed
        return None, 0

    def _update_mode(self, command: str) -> None:
        if command == "enter command mode":
            self.command_mode = True
        elif command == "exit command mode":
            self.command_mode = False
