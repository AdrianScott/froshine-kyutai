from __future__ import annotations

import logging
import time

from brovis.automation import AutomationBackend
from brovis.commands import RoutedAction


class Router:
    def __init__(self, automation: AutomationBackend):
        self.automation = automation
        self.is_paused = False
        self.typed_history = ""

    def route(self, actions: list[RoutedAction]) -> bool:
        keep_running = True
        for action in actions:
            if action.kind == "dictate":
                if not self.is_paused:
                    self.type_text(str(action.value), add_space=True)
            elif action.kind == "command":
                keep_running = self.execute_command(str(action.value)) and keep_running
            elif action.kind == "flow":
                self.execute_flow_action(action.value)
            elif action.kind == "macro":
                self.execute_macro(action.value)
            elif action.kind == "assistant":
                logging.info("Assistant prompt routed: %s", action.value)
                print(action.value)
        return keep_running

    def type_text(self, text: str, add_space: bool = False) -> None:
        prefix = " " if self.typed_history and self.typed_history[-1] in {".", "!", "?"} else ""
        payload = prefix + text
        if add_space and payload and payload[-1] not in {".", "!", "?", " "}:
            payload += " "
        self.automation.insert_text(payload)
        self.typed_history += payload

    def execute_command(self, command: str) -> bool:
        logging.info("Command recognized: %s", command)
        if command == "quit":
            return False
        if command == "enter":
            self.automation.press_key("Return")
        elif command == "switch to browser":
            self.automation.activate_window_by_name("Browser")
        elif command == "save file":
            self.automation.press_key("ctrl+s")
        elif command == "pause":
            self.is_paused = True
        elif command == "unpause":
            self.is_paused = False
        return True

    def execute_flow_action(self, action) -> None:
        action_type, value = action
        if action_type == "text":
            self.type_text(str(value), add_space=False)
        elif action_type == "key":
            self.automation.press_key(str(value))
        elif action_type == "click":
            self.automation.click(int(value))

    def execute_macro(self, steps) -> None:
        for action_type, value in steps:
            if action_type == "sleep":
                time.sleep(float(value))
            else:
                self.execute_flow_action((action_type, value))
