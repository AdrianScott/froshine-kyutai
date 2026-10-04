import unittest

from brovis.commands import CommandConfig, CommandParser


class CommandParserTests(unittest.TestCase):
    def action_pairs(self, text, parser=None):
        parser = parser or CommandParser(CommandConfig())
        return [(action.kind, action.value) for action in parser.parse(text)]

    def test_wake_word_exact_match_routes_command(self):
        actions = self.action_pairs("flow save file")
        self.assertEqual(actions, [("command", "save file")])

    def test_wake_word_alias_routes_command(self):
        actions = self.action_pairs("glow enter")
        self.assertEqual(actions, [("command", "enter")])

    def test_plain_speech_dictates_when_wake_word_required(self):
        actions = self.action_pairs("save file")
        self.assertEqual(actions, [("dictate", "save file")])

    def test_partial_command_buffering(self):
        parser = CommandParser(CommandConfig())
        self.assertEqual(parser.parse("flow click"), [])
        actions = [(action.kind, action.value) for action in parser.parse("left")]
        self.assertEqual(actions, [("flow", ("click", 1))])

    def test_command_mode_does_not_require_wake_word(self):
        parser = CommandParser(CommandConfig(mode="command"))
        actions = [(action.kind, action.value) for action in parser.parse("save file")]
        self.assertEqual(actions, [("command", "save file")])

    def test_enter_and_exit_command_mode(self):
        parser = CommandParser(CommandConfig())
        self.assertEqual(
            [(action.kind, action.value) for action in parser.parse("flow mode command")],
            [("command", "enter command mode")],
        )
        self.assertEqual(
            [(action.kind, action.value) for action in parser.parse("save file")],
            [("command", "save file")],
        )
        self.assertEqual(
            [(action.kind, action.value) for action in parser.parse("mode stop")],
            [("command", "exit command mode")],
        )
        self.assertEqual(
            [(action.kind, action.value) for action in parser.parse("save file")],
            [("dictate", "save file")],
        )

    def test_hybrid_assistant_word_routes_prompt(self):
        parser = CommandParser(CommandConfig(mode="hybrid", assistant_word="ask"))
        actions = [(action.kind, action.value) for action in parser.parse("ask summarize this")]
        self.assertEqual(actions, [("assistant", "summarize this")])

    def test_hybrid_plain_speech_remains_dictation(self):
        parser = CommandParser(CommandConfig(mode="hybrid", assistant_word="ask"))
        actions = [(action.kind, action.value) for action in parser.parse("summarize this")]
        self.assertEqual(actions, [("dictate", "summarize this")])

    def test_reset_conversation_command(self):
        actions = self.action_pairs("flow reset conversation")
        self.assertEqual(actions, [("command", "reset conversation")])


if __name__ == "__main__":
    unittest.main()
