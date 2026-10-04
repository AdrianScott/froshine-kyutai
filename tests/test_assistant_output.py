import unittest

from brovis.assistant_output import _outputs_for_mode, output_assistant_response


class FakeRouter:
    def __init__(self):
        self.typed = []

    def type_text(self, text, add_space=False):
        self.typed.append((text, add_space))


class AssistantOutputTests(unittest.TestCase):
    def test_outputs_for_modes(self):
        self.assertEqual(_outputs_for_mode("speak-log"), {"speak", "log"})
        self.assertEqual(_outputs_for_mode("type-log"), {"type", "log"})
        self.assertEqual(_outputs_for_mode("all"), {"speak", "log", "type"})
        self.assertEqual(_outputs_for_mode("type"), {"type"})

    def test_type_output_types_response(self):
        router = FakeRouter()
        output_assistant_response("hello", "type", router)
        self.assertEqual(router.typed, [("hello", True)])

    def test_speak_output_uses_tts_when_configured(self):
        router = FakeRouter()
        tts = unittest.mock.Mock()
        output_assistant_response("hello", "speak", router, tts)
        tts.speak.assert_called_once_with("hello")


if __name__ == "__main__":
    unittest.main()
