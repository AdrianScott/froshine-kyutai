import unittest
from unittest import mock

from brovis.asr.base import AsrEvent
from brovis.cli import build_parser, cmd_run, run_kyutai_events
from brovis.commands import CommandConfig, CommandParser
from brovis.config import config_from_args


class CliDefaultsTests(unittest.TestCase):
    def test_run_defaults_to_kyutai_dictate(self):
        parser = build_parser()
        args = parser.parse_args(["run"])
        config = config_from_args(args)
        self.assertEqual(config.asr, "kyutai")
        self.assertEqual(config.mode, "dictate")
        self.assertEqual(config.parakeet_mode, "utterance")
        self.assertEqual(config.llm_backend, "llama-cpp")
        self.assertEqual(config.llm_base_url, "http://127.0.0.1:8001/v1")
        self.assertEqual(config.llm_model, "auto")
        self.assertEqual(config.tts, "kokoro")
        self.assertEqual(config.tts_device, "cuda")
        self.assertEqual(config.tts_min_free_vram_mb, 512)
        self.assertEqual(config.kyutai_assistant_silence_sec, 1.2)

    def test_cmd_run_explicit_streaming_initializes_backend_before_branch(self):
        parser = build_parser()
        args = parser.parse_args(["run", "--asr", "parakeet", "--parakeet-mode", "streaming"])
        fake_backend = mock.Mock()
        fake_backend.name = "parakeet"
        fake_backend.device = "cpu"
        fake_router = mock.Mock()

        with (
            mock.patch("brovis.cli.ParakeetAsr", return_value=fake_backend) as asr_class,
            mock.patch("brovis.cli.get_automation_backend", return_value=mock.Mock()),
            mock.patch("brovis.cli.Router", return_value=fake_router),
            mock.patch("brovis.cli.run_streaming_dictation", return_value=0) as run_streaming,
        ):
            self.assertEqual(cmd_run(args), 0)

        asr_class.assert_called_once()
        fake_backend.load.assert_called_once()
        run_streaming.assert_called_once()
        self.assertIs(run_streaming.call_args.args[1], fake_backend)
        self.assertIs(run_streaming.call_args.args[2], fake_router)

    def test_cmd_run_explicit_streaming_fails_when_cuda_vram_guard_trips(self):
        parser = build_parser()
        args = parser.parse_args(
            [
                "run",
                "--asr",
                "parakeet",
                "--parakeet-mode",
                "streaming",
                "--min-free-vram-streaming-mb",
                "6000",
            ]
        )
        fake_backend = mock.Mock()
        fake_backend.name = "parakeet"
        fake_backend.device = "cuda"

        with (
            mock.patch("brovis.cli.ParakeetAsr", return_value=fake_backend),
            mock.patch("brovis.cli.get_automation_backend", return_value=mock.Mock()),
            mock.patch("brovis.cli.Router", return_value=mock.Mock()),
            mock.patch("brovis.cli.detect_vram_mb", return_value=[{"total_mb": 12288, "free_mb": 4829}]),
            mock.patch("brovis.cli.run_streaming_dictation", return_value=0) as run_streaming,
            mock.patch("sys.stderr"),
        ):
            self.assertEqual(cmd_run(args), 2)

        fake_backend.load.assert_called_once()
        run_streaming.assert_not_called()

    def test_cmd_run_default_uses_kyutai_branch(self):
        parser = build_parser()
        args = parser.parse_args(["run"])

        with (
            mock.patch("brovis.cli.cmd_run_kyutai", return_value=0) as run_kyutai,
            mock.patch("brovis.cli.ParakeetAsr") as parakeet_class,
        ):
            self.assertEqual(cmd_run(args), 0)

        run_kyutai.assert_called_once()
        parakeet_class.assert_not_called()


class FakeKyutaiBackend:
    async def stream_microphone(self, audio_device):
        for word in ("flow", "save", "file"):
            yield AsrEvent(text=word, is_final=True)


class FakeAssistantKyutaiBackend:
    async def stream_microphone(self, audio_device):
        yield AsrEvent(text="summarize", is_final=True)
        yield AsrEvent(text="this", is_final=True)
        yield AsrEvent(
            text="",
            is_final=True,
            metadata={"semantic_pause": True},
        )


class FakeHybridKyutaiBackend:
    async def stream_microphone(self, audio_device):
        for word in ("plain", "ask", "summarize", "this"):
            yield AsrEvent(text=word, is_final=True)
        yield AsrEvent(
            text="",
            is_final=True,
            metadata={"semantic_pause": True},
        )


class KyutaiRoutingTests(unittest.IsolatedAsyncioTestCase):
    async def test_word_stream_buffers_and_routes_multiword_command_once(self):
        config = mock.Mock(audio_device=None, assistant_output="log")
        parser = CommandParser(CommandConfig())
        router = mock.Mock()
        router.route.return_value = True
        assistant = mock.Mock()

        result = await run_kyutai_events(
            config,
            FakeKyutaiBackend(),
            parser,
            router,
            assistant,
        )

        self.assertEqual(result, 0)
        routed = [
            action
            for call in router.route.call_args_list
            for action in call.args[0]
        ]
        self.assertEqual(
            [(action.kind, action.value) for action in routed],
            [("command", "save file")],
        )
        assistant.ask.assert_not_called()

    async def test_assistant_words_are_submitted_once_at_semantic_pause(self):
        config = mock.Mock(
            audio_device=None,
            assistant_output="log",
            mode="assistant",
            assistant_word="ask",
        )
        parser = CommandParser(CommandConfig(mode="assistant"))
        router = mock.Mock()
        assistant = mock.Mock()
        assistant.ask.return_value = "done"

        result = await run_kyutai_events(
            config,
            FakeAssistantKyutaiBackend(),
            parser,
            router,
            assistant,
        )

        self.assertEqual(result, 0)
        assistant.ask.assert_called_once_with("summarize this")

    async def test_hybrid_dictates_plain_words_and_buffers_ask_prompt(self):
        config = mock.Mock(
            audio_device=None,
            assistant_output="log",
            mode="hybrid",
            assistant_word="ask",
        )
        parser = CommandParser(CommandConfig(mode="hybrid"))
        router = mock.Mock()
        router.route.return_value = True
        assistant = mock.Mock()
        assistant.ask.return_value = "done"

        await run_kyutai_events(
            config,
            FakeHybridKyutaiBackend(),
            parser,
            router,
            assistant,
        )

        routed = [
            action
            for call in router.route.call_args_list
            for action in call.args[0]
        ]
        self.assertEqual(
            [(action.kind, action.value) for action in routed],
            [("dictate", "plain")],
        )
        assistant.ask.assert_called_once_with("summarize this")


if __name__ == "__main__":
    unittest.main()
