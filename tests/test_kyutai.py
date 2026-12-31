import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import msgpack
import numpy as np

from brovis.asr.kyutai import (
    KyutaiAsr,
    expand_config_log_dir,
    pack_audio_frame,
    parse_kyutai_message,
    parse_moshi_server_target,
)


class KyutaiBackendTests(unittest.TestCase):
    def test_parse_moshi_server_target_accepts_local_urls(self):
        self.assertEqual(
            parse_moshi_server_target("ws://127.0.0.1:8908/api/asr-streaming"),
            ("127.0.0.1", 8908),
        )
        self.assertEqual(parse_moshi_server_target("ws://example.com:8908/api"), (None, None))

    def test_parse_word_message_returns_asr_event(self):
        payload = msgpack.packb({"type": "Word", "text": "hello"}, use_bin_type=True)
        event = parse_kyutai_message(payload)
        self.assertIsNotNone(event)
        self.assertEqual(event.text, "hello")
        self.assertTrue(event.is_final)

    def test_parse_step_message_is_not_transcript_event(self):
        payload = msgpack.packb({"type": "Step", "prs": [0.1, 0.2]}, use_bin_type=True)
        self.assertIsNone(parse_kyutai_message(payload))

    def test_parse_step_message_emits_semantic_pause(self):
        payload = msgpack.packb(
            {"type": "Step", "prs": [0.1, 0.2, 0.8]},
            use_bin_type=True,
        )
        event = parse_kyutai_message(payload)
        self.assertTrue(event.metadata["semantic_pause"])
        self.assertEqual(event.confidence, 0.8)

    def test_pack_audio_frame_uses_kyutai_msgpack_shape(self):
        payload = pack_audio_frame(np.array([0.0, 0.5], dtype=np.float32))
        data = msgpack.unpackb(payload, raw=False)
        self.assertEqual(data["type"], "Audio")
        self.assertEqual(data["pcm"], [0.0, 0.5])

    def test_build_server_command_adds_addr_port_and_log(self):
        backend = KyutaiAsr(
            ws_url="ws://127.0.0.1:8908/api/asr-streaming",
            api_key="public_token",
            auto_server=True,
            auto_server_stop=True,
            config_path="configs/config1-stt-en-hf.toml",
            ready_timeout=30,
            ready_interval=0.5,
            moshi_log_level="warn",
            moshi_server_args="--foo bar",
        )
        command = backend.build_server_command(Path("config.toml"))
        self.assertEqual(
            command,
            [
                "moshi-server",
                "worker",
                "--config",
                "config.toml",
                "--addr",
                "127.0.0.1",
                "--port",
                "8908",
                "--log",
                "warn",
                "--foo",
                "bar",
            ],
        )

    def test_expand_config_log_dir_writes_expanded_copy(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            config = Path(temp_dir) / "config.toml"
            config.write_text('log_dir = "$HOME/brovis-logs"\n', encoding="utf-8")
            with mock.patch.dict(os.environ, {"HOME": temp_dir}):
                expanded = expand_config_log_dir(config)
            self.assertNotEqual(expanded, config)
            self.assertIn(temp_dir, expanded.read_text(encoding="utf-8"))
            self.assertEqual(expanded.stat().st_mode & 0o777, 0o600)
            self.assertEqual((Path(temp_dir) / "brovis-logs").stat().st_mode & 0o777, 0o700)


class FakeWebSocket:
    def __init__(self, messages=()):
        self.messages = iter(messages)
        self.sent = []

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self.messages)
        except StopIteration:
            raise StopAsyncIteration

    async def send(self, payload):
        self.sent.append(payload)


class KyutaiTransportTests(unittest.IsolatedAsyncioTestCase):
    def make_backend(self):
        return KyutaiAsr(
            ws_url="ws://127.0.0.1:8908/api/asr-streaming",
            api_key="public_token",
            auto_server=False,
            auto_server_stop=False,
            config_path="",
            ready_timeout=1,
            ready_interval=0.01,
            moshi_log_level="warn",
            moshi_server_args="",
            assistant_silence_sec=0.16,
        )

    async def test_send_audio_forwards_frames_until_sentinel(self):
        websocket = FakeWebSocket()
        queue = asyncio.Queue()
        await queue.put(np.array([0.25, -0.5], dtype=np.float32))
        await queue.put(None)

        await self.make_backend()._send_audio(websocket, queue)

        self.assertEqual(len(websocket.sent), 1)
        data = msgpack.unpackb(websocket.sent[0], raw=False)
        self.assertEqual(data, {"type": "Audio", "pcm": [0.25, -0.5]})

    async def test_receive_events_emits_words_then_sentinel(self):
        messages = [
            msgpack.packb({"type": "Step", "prs": [0.1]}, use_bin_type=True),
            msgpack.packb({"type": "Word", "text": "hello"}, use_bin_type=True),
            msgpack.packb({"type": "Word", "text": "world"}, use_bin_type=True),
        ]
        queue = asyncio.Queue()

        await self.make_backend()._receive_events(FakeWebSocket(messages), queue)

        first = await queue.get()
        second = await queue.get()
        self.assertEqual((first.text, second.text), ("hello", "world"))
        self.assertIsNone(await queue.get())

    async def test_receive_events_emits_pause_only_on_rising_edge(self):
        messages = [
            msgpack.packb({"type": "Step", "prs": [0.1, 0.2, 0.8]}, use_bin_type=True),
            msgpack.packb({"type": "Step", "prs": [0.1, 0.2, 0.9]}, use_bin_type=True),
            msgpack.packb({"type": "Step", "prs": [0.1, 0.2, 0.9]}, use_bin_type=True),
            msgpack.packb({"type": "Step", "prs": [0.1, 0.2, 0.1]}, use_bin_type=True),
            msgpack.packb({"type": "Step", "prs": [0.1, 0.2, 0.7]}, use_bin_type=True),
            msgpack.packb({"type": "Step", "prs": [0.1, 0.2, 0.7]}, use_bin_type=True),
        ]
        queue = asyncio.Queue()

        await self.make_backend()._receive_events(FakeWebSocket(messages), queue)

        events = [await queue.get(), await queue.get()]
        self.assertTrue(all(event.metadata["semantic_pause"] for event in events))
        self.assertIsNone(await queue.get())

    async def test_short_pause_does_not_finalize_assistant_prompt(self):
        messages = [
            msgpack.packb({"type": "Step", "prs": [0.1, 0.2, 0.8]}, use_bin_type=True),
            msgpack.packb({"type": "Step", "prs": [0.1, 0.2, 0.1]}, use_bin_type=True),
        ]
        queue = asyncio.Queue()

        await self.make_backend()._receive_events(FakeWebSocket(messages), queue)

        self.assertIsNone(await queue.get())


if __name__ == "__main__":
    unittest.main()
