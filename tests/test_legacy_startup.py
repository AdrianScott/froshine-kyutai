import asyncio
import subprocess
import unittest
from types import SimpleNamespace
from unittest import mock

import voice_monitor_command_word as legacy


class StartupDiagnosticTests(unittest.TestCase):
    def test_driver_mismatch_reports_reboot_instead_of_reconnect(self):
        for stream in ("stdout", "stderr"):
            with self.subTest(stream=stream):
                output = {"stdout": "", "stderr": ""}
                output[stream] = (
                    "Failed to initialize NVML: Driver/library version mismatch"
                )
                result = subprocess.CompletedProcess(["nvidia-smi"], 18, **output)
                with mock.patch.object(legacy.subprocess, "run", return_value=result):
                    error = legacy.moshi_startup_error(1)
                self.assertIsInstance(error, legacy.MoshiServerStartupError)
                self.assertIn("exited with code 1", str(error))
                self.assertIn("Reboot", str(error))

    def test_missing_or_unresponsive_nvidia_smi_preserves_server_error(self):
        errors = (FileNotFoundError(), subprocess.TimeoutExpired("nvidia-smi", 5))
        for error in errors:
            with self.subTest(error=error):
                with mock.patch.object(legacy.subprocess, "run", side_effect=error):
                    message = str(legacy.moshi_startup_error(2))
                self.assertIn("exited with code 2", message)
                self.assertNotIn("Reboot", message)

    def test_healthy_nvidia_driver_does_not_recommend_reboot(self):
        result = subprocess.CompletedProcess(["nvidia-smi"], 0, "GPU ready", "")
        with mock.patch.object(legacy.subprocess, "run", return_value=result):
            message = str(legacy.moshi_startup_error(1))
        self.assertIn("Check the server error above", message)
        self.assertNotIn("Reboot", message)

    def test_main_returns_failure_status_on_startup_error(self):
        args = SimpleNamespace(
            word=None, no_wake_word=False, file_logging=False,
            ws_url="ws://127.0.0.1:8908/api/asr-streaming",
        )
        with (
            mock.patch.object(legacy, "parse_args", return_value=args),
            mock.patch.object(legacy, "USE_WAKE_WORD"),
            mock.patch.object(
                legacy, "run_async",
                side_effect=legacy.MoshiServerStartupError("failed"),
            ),
            mock.patch("builtins.print"),
            self.assertLogs(level="ERROR") as logs,
        ):
            self.assertEqual(legacy.main(), 1)
        self.assertIn("failed", logs.output[0])


class StartupConnectionTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.args = SimpleNamespace(
            ws_url="ws://127.0.0.1:8908/api/asr-streaming",
            api_key="",
            no_auto_server=False,
        )
        self.process = mock.Mock(returncode=1)
        self.process.poll.return_value = 1
        self.recorder = mock.Mock()
        patcher = mock.patch.multiple(
            legacy, running=True, server_process=None, AUTO_SERVER=True,
            startup_ready_started_at=None, shutdown_event=asyncio.Event(),
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        diagnostics = mock.patch.object(
            legacy, "moshi_startup_error",
            return_value=legacy.MoshiServerStartupError("worker exited"),
        )
        diagnostics.start()
        self.addCleanup(diagnostics.stop)

    async def test_dead_worker_stops_waiting_before_socket_retry(self):
        with mock.patch.object(legacy.asyncio, "open_connection") as connect:
            with self.assertRaisesRegex(
                legacy.MoshiServerStartupError, "worker exited"
            ):
                await legacy.wait_for_moshi_server(self.args.ws_url, self.process)
        connect.assert_not_called()

    async def test_live_worker_readiness_timeout_is_not_fatal(self):
        self.process.poll.return_value = None
        with (
            mock.patch.object(legacy, "AUTO_SERVER_READY_TIMEOUT", 0),
            self.assertLogs(level="WARNING"),
        ):
            ready = await legacy.wait_for_moshi_server(self.args.ws_url, self.process)
        self.assertFalse(ready)

    async def test_dead_worker_does_not_enter_connection_refused_loop(self):
        connection = mock.MagicMock()
        connection.__aenter__.side_effect = ConnectionRefusedError()
        with (
            mock.patch.object(legacy.websockets, "connect", return_value=connection) as connect,
            mock.patch.object(legacy, "start_kyutai_server", return_value=self.process),
        ):
            with self.assertRaises(legacy.MoshiServerStartupError):
                await legacy.kyutai_stream_loop(self.args, asyncio.Queue(), self.recorder)
        connect.assert_called_once()
        self.recorder.start.assert_not_called()

    async def test_launch_failure_exits_instead_of_retrying(self):
        connection = mock.MagicMock()
        connection.__aenter__.side_effect = ConnectionRefusedError()
        with (
            mock.patch.object(legacy.websockets, "connect", return_value=connection),
            mock.patch.object(
                legacy, "start_kyutai_server",
                side_effect=FileNotFoundError("moshi-server missing"),
            ),
        ):
            with self.assertRaisesRegex(
                legacy.MoshiServerStartupError, "moshi-server missing"
            ):
                await legacy.kyutai_stream_loop(self.args, asyncio.Queue(), self.recorder)

    async def test_worker_death_after_readiness_timeout_is_fatal(self):
        connection = mock.MagicMock()
        connection.__aenter__.side_effect = ConnectionRefusedError()
        with (
            mock.patch.object(legacy.websockets, "connect", return_value=connection) as connect,
            mock.patch.object(legacy, "start_kyutai_server", return_value=self.process),
            mock.patch.object(legacy, "wait_for_moshi_server", return_value=False),
            self.assertLogs(level="WARNING"),
        ):
            with self.assertRaises(legacy.MoshiServerStartupError):
                await legacy.kyutai_stream_loop(self.args, asyncio.Queue(), self.recorder)
        connect.assert_called_once()

    async def test_drop_after_successful_connection_keeps_retrying(self):
        self.process.poll.return_value = None
        websocket = mock.Mock()
        connection = mock.MagicMock()
        connection.__aenter__.side_effect = [
            ConnectionRefusedError(), websocket, ConnectionRefusedError()
        ]
        retries = 0

        async def disconnect(*args):
            self.process.poll.return_value = 1
            raise ConnectionError("server restarted")

        async def receive(*args):
            await asyncio.Event().wait()

        async def retry(*args):
            nonlocal retries
            retries += 1
            if retries == 2:
                legacy.running = False

        with (
            mock.patch.object(legacy.websockets, "connect", return_value=connection) as connect,
            mock.patch.object(legacy, "start_kyutai_server", return_value=self.process) as start,
            mock.patch.object(legacy, "wait_for_moshi_server", return_value=True),
            mock.patch.object(legacy, "send_audio_data", side_effect=disconnect),
            mock.patch.object(legacy, "receive_server_messages", side_effect=receive),
            mock.patch.object(legacy.asyncio, "sleep", side_effect=retry),
            self.assertLogs(level="ERROR"),
        ):
            await legacy.kyutai_stream_loop(self.args, asyncio.Queue(), self.recorder)
        self.assertEqual(connect.call_count, 3)
        start.assert_called_once()


if __name__ == "__main__":
    unittest.main()
