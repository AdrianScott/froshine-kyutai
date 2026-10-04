from __future__ import annotations

import asyncio
import contextlib
import inspect
import logging
import math
import os
import re
import shlex
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import msgpack
import numpy as np
import websockets

from brovis.asr.base import AsrEvent
from brovis.audio import get_input_device_info, require_pyaudio
from brovis.diagnostics import detect_vram_mb
from brovis.logging_utils import suppress_stderr

SAMPLE_RATE = 24000
FRAME_MS = 80
CHANNELS = 1
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "0.0.0.0"}
DEFAULT_EN_CONFIG = Path("configs/config1-stt-en-hf.toml")
DEFAULT_EN_FR_CONFIG = Path("configs/config1-stt-en_fr-hf.toml")
DEFAULT_MIN_FREE_VRAM_EN_MB = 12000


class KyutaiUnavailableError(RuntimeError):
    pass


class KyutaiAsr:
    name = "kyutai"

    def __init__(
        self,
        *,
        ws_url: str,
        api_key: str,
        auto_server: bool,
        auto_server_stop: bool,
        config_path: str,
        ready_timeout: float,
        ready_interval: float,
        moshi_log_level: str,
        moshi_server_args: str,
        vad_head: int = 2,
        vad_threshold: float = 0.5,
        assistant_silence_sec: float = 1.2,
    ):
        self.ws_url = ws_url
        self.api_key = api_key
        self.auto_server = auto_server
        self.auto_server_stop = auto_server_stop
        self.config_path = Path(config_path).expanduser() if config_path else None
        self.ready_timeout = ready_timeout
        self.ready_interval = ready_interval
        self.vad_head = vad_head
        self.vad_threshold = vad_threshold
        self.assistant_silence_sec = assistant_silence_sec
        self.moshi_log_level = moshi_log_level
        self.moshi_server_args = moshi_server_args
        self.server_process: subprocess.Popen | None = None
        self.device = "server"

    def load(self) -> None:
        return

    async def stream_microphone(self, audio_device: str | None):
        audio_queue: asyncio.Queue[np.ndarray | None] = asyncio.Queue(maxsize=200)
        event_queue: asyncio.Queue[AsrEvent | None] = asyncio.Queue()
        producer: _AudioFrameProducer | None = None
        attempted_auto_start = False
        backoff = 1.0
        started_at: float | None = None
        loop = asyncio.get_running_loop()

        try:
            while True:
                try:
                    headers = {"kyutai-api-key": self.api_key} if self.api_key else {}
                    logging.info("Connecting to Kyutai server at %s", self.ws_url)
                    async with self._connect(headers) as websocket:
                        if producer is None or not producer.running.is_set():
                            producer = _AudioFrameProducer(loop, audio_queue, audio_device)
                            producer.start()
                            logging.info(
                                "Kyutai connected; streaming from %s at %s Hz",
                                producer.device_name,
                                SAMPLE_RATE,
                            )
                            print(
                                f"Streaming from {producer.device_name} to Kyutai at "
                                f"{SAMPLE_RATE} Hz. Press Ctrl+C to stop."
                            )
                        backoff = 1.0
                        sender = asyncio.create_task(self._send_audio(websocket, audio_queue))
                        receiver = asyncio.create_task(self._receive_events(websocket, event_queue))
                        try:
                            while True:
                                event_task = asyncio.create_task(event_queue.get())
                                done, pending = await asyncio.wait(
                                    [event_task, sender, receiver],
                                    return_when=asyncio.FIRST_COMPLETED,
                                )
                                for task in pending:
                                    if task is event_task:
                                        task.cancel()
                                if event_task in done:
                                    event = event_task.result()
                                    if event is None:
                                        break
                                    yield event
                                    continue
                                for task in done:
                                    exc = task.exception()
                                    if exc:
                                        raise exc
                                break
                        finally:
                            sender.cancel()
                            receiver.cancel()
                            await _cancel_tasks(sender, receiver)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    if (
                        self.auto_server
                        and not attempted_auto_start
                        and is_local_ws_url(self.ws_url)
                    ):
                        attempted_auto_start = True
                        started_at = time.monotonic()
                        self.server_process = self.start_server()
                        logging.info(
                            "Waiting for moshi-server readiness for %.1fs",
                            self.ready_timeout,
                        )
                        if await self.wait_for_server(started_at):
                            continue
                    logging.error("Kyutai streaming error: %s", exc)
                    await asyncio.sleep(backoff)
                    backoff = min(backoff * 2, 10.0)
        finally:
            if producer is not None:
                producer.stop()
            with contextlib.suppress(asyncio.QueueFull):
                audio_queue.put_nowait(None)
            if (
                self.server_process is not None
                and self.auto_server_stop
                and self.server_process.poll() is None
            ):
                self.server_process.terminate()

    def _connect(self, headers: dict[str, str]):
        params = inspect.signature(websockets.connect).parameters
        if "additional_headers" in params:
            return websockets.connect(self.ws_url, additional_headers=headers)
        if "extra_headers" in params:
            return websockets.connect(self.ws_url, extra_headers=headers)
        if headers:
            logging.warning("Installed websockets package does not support headers.")
        return websockets.connect(self.ws_url)

    async def _send_audio(self, websocket, queue: asyncio.Queue[np.ndarray | None]) -> None:
        while True:
            frame = await queue.get()
            if frame is None:
                return
            payload = pack_audio_frame(frame)
            await websocket.send(payload)

    async def _receive_events(self, websocket, queue: asyncio.Queue[AsrEvent | None]) -> None:
        pause_steps = 0
        pause_emitted = False
        required_pause_steps = max(
            math.ceil(self.assistant_silence_sec * 1000 / FRAME_MS),
            1,
        )
        try:
            async for message in websocket:
                event = parse_kyutai_message(
                    message,
                    vad_head=self.vad_head,
                    vad_threshold=self.vad_threshold,
                )
                if event is not None and event.metadata.get("semantic_pause"):
                    pause_steps += 1
                    if pause_emitted or pause_steps < required_pause_steps:
                        continue
                    pause_emitted = True
                elif event is not None:
                    pause_steps = 0
                    pause_emitted = False
                elif event is None:
                    data = msgpack.unpackb(message, raw=False)
                    if data.get("type") == "Step":
                        pause_steps = 0
                        pause_emitted = False
                if event is not None:
                    await queue.put(event)
        finally:
            await queue.put(None)

    def start_server(self) -> subprocess.Popen:
        config_path = self.resolve_config_path()
        tune_script = Path(__file__).resolve().parents[2] / "scripts" / "tune_kyutai_batch.py"
        if tune_script.exists():
            subprocess.run(
                ["python3", str(tune_script), "--config", str(config_path)],
                check=True,
            )
        config_path = expand_config_log_dir(config_path)
        cmd = self.build_server_command(config_path)
        logging.info("Auto-starting moshi-server: %s", " ".join(cmd))
        return subprocess.Popen(cmd)

    async def wait_for_server(self, started_at: float | None = None) -> bool:
        addr, port = parse_moshi_server_target(self.ws_url)
        if not addr or not port:
            return False
        deadline = time.monotonic() + self.ready_timeout
        while time.monotonic() < deadline:
            if self.server_process and self.server_process.poll() is not None:
                logging.error(
                    "Auto-started moshi-server exited with code %s",
                    self.server_process.returncode,
                )
                return False
            try:
                reader, writer = await asyncio.open_connection(addr, port)
                writer.close()
                if hasattr(writer, "wait_closed"):
                    await writer.wait_closed()
                elapsed = ""
                if started_at is not None:
                    elapsed = f" after {time.monotonic() - started_at:.1f}s"
                logging.info("moshi-server is listening on %s:%s%s", addr, port, elapsed)
                return True
            except OSError:
                await asyncio.sleep(self.ready_interval)
        return False

    def resolve_config_path(self) -> Path:
        if self.config_path is not None:
            return self.config_path
        if os.getenv("BROVIS_KYUTAI_AUTO_CONFIG", os.getenv("FROSHINE_KYUTAI_AUTO_CONFIG", "1")).lower() not in (
            "1",
            "true",
            "yes",
        ):
            return DEFAULT_EN_CONFIG
        free_vram_mb = detect_free_vram_mb()
        threshold = int(
            os.getenv(
                "BROVIS_MIN_FREE_VRAM_EN_MB",
                os.getenv("FROSHINE_MIN_FREE_VRAM_EN_MB", str(DEFAULT_MIN_FREE_VRAM_EN_MB)),
            )
        )
        if free_vram_mb is None or free_vram_mb < threshold:
            return DEFAULT_EN_FR_CONFIG
        return DEFAULT_EN_CONFIG

    def build_server_command(self, config_path: Path) -> list[str]:
        extra_args = shlex.split(self.moshi_server_args)
        addr, port = parse_moshi_server_target(self.ws_url)
        cmd = ["moshi-server", "worker", "--config", str(config_path)]
        if addr and not has_arg(extra_args, {"--addr", "-a"}):
            cmd.extend(["--addr", addr])
        if port and not has_arg(extra_args, {"--port", "-p"}):
            cmd.extend(["--port", str(port)])
        if self.moshi_log_level and not has_arg(extra_args, {"--log", "-l"}):
            cmd.extend(["--log", self.moshi_log_level])
        cmd.extend(extra_args)
        return cmd


async def _cancel_tasks(*tasks: asyncio.Task) -> None:
    for task in tasks:
        if not task.done():
            task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


class _AudioFrameProducer:
    def __init__(
        self,
        loop: asyncio.AbstractEventLoop,
        queue: asyncio.Queue[np.ndarray | None],
        preferred_device: str | None,
    ):
        self.loop = loop
        self.queue = queue
        self.preferred_device = preferred_device
        self.running = threading.Event()
        self.thread: threading.Thread | None = None
        self.audio = None
        self.stream = None
        self.device_name = "default"

    def start(self) -> None:
        pyaudio = require_pyaudio()
        device_info = get_input_device_info(self.preferred_device)
        if not device_info:
            raise RuntimeError("No usable audio input device found.")
        self.device_name = str(device_info["name"])
        frame_size = int(SAMPLE_RATE * FRAME_MS / 1000)
        with suppress_stderr():
            self.audio = pyaudio.PyAudio()
            self.stream = self.audio.open(
                format=pyaudio.paFloat32,
                channels=CHANNELS,
                rate=SAMPLE_RATE,
                input=True,
                input_device_index=int(device_info["index"]),
                frames_per_buffer=frame_size,
            )
        self.running.set()
        self.thread = threading.Thread(target=self._run, args=(frame_size,), daemon=True)
        self.thread.start()

    def _run(self, frame_size: int) -> None:
        while self.running.is_set():
            try:
                data = self.stream.read(frame_size, exception_on_overflow=False)
            except Exception as exc:
                logging.warning("Kyutai audio capture failed: %s", exc)
                break
            frame = np.frombuffer(data, dtype=np.float32).copy()
            self.loop.call_soon_threadsafe(self._enqueue, frame)

    def _enqueue(self, frame: np.ndarray) -> None:
        try:
            self.queue.put_nowait(frame)
        except asyncio.QueueFull:
            logging.warning("Kyutai audio queue full; dropping frame")

    def stop(self) -> None:
        self.running.clear()
        if self.thread:
            self.thread.join(timeout=1.0)
        if self.stream is not None:
            self.stream.stop_stream()
            self.stream.close()
        if self.audio is not None:
            self.audio.terminate()


def detect_free_vram_mb() -> int | None:
    readings = detect_vram_mb()
    if not readings:
        return None
    return max(reading["free_mb"] for reading in readings)


def pack_audio_frame(frame: np.ndarray) -> bytes:
    chunk = {"type": "Audio", "pcm": frame.astype(np.float32, copy=False).tolist()}
    return msgpack.packb(chunk, use_bin_type=True, use_single_float=True)


def parse_kyutai_message(
    message: bytes,
    *,
    vad_head: int = 2,
    vad_threshold: float = 0.5,
) -> AsrEvent | None:
    data = msgpack.unpackb(message, raw=False)
    msg_type = data.get("type")
    if msg_type == "Word":
        text = str(data.get("text", "")).strip()
        if not text:
            return None
        return AsrEvent(text=text, is_final=True, confidence=1.0, metadata={"raw": data})
    if msg_type == "Step":
        probabilities = data.get("prs", [])
        if vad_head < len(probabilities) and probabilities[vad_head] > vad_threshold:
            return AsrEvent(
                text="",
                is_final=True,
                confidence=float(probabilities[vad_head]),
                metadata={"raw": data, "semantic_pause": True},
            )
        return None
    return None


def is_local_ws_url(ws_url: str) -> bool:
    parsed = urlparse(ws_url)
    return (parsed.hostname or "") in LOCAL_HOSTS


def parse_moshi_server_target(ws_url: str) -> tuple[str | None, int | None]:
    parsed = urlparse(ws_url)
    host = parsed.hostname
    if not host or host not in LOCAL_HOSTS:
        return None, None
    return host, parsed.port


def has_arg(arg_list: list[str], names: set[str]) -> bool:
    for index, arg in enumerate(arg_list):
        if arg in names:
            return True
        for name in names:
            if arg.startswith(f"{name}="):
                return True
        if index > 0 and arg_list[index - 1] in names:
            return True
    return False


def expand_config_log_dir(config_path: Path) -> Path:
    text = config_path.read_text()
    match = re.search(r'^(log_dir\s*=\s*")([^"]*)(")', text, flags=re.MULTILINE)
    if not match:
        return config_path
    original = match.group(2)
    expanded = os.path.expandvars(os.path.expanduser(original))
    if expanded == original:
        return config_path
    updated = text[: match.start(2)] + expanded + text[match.end(2) :]
    expanded_path = config_path.with_name(f"{config_path.stem}.expanded{config_path.suffix}")
    expanded_path.write_text(updated)
    return expanded_path
