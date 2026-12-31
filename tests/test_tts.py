import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from brovis.tts.kokoro import KokoroTts, KokoroUnavailableError, SAMPLE_RATE


class FakePipeline:
    calls = []

    def __init__(self, **kwargs):
        type(self).calls.append(("init", kwargs))

    def __call__(self, text, *, voice, speed):
        type(self).calls.append(("call", text, voice, speed))
        yield ("text", "phonemes", np.array([0.1, 0.2], dtype=np.float32))
        yield ("text", "phonemes", np.array([0.3], dtype=np.float32))


class CudaFailingPipeline(FakePipeline):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        if kwargs.get("device") == "cuda":
            raise RuntimeError("CUDA out of memory")


class KokoroTtsTests(unittest.TestCase):
    def setUp(self):
        FakePipeline.calls = []
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.temp_dir.cleanup()

    def make_tts(self, output="file", device="cpu", min_free_vram_mb=512):
        return KokoroTts(
            model="test-model",
            voice="test-voice",
            lang="a",
            device=device,
            speed=1.1,
            output=output,
            output_dir=self.temp_dir.name,
            min_free_vram_mb=min_free_vram_mb,
        )

    def test_pipeline_is_lazy_and_audio_chunks_are_concatenated(self):
        tts = self.make_tts()
        fake_kokoro = types.SimpleNamespace(KPipeline=FakePipeline)
        with mock.patch.dict(sys.modules, {"kokoro": fake_kokoro}):
            audio = tts.synthesize("hello")

        np.testing.assert_allclose(audio, [0.1, 0.2, 0.3])
        self.assertEqual(
            FakePipeline.calls[0],
            (
                "init",
                {"lang_code": "a", "repo_id": "test-model", "device": "cpu"},
            ),
        )
        self.assertEqual(FakePipeline.calls[1], ("call", "hello", "test-voice", 1.1))

    def test_file_output_uses_24khz_soundfile(self):
        tts = self.make_tts()
        writes = []
        fake_kokoro = types.SimpleNamespace(KPipeline=FakePipeline)
        fake_soundfile = types.SimpleNamespace(
            write=lambda output, audio, rate, format: writes.append((format, audio.copy(), rate))
        )
        with mock.patch.dict(
            sys.modules,
            {"kokoro": fake_kokoro, "soundfile": fake_soundfile},
        ):
            path = tts.speak("hello")

        self.assertIsInstance(path, Path)
        self.assertEqual(path.parent, Path(self.temp_dir.name))
        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        self.assertEqual(writes[0][0], "WAV")
        self.assertEqual(writes[0][2], SAMPLE_RATE)
        np.testing.assert_allclose(writes[0][1], [0.1, 0.2, 0.3])

    def test_missing_kokoro_has_install_hint(self):
        tts = self.make_tts()
        real_import = __import__("importlib").import_module

        def import_module(name):
            if name == "kokoro":
                raise ModuleNotFoundError(name)
            return real_import(name)

        with mock.patch("brovis.tts.kokoro.importlib.import_module", import_module):
            with self.assertRaisesRegex(KokoroUnavailableError, "pip install kokoro"):
                tts.load()

    def test_cuda_load_failure_retries_on_cpu(self):
        tts = self.make_tts(device="cuda", min_free_vram_mb=0)
        fake_kokoro = types.SimpleNamespace(KPipeline=CudaFailingPipeline)
        fake_torch = types.SimpleNamespace(
            cuda=types.SimpleNamespace(
                is_available=lambda: True,
                empty_cache=mock.Mock(),
            )
        )

        with mock.patch.dict(
            sys.modules,
            {"kokoro": fake_kokoro, "torch": fake_torch},
        ):
            audio = tts.synthesize("hello")

        self.assertEqual(tts.device, "cpu")
        self.assertEqual(FakePipeline.calls[0][1]["device"], "cuda")
        self.assertEqual(FakePipeline.calls[1][1]["device"], "cpu")
        fake_torch.cuda.empty_cache.assert_called_once()
        np.testing.assert_allclose(audio, [0.1, 0.2, 0.3])

    def test_low_vram_preflight_uses_cpu_without_cuda_attempt(self):
        tts = self.make_tts(device="cuda", min_free_vram_mb=512)
        fake_kokoro = types.SimpleNamespace(KPipeline=FakePipeline)

        with (
            mock.patch.dict(sys.modules, {"kokoro": fake_kokoro}),
            mock.patch(
                "brovis.tts.kokoro.detect_vram_mb",
                return_value=[{"total_mb": 12288, "free_mb": 400}],
            ),
        ):
            tts.load()

        self.assertEqual(tts.device, "cpu")
        self.assertEqual(FakePipeline.calls[0][1]["device"], "cpu")


if __name__ == "__main__":
    unittest.main()
