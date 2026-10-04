import unittest
from unittest import mock

from brovis.audio import MissingAudioDependency, frames_to_float32, require_pyaudio


class AudioTests(unittest.TestCase):
    def test_frames_to_float32_converts_int16_pcm(self):
        samples = frames_to_float32([b"\x00\x00\xff\x7f\x00\x80"])
        self.assertEqual(samples.dtype.name, "float32")
        self.assertEqual(len(samples), 3)
        self.assertAlmostEqual(float(samples[0]), 0.0)
        self.assertAlmostEqual(float(samples[1]), 32767 / 32768)
        self.assertAlmostEqual(float(samples[2]), -1.0)

    def test_missing_pyaudio_has_actionable_error(self):
        with mock.patch(
            "brovis.audio.importlib.import_module",
            side_effect=ModuleNotFoundError("pyaudio"),
        ):
            with self.assertRaises(MissingAudioDependency) as context:
                require_pyaudio()
        self.assertIn("pip install pyaudio", str(context.exception))


if __name__ == "__main__":
    unittest.main()
