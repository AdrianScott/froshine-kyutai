import os
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
import pyaudio

import voice_monitor_command_word as legacy


class LegacyAudioPersistenceTests(unittest.TestCase):
    def test_file_logging_and_transcript_are_independent(self):
        cases = [
            ([], True, False),
            (["--no-file-logging", "--save-transcript"], False, True),
            (["--file-logging", "--no-save-transcript"], True, False),
        ]
        for flags, log_enabled, save_text in cases:
            with (
                self.subTest(flags=flags),
                mock.patch.dict(os.environ, {}, clear=True),
                mock.patch("sys.argv", ["legacy", *flags]),
                mock.patch.object(legacy, "SAVE_TRANSCRIPT_ENV", False),
                mock.patch.object(legacy, "PrivateFileHandler") as handler,
                mock.patch("logging.basicConfig"),
            ):
                args = legacy.parse_args()
                legacy.configure_logging(args.file_logging)
                self.assertEqual(handler.called, log_enabled)
                self.assertEqual(args.save_transcript, save_text)

    def test_paused_frames_are_not_written(self):
        frame_size = 1920
        frame = np.full(frame_size, 0.25, dtype=np.float32).tobytes()

        with tempfile.TemporaryDirectory() as temp_dir:
            manager = legacy.OutputManager(
                Path(temp_dir),
                save_audio=True,
                save_transcript=False,
                sample_rate=24000,
                channels=1,
                sample_width=2,
                capture_format=pyaudio.paFloat32,
                capture_sample_width=4,
                audio_rotate_hours=0,
                audio_format="wav",
                audio_bitrate_kbps=16,
            )
            manager.open()
            audio_path = manager.audio_path

            manager.write_audio(frame)
            manager.pause_audio()
            manager.write_audio(frame)
            manager.resume_audio()
            manager.write_audio(frame)
            manager.close()

            self.assertEqual(audio_path.stat().st_mode & 0o777, 0o600)
            with wave.open(str(audio_path), "rb") as wav_file:
                self.assertEqual(wav_file.getnframes(), frame_size * 2)

    def test_pause_commands_update_audio_persistence(self):
        manager = mock.Mock()
        previous_manager = legacy.output_manager
        previous_paused = legacy.is_paused
        legacy.output_manager = manager
        try:
            legacy.execute_command("pause")
            self.assertTrue(legacy.is_paused)
            manager.pause_audio.assert_called_once_with()

            legacy.execute_command("unpause")
            self.assertFalse(legacy.is_paused)
            manager.resume_audio.assert_called_once_with()
        finally:
            legacy.output_manager = previous_manager
            legacy.is_paused = previous_paused


if __name__ == "__main__":
    unittest.main()
