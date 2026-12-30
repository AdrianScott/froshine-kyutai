import contextlib
import io
import logging
import unittest
from unittest import mock

from brovis.note_feedback import RecordingDisplay, file_only_logging, play_cue, status


class FeedbackTests(unittest.TestCase):
    def test_status_separates_controls_from_previous_output(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            status("PAUSED — MICROPHONE OFF", "SPACE  Resume recording")
        self.assertTrue(output.getvalue().startswith("\n\n"))
        self.assertIn("PAUSED — MICROPHONE OFF\n\n", output.getvalue())
        self.assertIn("SPACE  Resume recording", output.getvalue())

    def test_live_display_updates_in_place_with_duration_and_level(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), mock.patch.dict("os.environ", {"TERM": "xterm"}):
            output.isatty = lambda: True
            display = RecordingDisplay("USB mic")
            display.update(16000 * 65, 16000, 16000)
            display.update(16000 * 66, 16000, 0)
        text = output.getvalue()
        self.assertIn("RECORDING — MICROPHONE ON", text)
        self.assertIn("01:05", text)
        self.assertIn("01:06", text)
        self.assertIn("No signal", text)
        self.assertIn("\033[8A", text)

    def test_redirected_output_has_one_snapshot_without_ansi(self):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            display = RecordingDisplay("mic")
            display.update(0, 16000, 0)
            display.update(16000, 16000, 2000)
        self.assertNotIn("\033", output.getvalue())
        self.assertEqual(output.getvalue().count("RECORDING"), 1)

    def test_console_filter_restored_even_on_failure(self):
        root = logging.getLogger()
        output = io.StringIO()
        handler = logging.StreamHandler(output)
        root.addHandler(handler)
        try:
            with self.assertRaises(RuntimeError):
                with file_only_logging():
                    root.warning("hidden")
                    raise RuntimeError("test")
            root.warning("visible")
            self.assertNotIn("hidden", output.getvalue())
            self.assertIn("visible", output.getvalue())
        finally:
            root.removeHandler(handler)

    def test_player_failure_does_not_prevent_recording(self):
        with mock.patch("brovis.note_feedback.shutil.which", return_value="/usr/bin/paplay"), \
                mock.patch("brovis.note_feedback.subprocess.run", side_effect=OSError("no speaker")):
            play_cue("start")
