import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from brovis.private_files import PrivateFileHandler, display_path, private_directory, private_open


class PrivateFilesTests(unittest.TestCase):
    def test_creation_even_with_permissive_umask(self):
        with tempfile.TemporaryDirectory() as root:
            existing = Path(root)
            existing.chmod(0o750)
            output = existing / "notes" / "today"
            previous = os.umask(0)
            try:
                private_directory(output)
                with private_open(output / "note.txt", "x") as transcript:
                    transcript.write("test")
                PrivateFileHandler(output / "client.log").close()
            finally:
                os.umask(previous)
            self.assertEqual(existing.stat().st_mode & 0o777, 0o750)
            for directory in (output, output.parent):
                self.assertEqual(directory.stat().st_mode & 0o777, 0o700)
            for file in output.iterdir():
                self.assertEqual(file.stat().st_mode & 0o777, 0o600)

    def test_log_does_not_follow_symlink(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "client.log"
            path.symlink_to(Path(root) / "other")
            with self.assertRaises(OSError):
                PrivateFileHandler(path)
            self.assertFalse(path.exists())

    def test_display_paths(self):
        with mock.patch.object(Path, "cwd", return_value=Path("/work/project")), \
                mock.patch.object(Path, "home", return_value=Path("/home/example")):
            self.assertEqual(display_path("/work/project/outputs/a.wav"), "outputs/a.wav")
            self.assertEqual(display_path("/home/example/notes/a.wav"), "~/notes/a.wav")
            self.assertEqual(display_path("/mnt/private/a.wav"), "…/a.wav")
            self.assertEqual(display_path("hf://example/model"), "hf://example/model")
