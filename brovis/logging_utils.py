from __future__ import annotations

import argparse
import contextlib
import os
import sys
from collections.abc import Iterator


def add_file_logging_argument(parser: argparse.ArgumentParser) -> None:
    """Control the client log independently of recordings and transcripts."""
    parser.add_argument(
        "--file-logging",
        action=argparse.BooleanOptionalAction,
        default=os.getenv("BROVIS_FILE_LOGGING", "1").strip().lower() in {"1", "true", "yes", "on"},
        help="Write brovis_commands.log for legacy Kyutai and Whisper "
             "(default on, BROVIS_FILE_LOGGING). Does not affect saved transcripts or audio.",
    )


@contextlib.contextmanager
def suppress_stderr(enabled: bool = True) -> Iterator[None]:
    if not enabled:
        yield
        return

    stderr_fd = sys.stderr.fileno()
    saved_fd = os.dup(stderr_fd)
    devnull_fd = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull_fd, stderr_fd)
        yield
    finally:
        os.dup2(saved_fd, stderr_fd)
        os.close(saved_fd)
        os.close(devnull_fd)


@contextlib.contextmanager
def quiet_nemo(enabled: bool = True) -> Iterator[None]:
    if not enabled:
        yield
        return
    try:
        from nemo.utils import logging as nemo_logging
    except Exception:
        yield
        return

    previous = nemo_logging.get_verbosity()
    try:
        nemo_logging.set_verbosity(nemo_logging.ERROR)
        yield
    finally:
        nemo_logging.set_verbosity(previous)
