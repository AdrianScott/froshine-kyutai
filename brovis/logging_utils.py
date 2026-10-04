from __future__ import annotations

import contextlib
import os
import sys
from collections.abc import Iterator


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
