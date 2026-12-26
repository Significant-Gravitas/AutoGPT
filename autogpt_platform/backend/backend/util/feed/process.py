"""Reads a feed in a process of its own, which is stopped if it takes too long.

feedparser is Python and C code that holds the interpreter while it works. In a
thread of the calling process it slows everything else there, and nothing can stop
it. A process keeps the work apart, starts in well under a tenth of a second and
can be killed.
"""

import asyncio
import json
import math
import os
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any

from backend.util.feed.reader import FeedTooLargeError, read_feed

# What a read may take. Starting takes under 0.1 seconds, and reading about as long
# for each megabyte when every entry is wanted, so a slow machine has ten times that.
READ_SECONDS = 10
READ_SECONDS_PER_MB = 1
MAX_READERS = 4  # Reads at once, each with a process of its own; the others wait
# The kernel ends a read this long after its limit, if whoever should have is gone
_LEFT_ALONE_SECONDS = 5

_EXIT_TOO_LARGE = 3
_EXIT_NOT_A_FEED = 4
_MAX_REASON_BYTES = 500

# Threads of their own, so that slow feeds don't use up those of the event loop
_reader_threads = ThreadPoolExecutor(MAX_READERS, thread_name_prefix="feed-reader")


class FeedTooSlowError(ValueError):
    """The feed took too long to read, so its read was stopped."""

    def __init__(self, seconds: float):
        super().__init__(f"it took longer than {int(seconds)} seconds to read")


class FeedReaderStoppedError(RuntimeError):
    """The process ended without an answer, killed or broken."""


async def read_feed_in_process(
    content: bytes, since: datetime | None = None
) -> dict[str, Any]:
    """What ``read_feed`` returns, with the dates of entries as lists.

    Raises what ``read_feed`` does, a ``FeedTooSlowError`` when the time is up, and a
    ``FeedReaderStoppedError``. A process that can't be started is an ``OSError``."""
    reader = _Reader(content, since)
    try:
        return await asyncio.get_running_loop().run_in_executor(
            _reader_threads, reader.read
        )
    finally:
        reader.stop()


class _Reader:
    """One read: its process, and a way to end it when nobody waits for it any more."""

    def __init__(self, content: bytes, since: datetime | None):
        self._content = content
        self._since = since
        self._starting = threading.Lock()
        self._stopped = False
        self._process: subprocess.Popen[bytes] | None = None

    def read(self) -> dict[str, Any]:
        seconds = READ_SECONDS + READ_SECONDS_PER_MB * len(self._content) / 1024**2
        with self._starting:
            if self._stopped:
                raise FeedReaderStoppedError("Nobody waits for it any more")
            self._process = subprocess.Popen(
                _command(self._since, seconds),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                # None of our keys. Windows can't start Python without this one
                env={k: v for k, v in os.environ.items() if k.upper() == "SYSTEMROOT"},
            )
        with self._process as process:
            try:
                answer, error = process.communicate(self._content, timeout=seconds)
            except subprocess.TimeoutExpired as e:
                process.kill()
                raise FeedTooSlowError(seconds) from e
        return _answer(process.returncode, answer, error)

    def stop(self) -> None:
        with self._starting:
            self._stopped = True
            if self._process is not None:
                self._process.kill()  # Does nothing to one that has ended


def _answer(exit_code: int, answer: bytes, error: bytes) -> dict[str, Any]:
    if exit_code == 0:
        return json.loads(answer)
    if exit_code == _EXIT_TOO_LARGE:
        raise FeedTooLargeError
    reason = error[-_MAX_REASON_BYTES:].decode("utf-8", "replace").strip()
    if exit_code == _EXIT_NOT_A_FEED:
        raise ValueError(reason)
    raise FeedReaderStoppedError(f"Exit code {exit_code}: {reason}")


def _command(since: datetime | None, seconds: float) -> list[str]:
    ends_by_itself = str(math.ceil(seconds) + _LEFT_ALONE_SECONDS)
    given = [since.isoformat() if since else "", ends_by_itself]
    return [sys.executable, "-I", "-c", _program(), *given]


def _program() -> str:
    """Runs this file as the process, wherever it's importable from here."""
    return (
        f"import runpy, sys; sys.path[:0] = {sys.path!r}; "
        f"runpy.run_module({__name__!r}, run_name='__main__')"
    )


def _main() -> int:
    """The process: a feed on stdin, the entries as JSON on stdout."""
    since, seconds = sys.argv[1:]
    if sys.platform != "win32":
        signal.alarm(int(seconds))
    try:
        feed = read_feed(
            sys.stdin.buffer.read(), datetime.fromisoformat(since) if since else None
        )
    except FeedTooLargeError:
        return _EXIT_TOO_LARGE
    except ValueError as e:
        print(e, file=sys.stderr)
        return _EXIT_NOT_A_FEED
    print(json.dumps(feed))
    return 0


if __name__ == "__main__":
    sys.exit(_main())
