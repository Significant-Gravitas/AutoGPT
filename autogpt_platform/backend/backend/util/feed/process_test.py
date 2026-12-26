"""A feed read in a process of its own: the same answer, and no read without an end."""

import asyncio
import json
import math
import signal
import subprocess
import sys
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from backend.blocks.test.rss_feeds import NEW, OLD, item, rss_feed
from backend.util.feed import process
from backend.util.feed.process import (
    FeedReaderStoppedError,
    FeedTooSlowError,
    read_feed_in_process,
)
from backend.util.feed.reader import FeedTooLargeError, read_feed

TAGS = "<category>News</category><category>日本語</category>"
FEED = rss_feed(item("a", NEW, TAGS), item("b", OLD), item("undated")).encode()
MB = 1024 * 1024


@pytest.mark.parametrize("since", [None, datetime(2025, 1, 1, tzinfo=timezone.utc)])
async def test_it_answers_what_the_reader_does(since: datetime | None) -> None:
    feed = await read_feed_in_process(FEED, since)

    assert feed == json.loads(json.dumps(read_feed(FEED, since)))
    assert [entry["title"] for entry in feed["entries"]][0] == "a"
    assert len(feed["entries"]) == (3 if since is None else 1)


async def test_a_read_that_does_not_end_is_stopped(monkeypatch) -> None:
    monkeypatch.setattr(process, "READ_SECONDS", 1)
    monkeypatch.setattr(process, "_program", lambda: "while True: pass")

    with pytest.raises(FeedTooSlowError, match="longer than 1 seconds to read"):
        await read_feed_in_process(b"")


async def test_other_work_goes_on_while_a_feed_is_read(monkeypatch, tmp_path) -> None:
    """This reader ends only after the event loop has done something else."""
    done = tmp_path / "done"
    waits = (
        f"import os, time\nwhile not os.path.exists({str(done)!r}): time.sleep(0.01)"
    )
    monkeypatch.setattr(process, "_program", lambda: f"{waits}\nprint('{{}}')")

    reading = asyncio.create_task(read_feed_in_process(b""))
    await asyncio.sleep(0)
    done.touch()

    assert await reading == {}


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no alarm")
def test_a_reader_that_is_left_alone_ends_by_itself(monkeypatch) -> None:
    """What started it can be killed, and then nothing holds it to its limit."""
    monkeypatch.setattr(process, "_LEFT_ALONE_SECONDS", 0)
    command = process._command(None, seconds=1)

    with subprocess.Popen(command, stdin=subprocess.PIPE) as reader:
        # It waits for a feed that never comes
        assert reader.wait(timeout=30) == -signal.SIGALRM


async def test_a_read_nobody_waits_for_any_more_is_ended(monkeypatch) -> None:
    started: list[subprocess.Popen[bytes]] = []

    class Noted(subprocess.Popen):
        def __init__(self, *given, **more):
            super().__init__(*given, **more)
            started.append(self)

    monkeypatch.setattr(process.subprocess, "Popen", Noted)
    monkeypatch.setattr(process, "READ_SECONDS", 600)
    monkeypatch.setattr(process, "_program", lambda: "while True: pass")

    reading = asyncio.create_task(read_feed_in_process(b""))
    try:
        async with asyncio.timeout(30):
            while not started:
                await asyncio.sleep(0.01)
    finally:
        reading.cancel()
        await asyncio.gather(reading, return_exceptions=True)

    assert reading.cancelled()
    [reader] = started
    try:
        assert await asyncio.to_thread(reader.wait, 60) != 0
    finally:
        reader.kill()


def test_a_read_cancelled_before_it_starts_never_does(monkeypatch) -> None:
    start = Mock()
    monkeypatch.setattr(process.subprocess, "Popen", start)
    reader = process._Reader(FEED, None)

    reader.stop()

    with pytest.raises(FeedReaderStoppedError):
        reader.read()
    start.assert_not_called()


@pytest.mark.parametrize(("size", "seconds"), [(0, 10), (MB // 2, 10.5), (50 * MB, 60)])
async def test_a_larger_feed_gets_more_time(monkeypatch, size, seconds) -> None:
    """The process is told when to end by itself, a little after its limit."""
    says_when = "import json, sys; print(json.dumps({'ends': int(sys.argv[2])}))"
    monkeypatch.setattr(process, "_program", lambda: says_when)

    answer = await read_feed_in_process(bytes(size))

    assert answer["ends"] == math.ceil(seconds) + process._LEFT_ALONE_SECONDS


async def test_what_the_reader_refuses_is_refused_the_same() -> None:
    entities = f"<description>{'&long;' * 4000}</description>"
    declares = f'<!DOCTYPE rss [\n<!ENTITY long "{"x" * 3000}">\n]>\n'
    too_large = rss_feed(item("a", NEW, entities), declaration=declares)

    with pytest.raises(FeedTooLargeError, match="it is larger than 10 MB"):
        await read_feed_in_process(too_large.encode())
    with pytest.raises(ValueError, match="^Not a feed of a known version$"):
        await read_feed_in_process(b"<html></html>")


async def test_a_reader_that_breaks_says_how(monkeypatch) -> None:
    monkeypatch.setattr(process, "_program", lambda: "raise MemoryError('no room')")

    with pytest.raises(
        FeedReaderStoppedError, match="(?s)^Exit code 1: .*MemoryError: no room$"
    ):
        await read_feed_in_process(FEED)


async def test_the_process_is_given_none_of_our_keys(monkeypatch) -> None:
    monkeypatch.setenv("SOME_API_KEY", "secret")
    says_what_it_has = "import json, os; print(json.dumps(sorted(os.environ)))"
    monkeypatch.setattr(process, "_program", lambda: says_what_it_has)

    names = await read_feed_in_process(FEED)

    assert "SOME_API_KEY" not in names


async def test_only_so_many_are_read_at_once(monkeypatch, tmp_path) -> None:
    """Each of these readers says how many there are while it runs."""
    counts = f"""
import json, os, time
mine = os.path.join({str(tmp_path)!r}, str(os.getpid()))
open(mine, "w").close()
time.sleep(0.2)
print(json.dumps({{"reading": len(os.listdir({str(tmp_path)!r}))}}))
os.remove(mine)
"""
    monkeypatch.setattr(process, "_program", lambda: counts)

    feeds = await asyncio.gather(*(read_feed_in_process(b"") for _ in range(12)))

    assert max(feed["reading"] for feed in feeds) <= process.MAX_READERS
