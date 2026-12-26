"""A feed read in a process of its own: the same answer, and no read without an end."""

import asyncio
import json
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from backend.blocks.test.rss_feeds import NEW, OLD, item, rss_feed
from backend.util.feed import process
from backend.util.feed.process import FeedTooSlowError, read_feed_in_process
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
    """And nothing else here waits for it."""
    monkeypatch.setattr(process, "READ_SECONDS", 1)
    monkeypatch.setattr(process, "_program", lambda: "while True: pass")
    ticks = 0

    async def tick() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    ticking = asyncio.create_task(tick())
    try:
        with pytest.raises(FeedTooSlowError, match="longer than 1 seconds to read"):
            await read_feed_in_process(b"")
    finally:
        ticking.cancel()
        await asyncio.gather(ticking, return_exceptions=True)

    assert ticks >= 5


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no alarm")
def test_a_reader_that_is_left_alone_ends_by_itself(monkeypatch) -> None:
    """What started it can be killed, and then nothing holds it to its limit."""
    monkeypatch.setattr(process, "_LEFT_ALONE_SECONDS", 0)
    command = process._command(None, seconds=1)

    with subprocess.Popen(command, stdin=subprocess.PIPE) as reader:
        # It waits for a feed that never comes
        assert reader.wait(timeout=30) == -signal.SIGALRM


@pytest.mark.parametrize(("size", "seconds"), [(0, 10), (MB // 2, 10.5), (50 * MB, 60)])
async def test_a_larger_feed_gets_more_time(monkeypatch, size, seconds) -> None:
    run = Mock(return_value=subprocess.CompletedProcess([], 0, b"{}", b""))
    monkeypatch.setattr(process.subprocess, "run", run)

    await read_feed_in_process(bytes(size))

    assert run.call_args.kwargs["timeout"] == pytest.approx(seconds)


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
        RuntimeError, match="(?s)exited with 1: .*MemoryError: no room$"
    ):
        await read_feed_in_process(FEED)


async def test_the_process_is_given_none_of_our_keys(monkeypatch) -> None:
    monkeypatch.setenv("SOME_API_KEY", "secret")
    says_what_it_has = "import json, os; print(json.dumps(sorted(os.environ)))"
    monkeypatch.setattr(process, "_program", lambda: says_what_it_has)

    names = await read_feed_in_process(FEED)

    assert "SOME_API_KEY" not in names


async def test_only_so_many_are_read_at_once(monkeypatch) -> None:
    lock, reading, most = threading.Lock(), 0, 0

    def run(*_, **__) -> subprocess.CompletedProcess[bytes]:
        nonlocal reading, most
        with lock:
            reading += 1
            most = max(most, reading)
        time.sleep(0.1)
        with lock:
            reading -= 1
        return subprocess.CompletedProcess([], 0, b"{}", b"")

    monkeypatch.setattr(process.subprocess, "run", run)

    await asyncio.gather(*(read_feed_in_process(b"") for _ in range(12)))

    assert most <= process.MAX_READERS
