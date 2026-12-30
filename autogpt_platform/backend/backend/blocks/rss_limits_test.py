"""What reading a feed may cost, however large or strange it is."""

import threading
import time
from datetime import datetime
from unittest.mock import Mock

import pytest

from backend.blocks import rss
from backend.blocks.test.rss_feeds import (
    DAY,
    NEW,
    OLD,
    item,
    read_with_the_block,
    rss_feed,
)
from backend.util.exceptions import BlockExecutionError
from backend.util.feed import reader


async def test_a_large_feed_is_read_quickly(monkeypatch):
    """A 20 MB feed cost feedparser 6 seconds of CPU and costs the block about 0.1.
    The bound is far from both, for a slow machine."""
    notes = (
        f"<description>{'&lt;p&gt;Some &lt;b&gt;notes&lt;/b&gt;' * 185}</description>"
    )
    old = [item(f"old{n}", OLD, notes) for n in range(3000)]
    feed = rss_feed(item("a", NEW, notes), *old).encode()
    assert len(feed) > 20 * 1024 * 1024

    started = time.process_time()
    outputs = await read_with_the_block(monkeypatch, feed, DAY)

    assert [entry.title for entry in outputs["entries"]] == ["a"]
    assert time.process_time() - started < 5


async def test_a_feed_is_read_outside_the_event_loop(monkeypatch):
    threads = []

    def read_feed(content: bytes, since: datetime | None):
        threads.append(threading.get_ident())
        return reader.read_feed(content, since)

    monkeypatch.setattr(rss, "read_feed", read_feed)

    await read_with_the_block(monkeypatch, rss_feed(item("a", NEW)).encode(), DAY)

    assert threads and threading.get_ident() not in threads


UNUSUAL = rss_feed(item("a", OLD)).removesuffix("</channel></rss>")


@pytest.mark.parametrize(
    "body",
    [
        UNUSUAL + "<item>" * 20_000,
        UNUSUAL
        + "<item>"
        + "<a>" * 20_000
        + "</a>" * 20_000
        + "</item></channel></rss>",
        rss_feed(item("a", OLD, f"<description>{'x &lt;' * 500_000}</description>")),
        rss_feed("<item/>" * 100_000),
        rss_feed(*[item("a", OLD) + "x"] * 20_000),
        rss_feed(*[f"<item><n{n}/></item>" for n in range(20_000)]),
        rss_feed(*[f'<item><a xmlns:n{n}="u{n}"/></item>' for n in range(20_000)]),
        rss_feed(item("a", "1 Jan 2024 " * 200_000)),
        rss_feed(item("a", OLD, "<pubDate>1 Jan 2024</pubDate>" * 50_000)),
        rss_feed(item("a", OLD), " " * 3_000_000, item("b", OLD)),
        rss_feed(f"<!--{'<item>' * 500_000}-->", item("a", OLD)),
        '<?xml version="1.0"?>'
        + rss_feed(item("a", OLD, "<author>encoding='utf-8'?></author>") * 10_000),
        rss_feed(item("a", OLD) * 50_000, "<item><title>Été</title></item>"),
    ],
    ids=[
        "unclosed entries",
        "deep nesting",
        "one giant entry",
        "tiny entries",
        "text after each entry",
        "many names",
        "many namespaces",
        "a giant date",
        "many dates",
        "a giant gap",
        "a giant comment",
        "one line that names encodings",
        "not in the declared encoding",
    ],
)
async def test_the_time_stays_linear(monkeypatch, body):
    """Each takes a second or two at most, and minutes if a step goes over the feed
    again for every entry."""
    started = time.process_time()
    outputs = await read_with_the_block(monkeypatch, body.encode("latin-1"), DAY)

    assert outputs["entries"] == []
    assert time.process_time() - started < 15


@pytest.mark.parametrize("text", ["x" * 3000, "あ" * 1000], ids=["ascii", "kana"])
async def test_the_text_a_feed_declares_counts_in_full(monkeypatch, text):
    feed = rss_feed(
        item("a", NEW, f"<description>{'&long;' * 4000}</description>"),
        declaration=f'<!DOCTYPE rss [\n<!ENTITY long "{text}">\n]>\n',
    )

    with pytest.raises(BlockExecutionError, match="it is larger than 10 MB"):
        await read_with_the_block(monkeypatch, feed.encode(), DAY)


async def test_a_large_feed_that_has_to_be_read_whole_is_refused(monkeypatch):
    """feedparser can take ten times the memory of the feed it is given. The size
    alone says so, before anything goes over the feed to count what it declares."""
    monkeypatch.setattr(reader, "MAX_PARSED_BYTES", 1024 * 1024)
    count = Mock(side_effect=AssertionError("counted what the feed declares"))
    monkeypatch.setattr(reader, "_declared_text", count)
    feed = rss_feed(item("a", NEW), item("b", OLD, f"<x>{'& ' * 600_000}</x>"))

    with pytest.raises(BlockExecutionError) as failure:
        await read_with_the_block(monkeypatch, feed.encode(), DAY)

    assert str(failure.value) == (
        "Could not read the feed: it is larger than 1 MB and has errors or unusual"
        " markup"
    )
