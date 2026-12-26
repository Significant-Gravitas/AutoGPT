"""The block gives feedparser only the entries it needs. Whatever the feed looks
like, that has to say the same as feedparser reading all of it."""

import io
import logging
from datetime import datetime

import feedparser
import pytest

from backend.blocks import rss
from backend.blocks.test.rss_feeds import (
    BOTH_TEXTS,
    DAY,
    ENCODED,
    EVERYTHING,
    NEW,
    OLD,
    READ_IN_PARTS,
    READ_WHOLE,
    item,
    read_with_the_block,
    rss_feed,
)
from backend.util.feed import reader


@pytest.fixture(params=[reader.PART_BYTES, 1], ids=["one part", "many parts"])
def part_bytes(request, monkeypatch):
    monkeypatch.setattr(reader, "PART_BYTES", request.param)


@pytest.mark.parametrize("name", READ_IN_PARTS)
async def test_leaving_out_entries_changes_nothing(
    monkeypatch, caplog, part_bytes, name
):
    feed, titles = READ_IN_PARTS[name]
    whole_reads = count_whole_reads(monkeypatch)

    await assert_reads_like_feedparser(monkeypatch, caplog, feed.encode(), titles)

    assert not whole_reads


@pytest.mark.parametrize("name", READ_WHOLE)
async def test_a_feed_that_leaves_a_doubt_is_read_whole(monkeypatch, caplog, name):
    feed, titles = READ_WHOLE[name]
    whole_reads = count_whole_reads(monkeypatch)

    await assert_reads_like_feedparser(monkeypatch, caplog, feed.encode(), titles)

    assert len(whole_reads) == 2


@pytest.mark.parametrize("name", ENCODED)
async def test_every_encoding_reads_like_feedparser(monkeypatch, caplog, name):
    whole_reads = count_whole_reads(monkeypatch)

    await assert_reads_like_feedparser(monkeypatch, caplog, ENCODED[name], ["b"])

    assert not whole_reads


async def test_only_the_wanted_entries_are_given_to_feedparser(monkeypatch):
    long = f"<description>{'long ' * 1000}</description>"
    given = []
    parse = feedparser.parse

    def parse_and_note(stream: io.BytesIO):
        given.append(stream.getvalue())
        return parse(stream)

    monkeypatch.setattr(feedparser, "parse", parse_and_note)
    feed = rss_feed(*[item(f"old{n}", OLD, long) for n in range(50)], item("b", NEW))

    outputs = await read_with_the_block(monkeypatch, feed.encode(), DAY)

    assert [entry.title for entry in outputs["entries"]] == ["b"]
    assert len(b"".join(given)) < 2000
    assert b"old" not in given[0]


async def test_a_full_text_that_the_description_replaces_is_not_cleaned(monkeypatch):
    """It is most of a podcast feed, and feedparser cleans its markup for nothing."""
    cleaned = []
    clean = feedparser.mixin._sanitize_html
    monkeypatch.setattr(
        feedparser.mixin,
        "_sanitize_html",
        lambda text, *args: cleaned.append(text) or clean(text, *args),
    )

    outputs = await read_with_the_block(
        monkeypatch, rss_feed(item("a", NEW, BOTH_TEXTS)).encode(), DAY
    )

    assert outputs["entries"][0].description == "<p>Short &amp; sweet</p>"
    assert not [text for text in cleaned if "All of it" in text]


async def assert_reads_like_feedparser(
    monkeypatch, caplog, body: bytes, titles: list[str] | None
) -> None:
    """For a day and for everything; *titles* are the ones expected for the day."""
    read_feed = reader.read_feed
    for minutes in (DAY, EVERYTHING):
        caplog.clear()
        outputs = await read_with_the_block(monkeypatch, body, minutes)
        warnings = warnings_in(caplog)

        caplog.clear()
        monkeypatch.setattr(rss, "read_feed", read_with_feedparser_alone)
        expected = await read_with_the_block(monkeypatch, body, minutes)
        monkeypatch.setattr(rss, "read_feed", read_feed)

        assert outputs == expected
        assert warnings == warnings_in(caplog)
        if minutes == DAY and titles is not None:
            assert [entry.title for entry in outputs["entries"]] == titles
        assert expected["entries"]


def warnings_in(caplog: pytest.LogCaptureFixture) -> list[str]:
    """Without the test server's access log, which says at which second it was asked."""
    return [
        record.getMessage()
        for record in caplog.records
        if record.levelno >= logging.WARNING
    ]


def read_with_feedparser_alone(content: bytes, since: datetime | None):
    return feedparser.parse(io.BytesIO(content))


def count_whole_reads(monkeypatch) -> list[bytes]:
    reads = []
    read_whole = reader._read_whole

    def read_and_note(head: bytes, utf8: bytes, start: int):
        reads.append(utf8)
        return read_whole(head, utf8, start)

    monkeypatch.setattr(reader, "_read_whole", read_and_note)
    return reads
