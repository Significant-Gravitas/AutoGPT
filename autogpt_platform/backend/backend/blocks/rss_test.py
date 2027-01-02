import asyncio
import socket
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from unittest.mock import ANY, AsyncMock, call, patch

import feedparser
import pytest
from aiohttp import web

from backend.blocks.rss import MAX_FEED_SIZE, ReadRSSFeedBlock, RSSEntry
from backend.blocks.test.rss_feeds import item, rss_feed
from backend.data.execution import ExecutionContext
from backend.util.exceptions import BlockExecutionError, BlockUnknownError
from backend.util.feed.process import FeedReaderStoppedError, FeedTooSlowError
from backend.util.request import UnresolvableHostError
from backend.util.request_test_helpers import serve, trust_endpoints

RSS_WITH_MISSING_FIELDS = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>Feed</title>
<item><title>Dated</title><link>https://example.com/dated</link>
<pubDate>Fri, 23 Jun 2023 12:30:00 GMT</pubDate></item>
<item><title>No date</title><link>https://example.com/undated</link></item>
<item><link>https://example.com/untitled</link>
<pubDate>Sat, 24 Jun 2023 12:30:00 GMT</pubDate></item>
<item><title>No link</title>
<pubDate>Sun, 25 Jun 2023 12:30:00 GMT</pubDate></item>
</channel></rss>"""

RSS_WITHOUT_ENTRIES = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>Feed</title></channel></rss>"""

INVALID_CHARACTER = """<?xml version="1.0"?>
<rss version="2.0"><channel><title>&#x110000;</title></channel></rss>"""

ATOM_UPDATED_ONLY = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>Feed</title>
<entry><title>Updated only</title>
<link href="https://example.com/updated"/>
<updated>2023-06-23T12:30:00Z</updated></entry>
</feed>"""

ATOM_CATEGORY_WITHOUT_TERM = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom"><title>Feed</title>
<entry><title>Categories</title>
<link href="https://example.com/categories"/>
<updated>2023-06-23T12:30:00Z</updated>
<category label="label only"/><category term="news"/></entry>
</feed>"""


@pytest.mark.parametrize("has_entries", [False, True])
@pytest.mark.parametrize("polling_rate", [0, 60, 300])
async def test_run_once_does_not_sleep(monkeypatch, has_entries, polling_rate):
    """Run once emits its results and finishes without a polling wait."""
    block = ReadRSSFeedBlock()
    published = datetime.now(timezone.utc).replace(microsecond=0)
    entry = {
        "title": "Example RSS item",
        "link": "https://example.com/article",
        "published_parsed": published.timetuple(),
    }
    undated = {
        "title": "No date",
        "link": "https://example.com/undated",
    }
    parse_feed = AsyncMock(
        return_value={"entries": [entry, undated] if has_entries else []}
    )
    sleep = AsyncMock()
    monkeypatch.setattr(block, "parse_feed", parse_feed)
    monkeypatch.setattr("backend.blocks.rss.sleep", sleep)

    input_data = ReadRSSFeedBlock.Input(
        rss_url="https://example.com/rss",
        polling_rate=polling_rate,
        run_continuously=False,
    )
    outputs = [output async for output in block.run(input_data)]

    expected_entry = RSSEntry(
        title=entry["title"],
        link=entry["link"],
        description="",
        pub_date=published,
        author="",
        categories=[],
    )
    assert outputs == (
        [("entry", expected_entry), ("entries", [expected_entry])]
        if has_entries
        else [("entries", [])]
    )
    [(url, since)] = [call.args for call in parse_feed.await_args_list]
    assert url == input_data.rss_url
    window = timedelta(minutes=input_data.time_period)
    assert abs(published - window - since) < timedelta(minutes=5)
    sleep.assert_not_called()


async def test_continuous_mode_sleeps_between_polls(monkeypatch):
    """Continuous mode waits between polls and remains cancellable."""
    block = ReadRSSFeedBlock()
    parse_feed = AsyncMock(side_effect=[{"entries": []}, {"entries": []}])
    sleep = AsyncMock(side_effect=[None, asyncio.CancelledError])
    monkeypatch.setattr(block, "parse_feed", parse_feed)
    monkeypatch.setattr("backend.blocks.rss.sleep", sleep)

    input_data = ReadRSSFeedBlock.Input(
        rss_url="https://example.com/rss",
        polling_rate=42,
        run_continuously=True,
    )

    outputs = []
    with pytest.raises(asyncio.CancelledError):
        async for output in block.run(input_data):
            outputs.append(output)
            assert parse_feed.await_count == len(outputs)
            assert sleep.await_count == len(outputs) - 1

    assert outputs == [("entries", []), ("entries", [])]
    assert parse_feed.await_args_list == [call(input_data.rss_url, ANY)] * 2
    assert sleep.await_args_list == [call(42)] * 2


async def test_entries_missing_fields_do_not_abort_block():
    outputs = await run_block(RSS_WITH_MISSING_FIELDS)

    assert [e.title for e in outputs["entry"]] == ["Dated", "", "No link"]
    assert [e.link for e in outputs["entry"]] == [
        "https://example.com/dated",
        "https://example.com/untitled",
        "",
    ]
    assert outputs["entries"] == outputs["entry"]


async def test_skipped_undated_entries_are_logged(caplog):
    with caplog.at_level("WARNING"):
        await run_block(RSS_WITH_MISSING_FIELDS)

    assert "Skipped 1 RSS feed entries without a date" in caplog.text
    assert "example.com" not in caplog.text


async def test_atom_entry_with_only_updated_uses_updated_date():
    outputs = await run_block(ATOM_UPDATED_ONLY)

    assert len(outputs["entries"]) == 1
    assert outputs["entries"][0].title == "Updated only"
    assert outputs["entries"][0].pub_date == datetime(
        2023, 6, 23, 12, 30, 0, tzinfo=timezone.utc
    )


async def test_category_without_term_is_ignored():
    outputs = await run_block(ATOM_CATEGORY_WITHOUT_TERM)

    assert outputs["entries"][0].categories == ["news"]


@pytest.mark.parametrize(
    ("status", "body", "why"),
    [
        (404, b"Not here", "its server answered with HTTP 404"),
        (503, b"Not now", "its server answered with HTTP 503"),
        (200, b"<html></html>", "it is not a valid RSS or Atom feed"),
        (200, b"", "it is not a valid RSS or Atom feed"),
        (200, INVALID_CHARACTER.encode(), "it is not a valid RSS or Atom feed"),
    ],
    ids=["gone", "down", "a web page", "empty", "invalid character"],
)
async def test_a_feed_that_cannot_be_read_fails_with_the_reason(
    monkeypatch, status, body, why
):
    """It never outputs an empty list, which would say there is nothing new."""
    outputs, error, _ = await read_polls(monkeypatch, [(status, body)])

    assert outputs == []
    assert str(error) == f"Could not read the feed: {why}"


async def test_an_entry_read_by_the_reader_process_comes_out_whole(monkeypatch):
    """Dates and tags cross as JSON on the way back."""
    published = datetime.now(timezone.utc).replace(microsecond=0) - timedelta(hours=1)
    more = (
        "<description>Notes</description><author>Ana</author><category>News</category>"
    )
    feed = rss_feed(item("a", format_datetime(published, usegmt=True), more))

    outputs, error, _ = await read_polls(monkeypatch, [(200, feed.encode())])

    entry = RSSEntry(
        title="a",
        link="https://feed.example/a",
        description="Notes",
        pub_date=published,
        author="Ana",
        categories=["News"],
    )
    assert error is None
    assert outputs == [("entry", entry), ("entries", [entry])]


@pytest.mark.parametrize(
    ("failure", "why"),
    [
        (FeedTooSlowError(12), "it took longer than 12 seconds to read"),
        (FeedReaderStoppedError("Exit code -9"), "its reader stopped unexpectedly"),
    ],
)
async def test_a_reader_that_does_not_finish_fails_with_the_reason(
    monkeypatch, failure, why
):
    read = AsyncMock(side_effect=failure)
    monkeypatch.setattr("backend.blocks.rss.read_feed_in_process", read)

    outputs, error, _ = await read_polls(
        monkeypatch, [(200, RSS_WITHOUT_ENTRIES.encode())]
    )

    assert outputs == []
    assert str(error) == f"Could not read the feed: {why}"


async def test_a_reader_that_cannot_be_started_is_not_blamed_on_the_feed(monkeypatch):
    """That's ours to fix, so it isn't taken for a failed poll."""
    read = AsyncMock(side_effect=OSError("Too many open files"))
    monkeypatch.setattr("backend.blocks.rss.read_feed_in_process", read)
    polls = [(200, RSS_WITHOUT_ENTRIES.encode())] * 3

    with pytest.raises(BlockUnknownError, match="Too many open files"):
        await read_polls(monkeypatch, polls, continuously=True)

    read.assert_awaited_once()


async def test_a_feed_over_the_limit_fails_before_it_is_downloaded(monkeypatch):
    async def answer(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse()
        response.content_length = MAX_FEED_SIZE + 1
        await response.prepare(request)
        return response

    app = web.Application()
    app.router.add_get("/feed.xml", answer)
    runner, base = await serve(app)
    trust_endpoints(monkeypatch, "127.0.0.1")

    try:
        with pytest.raises(ValueError) as failure:
            await ReadRSSFeedBlock.parse_feed(f"{base}/feed.xml")
    finally:
        await runner.cleanup()

    assert str(failure.value) == "Could not read the feed: it is larger than 100 MB"


@pytest.mark.parametrize(
    ("url", "resolved"),
    [
        ("http://feed.example/feed.xml", ["10.0.0.7"]),
        ("http://feed.example/feed.xml", UnresolvableHostError("No such host")),
        ("not an address", AssertionError("Nothing to look up")),
    ],
    ids=["refused", "unknown", "malformed"],
)
async def test_an_address_that_cannot_be_used_fails_with_one_reason(
    monkeypatch, caplog, url, resolved
):
    """Whether a host is refused or unknown, and what it resolved to, is for the
    log alone: it can be internal."""
    lookup = AsyncMock(side_effect=[resolved])
    monkeypatch.setattr("backend.util.request._resolve_host", lookup)

    with caplog.at_level("WARNING"), pytest.raises(ValueError) as failure:
        await ReadRSSFeedBlock.parse_feed(url)

    reason = "its address could not be found or is not allowed"
    assert str(failure.value) == f"Could not read the feed: {reason}"
    assert url in caplog.text


async def test_a_server_that_does_not_answer_fails_the_read(monkeypatch):
    trust_endpoints(monkeypatch, "127.0.0.1")

    with socket.socket() as not_listening:
        not_listening.bind(("127.0.0.1", 0))
        port = not_listening.getsockname()[1]
        with pytest.raises(ValueError, match="its server could not be reached$"):
            await ReadRSSFeedBlock.parse_feed(f"http://127.0.0.1:{port}/feed.xml")


async def test_a_feed_without_entries_has_nothing_new(monkeypatch):
    outputs, error, _ = await read_polls(
        monkeypatch, [(200, RSS_WITHOUT_ENTRIES.encode())]
    )

    assert outputs == [("entries", [])]
    assert error is None


async def test_a_continuous_read_goes_on_past_two_failed_polls_in_a_row(monkeypatch):
    """A failed poll outputs nothing, and the third in a row ends the read."""
    up, down = (200, RSS_WITHOUT_ENTRIES.encode()), (503, b"Not now")
    outputs, error, sleep = await read_polls(
        monkeypatch, [up, down, down, up, down, down, down, up], continuously=True
    )

    assert outputs == [("entries", []), ("entries", [])]
    assert str(error) == "Could not read the feed: its server answered with HTTP 503"
    assert sleep.await_args_list == [call(420)] * 6


async def test_a_continuous_read_of_a_feed_that_never_worked_ends_at_once(monkeypatch):
    outputs, error, sleep = await read_polls(
        monkeypatch, [(404, b"Not here")] * 3, continuously=True
    )

    assert outputs == []
    assert str(error) == "Could not read the feed: its server answered with HTTP 404"
    sleep.assert_not_awaited()


async def test_an_error_response_is_held_to_the_feed_limit(monkeypatch, caplog):
    """A failing feed server fills the body it sends; the client stops reading
    at the feed limit, so none of it reaches the log."""
    runner, base = await serve_feed(status=404, body=b"NOTINLOG" * 200)
    trust_endpoints(monkeypatch, "127.0.0.1")
    monkeypatch.setattr("backend.blocks.rss.MAX_FEED_SIZE", 1024)

    try:
        with caplog.at_level("WARNING"), pytest.raises(ValueError):
            await ReadRSSFeedBlock.parse_feed(f"{base}/feed.xml")
    finally:
        await runner.cleanup()

    (record,) = caplog.records
    assert "NOTINLOG" not in record.getMessage()
    assert "larger than 1024 bytes" in record.getMessage()


async def test_a_failed_feed_read_logs_one_line(monkeypatch, caplog):
    """A line break in the URL or in the body the message quotes stays inside
    the line. The body stays out of the reason the block gives."""
    runner, base = await serve_feed(
        status=404, body=b"refused\nand a second line\n" * 9
    )
    trust_endpoints(monkeypatch, "127.0.0.1")

    try:
        with caplog.at_level("WARNING"), pytest.raises(ValueError) as failure:
            await ReadRSSFeedBlock.parse_feed(f"{base}/feed.xml?q=\nand a second line")
    finally:
        await runner.cleanup()

    (record,) = caplog.records
    assert "refused" in record.getMessage()
    assert "\n" not in record.getMessage()
    assert "refused" not in str(failure.value)


async def serve_feed(status: int, body: bytes) -> tuple[web.AppRunner, str]:
    async def answer(_: web.Request) -> web.Response:
        return web.Response(status=status, body=body)

    app = web.Application()
    app.router.add_get("/feed.xml", answer)
    return await serve(app)


async def read_polls(
    monkeypatch: pytest.MonkeyPatch,
    answers: list[tuple[int, bytes]],
    continuously: bool = False,
) -> tuple[list, BlockExecutionError | None, AsyncMock]:
    """Runs the block as the executor does, against a server that gives each poll
    the next of *answers*: its outputs, the error that ended it, and its waits."""
    polls = iter(answers)

    async def answer(_: web.Request) -> web.Response:
        status, body = next(polls)
        return web.Response(status=status, body=body)

    app = web.Application()
    app.router.add_get("/feed.xml", answer)
    runner, base = await serve(app)
    trust_endpoints(monkeypatch, "127.0.0.1")
    # Runs out, so a read that should have ended fails instead of going on
    sleep = AsyncMock(side_effect=[None] * len(answers))
    monkeypatch.setattr("backend.blocks.rss.sleep", sleep)
    given = {
        "rss_url": f"{base}/feed.xml",
        "polling_rate": 420,
        "run_continuously": continuously,
    }
    outputs, error = [], None
    try:
        async for output in ReadRSSFeedBlock().execute(
            given, execution_context=ExecutionContext()
        ):
            outputs.append(output)
    except BlockExecutionError as e:
        error = e
    finally:
        await runner.cleanup()
    return outputs, error, sleep


async def run_block(feed_xml: str) -> dict:
    block = ReadRSSFeedBlock()
    input_data = ReadRSSFeedBlock.Input(
        rss_url="https://example.com/rss",
        time_period=10_000_000,
        polling_rate=0,
        run_continuously=False,
    )
    feed = feedparser.parse(feed_xml)
    outputs: dict = {"entry": []}
    with patch.object(ReadRSSFeedBlock, "parse_feed", new=AsyncMock(return_value=feed)):
        async for name, value in block.run(input_data):
            if name == "entry":
                outputs["entry"].append(value)
            else:
                outputs[name] = value
    return outputs
