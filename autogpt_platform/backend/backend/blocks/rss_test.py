import asyncio
import logging
from asyncio import CancelledError
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from email.utils import format_datetime
from unittest.mock import AsyncMock, call, patch

import feedparser
import pytest
from aiohttp import web

from backend.blocks.rss import (
    MAX_FEED_PREAMBLE_BYTES,
    ReadRSSFeedBlock,
    RSSEntry,
)
from backend.data.execution import ExecutionContext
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
    parse_feed.assert_awaited_once_with(input_data.rss_url)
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
        polling_rate=420,
        run_continuously=True,
    )

    outputs = []
    with pytest.raises(asyncio.CancelledError):
        async for output in block.run(input_data):
            outputs.append(output)
            assert parse_feed.await_count == len(outputs)
            assert sleep.await_count == len(outputs) - 1

    assert outputs == [("entries", []), ("entries", [])]
    assert parse_feed.await_args_list == [call(input_data.rss_url)] * 2
    assert sleep.await_args_list == [call(420)] * 2


@pytest.mark.parametrize("polling_rate", [-1, 0, 1, 59])
async def test_continuous_mode_waits_at_least_the_minimum(monkeypatch, polling_rate):
    """A polling rate below the minimum waits the minimum between polls."""
    block = ReadRSSFeedBlock()
    sleep = AsyncMock(side_effect=asyncio.CancelledError)
    monkeypatch.setattr(block, "parse_feed", AsyncMock(return_value={"entries": []}))
    monkeypatch.setattr("backend.blocks.rss.sleep", sleep)

    input_data = ReadRSSFeedBlock.Input(
        rss_url="https://example.com/rss",
        polling_rate=polling_rate,
        run_continuously=True,
    )
    with pytest.raises(asyncio.CancelledError):
        _ = [output async for output in block.run(input_data)]

    sleep.assert_awaited_once_with(ReadRSSFeedBlock.MIN_POLLING_RATE_SECONDS)


@pytest.mark.parametrize(
    "polls, expected",
    [
        ([["old"], ["old"], ["new", "old"]], [["old"], [], ["new"]]),
        ([["a"], ["b", "a"]], [["a"], ["b"]]),
        ([["future", "a"], ["future", "a", "later"]], [["future", "a"], ["later"]]),
    ],
    ids=["later-entry", "same-timestamp", "future-dated"],
)
async def test_continuous_mode_outputs_each_entry_once(monkeypatch, polls, expected):
    """Every entry is output once, whatever order and dates later polls bring."""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    dates = {
        "old": now,
        "new": now + timedelta(minutes=1),
        "a": now,
        "b": now,
        "future": now + timedelta(days=365),
        "later": now + timedelta(hours=1),
    }
    block = ReadRSSFeedBlock()
    parse_feed = AsyncMock(
        side_effect=[
            {"entries": [_feed_entry(title, dates[title]) for title in poll]}
            for poll in polls
        ]
    )
    sleep = AsyncMock(side_effect=[None] * (len(polls) - 1) + [asyncio.CancelledError])
    monkeypatch.setattr(block, "parse_feed", parse_feed)
    monkeypatch.setattr("backend.blocks.rss.sleep", sleep)

    input_data = ReadRSSFeedBlock.Input(
        rss_url="https://example.com/rss",
        polling_rate=60,
        run_continuously=True,
    )
    polled = []
    with pytest.raises(asyncio.CancelledError):
        async for name, value in block.run(input_data):
            if name == "entries":
                polled.append([e.title for e in value])

    assert polled == expected


@pytest.mark.parametrize(
    "polling_rate, run_continuously, hits",
    [(1, True, 1), (60, True, 0), (1, False, 0)],
    ids=["raised", "at the floor", "run once"],
)
async def test_the_polling_floor_reports_its_hit_once_a_run(
    monkeypatch, caplog, polling_rate, run_continuously, hits
):
    """The floor replaces a saved rate once a run, so one record names the read;
    a rate at the floor and a run-once read leave none."""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    block = ReadRSSFeedBlock()
    monkeypatch.setattr(
        block,
        "parse_feed",
        AsyncMock(return_value={"entries": [_feed_entry("a", now)]}),
    )
    monkeypatch.setattr(
        "backend.blocks.rss.sleep", AsyncMock(side_effect=[None, CancelledError])
    )
    input_data = ReadRSSFeedBlock.Input(
        rss_url="https://example.com/rss",
        polling_rate=polling_rate,
        run_continuously=run_continuously,
    )

    with caplog.at_level(logging.ERROR):
        with suppress(CancelledError):
            async for _ in block.run(
                input_data, execution_context=ExecutionContext(user_id="user-a")
            ):
                pass

    records = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert len(records) == hits
    for record in records:
        assert record.getMessage() == (
            "A continuous RSS read waits the least allowed time, not its saved rate"
        )
        fields = record.__dict__["json_fields"]
        assert fields["user_id"] == "user-a"
        assert fields["limit"] == "rss_min_polling_rate_seconds"
        assert fields["limit_seconds"] == ReadRSSFeedBlock.MIN_POLLING_RATE_SECONDS
        assert fields["saved_seconds"] == polling_rate


async def test_a_shared_key_keeps_the_newest_date_it_was_output_with(monkeypatch):
    """Two entries of one poll sharing a key are remembered by the newer date, so
    the cutoff does not fall back and a future-dated one is not output twice."""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    both = {"title": "Daily digest", "summary": "Same body"}
    entries = [
        {**both, "published_parsed": (now + timedelta(days=365)).timetuple()},
        {**both, "published_parsed": (now - timedelta(minutes=4)).timetuple()},
        _feed_entry("apart", now - timedelta(minutes=3)),
    ]
    block = ReadRSSFeedBlock()
    monkeypatch.setattr(
        block, "parse_feed", AsyncMock(return_value={"entries": entries})
    )
    monkeypatch.setattr(
        "backend.blocks.rss.sleep", AsyncMock(side_effect=[None, CancelledError])
    )
    input_data = ReadRSSFeedBlock.Input(
        rss_url="https://example.com/rss",
        time_period=60,
        polling_rate=60,
        run_continuously=True,
    )

    polled = []
    with suppress(CancelledError):
        async for name, value in block.run(input_data):
            if name == "entries":
                polled.append([entry.title for entry in value])

    assert polled == [["Daily digest", "Daily digest", "apart"], []]


async def test_a_poll_outputs_two_entries_that_share_a_key():
    """A feed can carry two entries with one id, link, title and summary that
    differ only by date; the record of entries output holds back neither."""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    both = {"title": "Daily digest", "summary": "Same body"}
    dates = [now - timedelta(minutes=2), now - timedelta(minutes=1)]
    block = ReadRSSFeedBlock()
    parse_feed = AsyncMock(
        return_value={
            "entries": [{**both, "published_parsed": d.timetuple()} for d in dates]
        }
    )

    with patch.object(block, "parse_feed", parse_feed):
        outputs = [
            value
            async for name, value in block.run(
                ReadRSSFeedBlock.Input(
                    rss_url="https://example.com/rss",
                    time_period=60,
                    polling_rate=60,
                    run_continuously=False,
                )
            )
            if name == "entry"
        ]

    assert [entry.pub_date for entry in outputs] == dates


async def test_continuous_mode_outputs_each_entry_once_with_missing_fields(
    monkeypatch,
):
    """Undated entries are skipped, and ones with no title or link stay apart."""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    undated = {"title": "undated", "link": "https://example.com/undated"}
    a, b = _feed_entry("a", now), _feed_entry("b", now)
    future = _feed_entry("future", now + timedelta(days=365))
    later = _feed_entry("later", now + timedelta(hours=1))
    one, two = (
        {"summary": text, "published_parsed": now.timetuple()} for text in ("1", "2")
    )
    block = ReadRSSFeedBlock()
    parse_feed = AsyncMock(
        side_effect=[
            {"entries": [undated, a, future, one]},
            {"entries": [undated, b, a, future, one, two, later]},
        ]
    )
    sleep = AsyncMock(side_effect=[None, asyncio.CancelledError])
    monkeypatch.setattr(block, "parse_feed", parse_feed)
    monkeypatch.setattr("backend.blocks.rss.sleep", sleep)

    input_data = ReadRSSFeedBlock.Input(
        rss_url="https://example.com/rss",
        polling_rate=60,
        run_continuously=True,
    )
    polled = []
    with pytest.raises(asyncio.CancelledError):
        async for name, value in block.run(input_data):
            if name == "entries":
                polled.append([e.title or e.description for e in value])

    assert polled == [["a", "future", "1"], ["b", "2", "later"]]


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


async def test_an_error_response_is_held_to_the_feed_limit(monkeypatch, caplog):
    """A failing feed server fills the body it sends; the client stops reading
    at the feed limit, so none of it reaches the log."""
    runner, base = await serve_feed(status=404, body=b"NOTINLOG" * 200)
    trust_endpoints(monkeypatch, "127.0.0.1")
    monkeypatch.setattr("backend.blocks.rss.MAX_FEED_SIZE", 1024)

    try:
        with caplog.at_level("WARNING"):
            feed = await ReadRSSFeedBlock.parse_feed(f"{base}/feed.xml")
    finally:
        await runner.cleanup()

    assert feed == {"entries": []}
    (record,) = caplog.records
    assert "NOTINLOG" not in record.getMessage()
    assert "larger than 1024 bytes" in record.getMessage()


async def test_a_failed_feed_read_logs_one_line(monkeypatch, caplog):
    """A line break in the URL or in the body the message quotes stays inside
    the line."""
    runner, base = await serve_feed(
        status=404, body=b"refused\nand a second line\n" * 9
    )
    trust_endpoints(monkeypatch, "127.0.0.1")

    try:
        with caplog.at_level("WARNING"):
            feed = await ReadRSSFeedBlock.parse_feed(
                f"{base}/feed.xml?q=\nand a second line"
            )
    finally:
        await runner.cleanup()

    assert feed == {"entries": []}
    (record,) = caplog.records
    assert "refused" in record.getMessage()
    assert "\n" not in record.getMessage()


@pytest.mark.parametrize(
    "refused_answer, feed_limit, logged",
    [
        (
            lambda old, unseen: _rss(old, unseen, padding=4096),
            2048,
            "larger than 2048 bytes",
        ),
        (
            lambda old, unseen: b"x" * (MAX_FEED_PREAMBLE_BYTES + 1)
            + _rss(old, unseen),
            None,
            f"more than {MAX_FEED_PREAMBLE_BYTES} bytes",
        ),
    ],
    ids=["over the feed limit", "a long preamble"],
)
async def test_a_continuous_read_outputs_new_entries_and_skips_a_refused_feed(
    monkeypatch, caplog, refused_answer, feed_limit, logged
):
    """Three polls of a live feed server: the second answer is refused, for its
    size or for its preamble, and outputs nothing; the third outputs only the
    entry the first did not. A poll the parser refuses must not make the next
    one repeat an entry already output."""
    now = datetime.now(timezone.utc).replace(microsecond=0)
    old, new = ("old", now - timedelta(minutes=2)), ("new", now - timedelta(minutes=1))
    unseen = ("unseen", new[1])
    answers = iter([_rss(old), refused_answer(old, unseen), _rss(old, new)])

    async def answer(_: web.Request) -> web.Response:
        return web.Response(body=next(answers))

    app = web.Application()
    app.router.add_get("/feed.xml", answer)
    runner, base = await serve(app)
    trust_endpoints(monkeypatch, "127.0.0.1")
    if feed_limit is not None:
        monkeypatch.setattr("backend.blocks.rss.MAX_FEED_SIZE", feed_limit)
    monkeypatch.setattr(
        "backend.blocks.rss.sleep",
        AsyncMock(side_effect=[None, None, asyncio.CancelledError]),
    )
    input_data = ReadRSSFeedBlock.Input(
        rss_url=f"{base}/feed.xml",
        time_period=60,
        polling_rate=60,
        run_continuously=True,
    )
    polls: list[list[str]] = []

    try:
        with caplog.at_level("WARNING"), pytest.raises(asyncio.CancelledError):
            async for name, value in ReadRSSFeedBlock().run(input_data):
                if name == "entries":
                    polls.append([entry.title for entry in value])
    finally:
        await runner.cleanup()

    assert polls == [["old"], [], ["new"]]
    assert logged in caplog.text


async def serve_feed(status: int, body: bytes) -> tuple[web.AppRunner, str]:
    async def answer(_: web.Request) -> web.Response:
        return web.Response(status=status, body=body)

    app = web.Application()
    app.router.add_get("/feed.xml", answer)
    return await serve(app)


def _feed_entry(title: str, published: datetime) -> dict:
    return {
        "title": title,
        "link": f"https://example.com/{title}",
        "published_parsed": published.timetuple(),
    }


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


def _rss(*items: tuple[str, datetime], padding: int = 0) -> bytes:
    entries = "".join(
        f"<item><title>{title}</title><link>https://example.com/{title}</link>"
        f"<pubDate>{format_datetime(date, usegmt=True)}</pubDate></item>"
        for title, date in items
    )
    return (
        '<?xml version="1.0"?><rss version="2.0"><channel><title>Feed</title>'
        f"<description>{'x' * padding}</description>{entries}</channel></rss>"
    ).encode()
