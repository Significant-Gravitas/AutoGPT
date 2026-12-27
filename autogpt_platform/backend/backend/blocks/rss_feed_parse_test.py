import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from aiohttp import web

from backend.blocks.rss import ReadRSSFeedBlock
from backend.util.feed.reader import MAX_FEED_PREAMBLE_BYTES
from backend.util.request_test_helpers import serve, trust_endpoints

# A body that feedparser is given as this path (its declaration is the one the
# reader writes, and is followed by a line break) and that the bound accepts (it
# holds "<a"), so only the stream stands behind it.
LOCAL_PATH = b"<?xml version='1.0' encoding='utf-8'?>\n<a.xml"

FEED = (
    b'<?xml version="1.0"?><rss version="2.0"><channel><item>'
    b"<title>From the feed</title><link>https://example.com/a</link>"
    b"</item></channel></rss>"
)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16"])
async def test_a_served_feed_is_parsed(monkeypatch, encoding):
    """A feed in either encoding survives the conversion the preamble is
    measured on: a UTF-16 body's own bytes hold no ``<`` the check can find."""
    declared = FEED.decode().replace('"1.0"?>', f'"1.0" encoding="{encoding}"?>')

    feed = await read_feed(declared.encode(encoding), monkeypatch)

    assert [entry["title"] for entry in feed["entries"]] == ["From the feed"]


async def test_a_body_that_names_a_local_file_is_not_read_from_disk(
    monkeypatch, tmp_path
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / LOCAL_PATH.decode()).write_bytes(FEED)
    # Without this the body resolves to nothing and the assertion below holds
    # whether the stream is there or not, which is no test of the stream.
    assert Path(LOCAL_PATH.decode()).read_bytes() == FEED

    with pytest.raises(ValueError, match="not a valid RSS or Atom feed"):
        await read_feed(LOCAL_PATH.replace(b"\n", b""), monkeypatch)


@pytest.mark.parametrize(
    "preamble",
    [
        b"\n" * (MAX_FEED_PREAMBLE_BYTES + 1),
        b"x" * (MAX_FEED_PREAMBLE_BYTES + 1),
        '<?xml version="1.0" encoding="cp037"?>'.encode("cp037")
        + b"<a"
        + "\n".encode("cp037") * (MAX_FEED_PREAMBLE_BYTES + 1),
    ],
    ids=["blank lines", "text", "declared encoding"],
)
async def test_a_feed_with_a_long_preamble_is_refused(monkeypatch, caplog, preamble):
    """The last body is short only in its own bytes: its declared encoding puts
    the long run before the first element once the parser's text is built."""
    refused = pytest.raises(ValueError, match="not a valid RSS or Atom feed")
    with caplog.at_level(logging.WARNING), refused:
        await read_feed(preamble + FEED, monkeypatch)

    assert f"No element in its first {MAX_FEED_PREAMBLE_BYTES} bytes" in caplog.text


async def test_the_preamble_limit_is_inclusive(monkeypatch):
    feed = FEED[FEED.index(b"<rss") :]

    read = await read_feed(b" " * MAX_FEED_PREAMBLE_BYTES + feed, monkeypatch)
    assert [entry["title"] for entry in read["entries"]] == ["From the feed"]

    with pytest.raises(ValueError, match="not a valid RSS or Atom feed"):
        await read_feed(b" " * (MAX_FEED_PREAMBLE_BYTES + 1) + feed, monkeypatch)


def test_the_preamble_bound_stays_within_its_measured_budget():
    """The parser's scan of the preamble is quadratic: 4 KiB of it costs ~54 ms
    of CPU, 8 KiB ~225 ms. Past that the bound needs a measurement, not a nudge."""
    assert MAX_FEED_PREAMBLE_BYTES <= 8192


async def read_feed(body: bytes, monkeypatch: pytest.MonkeyPatch) -> dict:
    trust_endpoints(monkeypatch, "127.0.0.1")
    async with feed_server(body) as url:
        return await ReadRSSFeedBlock.parse_feed(url)


@asynccontextmanager
async def feed_server(body: bytes) -> AsyncIterator[str]:
    async def answer(_: web.Request) -> web.Response:
        return web.Response(body=body, content_type="application/rss+xml")

    app = web.Application()
    app.router.add_get("/feed.xml", answer)
    runner, base = await serve(app)
    try:
        yield f"{base}/feed.xml"
    finally:
        await runner.cleanup()
