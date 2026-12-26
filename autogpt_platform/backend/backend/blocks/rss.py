import io
import logging
import re
from asyncio import sleep
from datetime import datetime, timedelta, timezone
from typing import Any

import feedparser
import pydantic

# Internal to feedparser, so re-check it on a version bump; the public
# surface has no equivalent and the raw body is the wrong thing to measure.
from feedparser.encodings import convert_to_utf8

from backend.blocks._base import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.model import SchemaField
from backend.util.request import (
    HTTPClientError,
    HTTPServerError,
    Requests,
    ResponseTooLargeError,
    UnresolvableHostError,
)

MAX_FEED_SIZE = 10 * 1024 * 1024
# feedparser scans the text before the first element with patterns that slow
# down sharply as it grows; real feeds keep it to a declaration and a doctype.
MAX_FEED_PREAMBLE_BYTES = 4096
# A site can be down for a moment, so a continuous read goes on past this many
# failed polls in a row. The next one ends it.
MAX_SKIPPED_POLLS = 2


class RSSEntry(pydantic.BaseModel):
    title: str
    link: str
    description: str
    pub_date: datetime
    author: str
    categories: list[str]


class ReadRSSFeedBlock(Block):
    class Input(BlockSchemaInput):
        rss_url: str = SchemaField(
            description="The URL of the RSS feed to read",
            placeholder="https://example.com/rss",
        )
        time_period: int = SchemaField(
            description="The time period to check in minutes relative to the run block runtime, e.g. 60 would check for new entries in the last hour.",
            placeholder="1440",
            default=1440,
        )
        polling_rate: int = SchemaField(
            description="The number of seconds to wait between polling attempts.",
            placeholder="300",
        )
        run_continuously: bool = SchemaField(
            description="Whether to run the block continuously or just once.",
            default=True,
        )

    class Output(BlockSchemaOutput):
        entry: RSSEntry = SchemaField(description="The RSS item")
        entries: list[RSSEntry] = SchemaField(description="List of all RSS entries")

    def __init__(self):
        super().__init__(
            id="5ebe6768-8e5d-41e3-9134-1c7bd89a8d52",
            input_schema=ReadRSSFeedBlock.Input,
            output_schema=ReadRSSFeedBlock.Output,
            description="Reads RSS feed entries from a given URL.",
            categories={BlockCategory.INPUT},
            test_input={
                "rss_url": "https://example.com/rss",
                "time_period": 10_000_000,
                "polling_rate": 1,
                "run_continuously": False,
            },
            test_output=[
                (
                    "entry",
                    RSSEntry(
                        title="Example RSS Item",
                        link="https://example.com/article",
                        description="This is an example RSS item description.",
                        pub_date=datetime(2023, 6, 23, 12, 30, 0, tzinfo=timezone.utc),
                        author="John Doe",
                        categories=["Technology", "News"],
                    ),
                ),
                (
                    "entries",
                    [
                        RSSEntry(
                            title="Example RSS Item",
                            link="https://example.com/article",
                            description="This is an example RSS item description.",
                            pub_date=datetime(
                                2023, 6, 23, 12, 30, 0, tzinfo=timezone.utc
                            ),
                            author="John Doe",
                            categories=["Technology", "News"],
                        ),
                    ],
                ),
            ],
            test_mock={
                "parse_feed": lambda *args, **kwargs: {
                    "entries": [
                        {
                            "title": "Example RSS Item",
                            "link": "https://example.com/article",
                            "summary": "This is an example RSS item description.",
                            "published_parsed": (2023, 6, 23, 12, 30, 0, 4, 174, 0),
                            "author": "John Doe",
                            "tags": [{"term": "Technology"}, {"term": "News"}],
                        }
                    ]
                }
            },
            effect=BlockEffect.READ,
        )

    @staticmethod
    async def parse_feed(url: str) -> dict[str, Any]:
        """The parsed feed. One that can't be read raises a ``ValueError`` with the
        reason: a feed without entries would mean there is nothing new."""
        try:
            # The client holds the download to the feed limit while it reads,
            # error responses included, so nothing over it is kept or logged.
            response = await Requests(
                raise_for_status=True, max_response_bytes=MAX_FEED_SIZE
            ).get(url)
        except Exception as e:
            raise _unreadable(url, e, _why_not_loaded(e)) from e

        try:
            # Converted up front so the preamble is measured on the text the
            # parser scans; no headers, as feedparser itself uses for a stream.
            utf8 = convert_to_utf8({}, response.content, {})
            if not _preamble_is_short(utf8):
                raise ValueError(
                    f"Feed has more than {MAX_FEED_PREAMBLE_BYTES} bytes "
                    "before its first element"
                )
            # A stream, because feedparser opens a bytes or str value as a file
            feed = feedparser.parse(io.BytesIO(utf8))
            # A web page parses as well, into a feed of no known version
            if not feed.version and not feed.entries:
                raise ValueError("Not a feed of a known version")
            return feed
        except Exception as e:
            raise _unreadable(url, e, "it is not a valid RSS or Atom feed") from e

    async def run(self, input_data: Input, **kwargs) -> BlockOutput:
        keep_going = True
        start_time = datetime.now(timezone.utc) - timedelta(
            minutes=input_data.time_period
        )
        # None until the feed has been read once: an address that never worked
        # is wrong, not down.
        skips_left = 0
        while keep_going:
            keep_going = input_data.run_continuously

            try:
                feed = await self.parse_feed(input_data.rss_url)
            except ValueError:
                if not skips_left:
                    raise
                skips_left -= 1
                await sleep(input_data.polling_rate)
                continue
            skips_left = MAX_SKIPPED_POLLS
            all_entries = []
            undated_count = 0

            for entry in feed["entries"]:
                parsed_date = entry.get("published_parsed") or entry.get(
                    "updated_parsed"
                )
                if not parsed_date:
                    undated_count += 1
                    continue
                pub_date = datetime(*parsed_date[:6], tzinfo=timezone.utc)

                if pub_date > start_time:
                    rss_entry = RSSEntry(
                        title=entry.get("title", ""),
                        link=entry.get("link", ""),
                        description=entry.get("summary", ""),
                        pub_date=pub_date,
                        author=entry.get("author", ""),
                        categories=[
                            tag["term"]
                            for tag in entry.get("tags", [])
                            if tag.get("term")
                        ],
                    )
                    all_entries.append(rss_entry)
                    yield "entry", rss_entry

            if undated_count:
                logging.warning(
                    f"Skipped {undated_count} RSS feed entries without a date"
                )

            yield "entries", all_entries
            if input_data.run_continuously:
                await sleep(input_data.polling_rate)


def _preamble_is_short(utf8: bytes) -> bool:
    # An element starting at MAX_FEED_PREAMBLE_BYTES still fits: "<" and one more
    return re.search(rb"<\w", utf8[: MAX_FEED_PREAMBLE_BYTES + 2]) is not None


def _unreadable(url: str, e: Exception, why: str) -> ValueError:
    """The error to raise for a feed that can't be read, once *e* is logged."""
    # Both are the feed server's to fill, so they go in as reprs:
    # plain-text logs take a line break in either as a new line.
    logging.warning(f"Failed to parse RSS feed from {url!r}: {e!r}")
    return ValueError(f"Could not read the feed: {why}")


def _why_not_loaded(e: Exception) -> str:
    """The reason for the user and for Otto. It leaves out what only the log may
    say: the response body an HTTP error quotes, which the feed's server wrote,
    and the internal IP address that a refused host resolved to."""
    match e:
        case ResponseTooLargeError():
            return f"it is larger than {MAX_FEED_SIZE // 1024**2} MB"
        case HTTPClientError() | HTTPServerError():
            return f"its server answered with HTTP {e.status_code}"
        case UnresolvableHostError():
            return "its site could not be found"
        case ValueError():
            return "its address is not valid or not allowed"
        case _:
            return f"the request failed ({type(e).__name__})"
