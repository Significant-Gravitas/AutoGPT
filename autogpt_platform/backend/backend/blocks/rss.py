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
from backend.data.execution import ExecutionContext
from backend.data.model import SchemaField
from backend.util.request import Requests

MAX_FEED_SIZE = 10 * 1024 * 1024
# feedparser scans the text before the first element with patterns that slow
# down sharply as it grows; real feeds keep it to a declaration and a doctype.
MAX_FEED_PREAMBLE_BYTES = 4096


class RSSEntry(pydantic.BaseModel):
    title: str
    link: str
    description: str
    pub_date: datetime
    author: str
    categories: list[str]


class ReadRSSFeedBlock(Block):
    # Each poll downloads the whole feed again, and feeds rarely change faster.
    MIN_POLLING_RATE_SECONDS = 60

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
            description="The number of seconds to wait between polling attempts (at least 60).",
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
        try:
            # The client holds the download to the feed limit while it reads,
            # error responses included, so nothing over it is kept or logged.
            response = await Requests(
                raise_for_status=True, max_response_bytes=MAX_FEED_SIZE
            ).get(url)
            # Converted up front so the preamble is measured on the text the
            # parser scans; no headers, as feedparser itself uses for a stream.
            utf8 = convert_to_utf8({}, response.content, {})
            if not _preamble_is_short(utf8):
                raise ValueError(
                    f"Feed has more than {MAX_FEED_PREAMBLE_BYTES} bytes "
                    "before its first element"
                )
            # A stream, because feedparser opens a bytes or str value as a file
            return feedparser.parse(io.BytesIO(utf8))
        except Exception as e:
            # Both are the feed server's to fill, so they go in as reprs:
            # plain-text logs take a line break in either as a new line.
            logging.warning(f"Failed to parse RSS feed from {url!r}: {e!r}")
            return {"entries": []}

    async def run(
        self,
        input_data: Input,
        *,
        execution_context: ExecutionContext | None = None,
        **kwargs,
    ) -> BlockOutput:
        keep_going = True
        if (
            input_data.run_continuously
            and input_data.polling_rate < self.MIN_POLLING_RATE_SECONDS
        ):
            _log_polling_floor_hit(
                input_data.polling_rate,
                self.MIN_POLLING_RATE_SECONDS,
                execution_context.user_id if execution_context else None,
            )
        cutoff = datetime.now(timezone.utc) - timedelta(minutes=input_data.time_period)
        # Entries earlier polls output, by a hash of their id, link, title and
        # summary; a poll's own join at its end, so it keeps its own duplicates.
        output: dict[int, datetime] = {}
        while keep_going:
            keep_going = input_data.run_continuously

            polled_at = datetime.now(timezone.utc)
            feed = await self.parse_feed(input_data.rss_url)
            all_entries = []
            this_poll: dict[int, datetime] = {}
            undated_count = 0

            for entry in feed["entries"]:
                parsed_date = entry.get("published_parsed") or entry.get(
                    "updated_parsed"
                )
                if not parsed_date:
                    undated_count += 1
                    continue
                pub_date = datetime(*parsed_date[:6], tzinfo=timezone.utc)
                title, link = entry.get("title", ""), entry.get("link", "")
                description = entry.get("summary", "")
                # The id and summary tell apart entries missing a title and a link.
                key = hash((entry.get("id", ""), link, title, description))
                if pub_date < cutoff or key in output:
                    continue
                rss_entry = RSSEntry(
                    title=title,
                    link=link,
                    description=description,
                    pub_date=pub_date,
                    author=entry.get("author", ""),
                    categories=[
                        tag["term"] for tag in entry.get("tags", []) if tag.get("term")
                    ],
                )
                all_entries.append(rss_entry)
                # The newest date this key was output with: the cutoff and
                # the pruning below both read it.
                this_poll[key] = max(pub_date, this_poll.get(key, pub_date))
                yield "entry", rss_entry

            if undated_count:
                logging.warning(
                    f"Skipped {undated_count} RSS feed entries without a date"
                )

            yield "entries", all_entries
            output.update(this_poll)
            # Later polls skip what is older than the newest entry output; a
            # future-dated one is remembered instead, so it holds back nothing.
            cutoff = max((d for d in output.values() if d <= polled_at), default=cutoff)
            output = {key: date for key, date in output.items() if date >= cutoff}
            if input_data.run_continuously:
                await sleep(max(input_data.polling_rate, self.MIN_POLLING_RATE_SECONDS))


def _log_polling_floor_hit(saved_rate: int, floor: int, user_id: str | None) -> None:
    """At ERROR, the level the backend's Sentry integration turns into an event, so
    a read whose saved rate the floor replaces is not left unseen. Once per run."""
    logging.error(
        "A continuous RSS read waits the least allowed time, not its saved rate",
        extra={
            "json_fields": {
                "user_id": user_id,
                "limit": "rss_min_polling_rate_seconds",
                "limit_seconds": floor,
                "saved_seconds": saved_rate,
            }
        },
    )


def _preamble_is_short(utf8: bytes) -> bool:
    # An element starting at MAX_FEED_PREAMBLE_BYTES still fits: "<" and one more
    return re.search(rb"<\w", utf8[: MAX_FEED_PREAMBLE_BYTES + 2]) is not None
