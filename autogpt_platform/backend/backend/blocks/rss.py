import asyncio
import logging
from asyncio import sleep, to_thread
from datetime import datetime, timedelta, timezone
from time import monotonic
from typing import Any

import pydantic

from backend.blocks._base import (
    DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS,
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
)
from backend.data.model import SchemaField
from backend.util.feed.reader import FeedTooLargeError, read_feed
from backend.util.request import (
    HTTPClientError,
    HTTPServerError,
    Requests,
    ResponseTooLargeError,
)

DEFAULT_CONTINUOUS_RUNTIME_SECONDS = 60 * 60
MAX_CONTINUOUS_RUNTIME_SECONDS = 4 * 60 * 60
# Room for the largest real feeds seen, around 90 MB: podcasts of 12,000 episodes.
MAX_FEED_SIZE = 100 * 1024 * 1024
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
    execution_timeout_seconds: int | None = (
        MAX_CONTINUOUS_RUNTIME_SECONDS + DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS
    )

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
        max_duration_seconds: int = SchemaField(
            description="Maximum time to poll continuously before this block finishes.",
            default=DEFAULT_CONTINUOUS_RUNTIME_SECONDS,
            ge=1,
            le=MAX_CONTINUOUS_RUNTIME_SECONDS,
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
    async def parse_feed(url: str, since: datetime | None = None) -> dict[str, Any]:
        """The entries of a feed, without the ones dated before *since*. A feed that
        can't be read raises a ``ValueError`` with the reason: one without entries
        would mean there is nothing new."""
        try:
            # The client holds the download to the feed limit while it reads,
            # error responses included, so nothing over it is kept or logged.
            response = await Requests(
                raise_for_status=True, max_response_bytes=MAX_FEED_SIZE
            ).get(url)
        except Exception as e:
            raise _unreadable(url, e, _why_not_loaded(e)) from e

        try:
            # In a thread: it can take seconds when every entry is wanted
            return await to_thread(read_feed, response.content, since)
        except FeedTooLargeError as e:
            raise _unreadable(url, e, str(e)) from e
        except Exception as e:
            raise _unreadable(url, e, "it is not a valid RSS or Atom feed") from e

    async def run(self, input_data: Input, **kwargs) -> BlockOutput:
        # The window cutoff is fixed at run start: advancing it to the newest
        # pub_date seen would skip entries from feeds that stamp local time as
        # UTC and entries that appear late with an older pub_date. A continuous
        # run skips the entries it already emitted (by id, else link) instead;
        # the set stays small because the run is bounded by max_duration_seconds.
        # A one-shot run returns every entry, as it did before polling existed.
        window_start = datetime.now(timezone.utc) - timedelta(
            minutes=input_data.time_period
        )
        emitted_keys: set[str] = set()
        deadline = monotonic() + input_data.max_duration_seconds
        # No skips until the feed has been read once: an address that never worked
        # is wrong, not down.
        skips_left = 0

        while True:
            if input_data.run_continuously:
                remaining_seconds = deadline - monotonic()
                if remaining_seconds <= 0:
                    break
                timeout = remaining_seconds
            else:
                timeout = DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS

            try:
                feed = await asyncio.wait_for(
                    self.parse_feed(input_data.rss_url, window_start),
                    timeout=timeout,
                )
            except asyncio.TimeoutError:
                if not input_data.run_continuously:
                    raise TimeoutError(
                        "Fetching the RSS feed timed out after "
                        f"{DEFAULT_BLOCK_EXECUTION_TIMEOUT_SECONDS} seconds"
                    ) from None
                # A throttled or stuck feed finishes the run normally at the
                # configured duration instead of failing at the executor cap.
                break
            except ValueError:
                if not skips_left:
                    raise
                skips_left -= 1
                if not await _wait_for_next_poll(deadline, input_data.polling_rate):
                    break
                continue
            skips_left = MAX_SKIPPED_POLLS

            all_entries = []
            undated_count = feed.get("undated", 0)

            for entry in feed["entries"]:
                parsed_date = entry.get("published_parsed") or entry.get(
                    "updated_parsed"
                )
                if not parsed_date:
                    undated_count += 1
                    continue
                pub_date = datetime(*parsed_date[:6], tzinfo=timezone.utc)
                if pub_date < window_start:
                    continue

                link = entry.get("link", "")
                entry_key = ""
                if input_data.run_continuously:
                    # The entry id is the primary key and the link the fallback,
                    # so distinct ids sharing a link are both emitted and an entry
                    # with an id but no link is not repeated on every poll.
                    entry_key = entry.get("id") or link
                    if entry_key and entry_key in emitted_keys:
                        continue

                rss_entry = RSSEntry(
                    title=entry.get("title", ""),
                    link=link,
                    description=entry.get("summary", ""),
                    pub_date=pub_date,
                    author=entry.get("author", ""),
                    categories=[
                        tag["term"] for tag in entry.get("tags", []) if tag.get("term")
                    ],
                )
                if entry_key:
                    emitted_keys.add(entry_key)
                all_entries.append(rss_entry)
                yield "entry", rss_entry

            if undated_count:
                logging.warning(
                    f"Skipped {undated_count} RSS feed entries without a date"
                )

            yield "entries", all_entries
            if not input_data.run_continuously:
                break

            if not await _wait_for_next_poll(deadline, input_data.polling_rate):
                break


async def _wait_for_next_poll(deadline: float, polling_rate: int) -> bool:
    """Wait before the next poll, never past the run's deadline.

    Returns False when the run has no time left. The wait after a poll and the
    wait after a failed poll both go through here, so a polling rate longer
    than the time left cannot carry the run past max_duration_seconds.
    """
    remaining_seconds = deadline - monotonic()
    if remaining_seconds <= 0:
        return False
    await sleep(min(max(polling_rate, 1), remaining_seconds))
    return True


def _unreadable(url: str, e: Exception, why: str) -> ValueError:
    """The error to raise for a feed that can't be read, once *e* is logged."""
    # Both are the feed server's to fill, so they go in as reprs:
    # plain-text logs take a line break in either as a new line.
    logging.warning(f"Failed to parse RSS feed from {url!r}: {e!r}")
    return ValueError(f"Could not read the feed: {why}")


def _why_not_loaded(e: Exception) -> str:
    """The reason for the user and for Otto. It leaves out what only the log may
    say: the response body an HTTP error quotes, which the feed's server wrote,
    and whether a host was refused or never found, which can be internal."""
    match e:
        case ResponseTooLargeError():
            return f"it is larger than {MAX_FEED_SIZE // 1024**2} MB"
        case HTTPClientError() | HTTPServerError():
            return f"its server answered with HTTP {e.status_code}"
        case ValueError():
            return "its address could not be found or is not allowed"
        case _:
            return "its server could not be reached"
