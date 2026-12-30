"""Paging through Clover's lists, which come newest first.

https://docs.clover.com/dev/docs/paginating-elements
"""

from collections.abc import Awaitable, Callable, Iterator
from typing import Generic, TypeVar

from pydantic import BaseModel, Field, field_validator

from backend.sdk import BlockOutput, BlockSchemaInput, BlockSchemaOutput, SchemaField

from ._api import StoredRecord
from ._config import CloverCredentialsInput, clover_credentials_field

MAX_PAGE_SIZE = 100
# Clover can't filter by most of what people ask for, so those lists are read
# page by page and filtered here; a run looks through at most this many pages.
MAX_SCAN_PAGES = 20

T = TypeVar("T")
Stored = TypeVar("Stored", bound=StoredRecord)
# Takes the offset and the most records to return.
Fetch = Callable[[int, int], Awaitable[list[T]]]


class Page(BaseModel, Generic[T]):
    records: list[T] = Field(default_factory=list)
    # Where the next page starts; None on the last one.
    next_offset: int | None = None


class PageInput(BlockSchemaInput):
    credentials: CloverCredentialsInput = clover_credentials_field()
    page_size: int = SchemaField(
        default=50,
        ge=1,
        le=MAX_PAGE_SIZE,
        description="About how many to return at once",
    )
    cursor: str = SchemaField(
        default="",
        description=(
            "next_cursor from the last run, for the next page. Keep the other "
            "inputs the same"
        ),
        advanced=True,
    )


class OffsetPageInput(PageInput):
    @field_validator("cursor")
    @classmethod
    def _is_an_offset(cls, value: str) -> str:
        if value.strip() and not (value.strip().isascii() and value.strip().isdigit()):
            raise ValueError("Use next_cursor from the last run, or leave it empty.")
        return value.strip()

    @property
    def offset(self) -> int:
        return int(self.cursor or 0)


class PageOutput(BlockSchemaOutput):
    has_more: bool = SchemaField(
        description="True when there may be more to look through, even if this "
        "page is empty"
    )
    next_cursor: str = SchemaField(
        description="Pass as cursor for the next page; left out on the last page",
        default="",
    )


async def scan(
    fetch: Fetch[T],
    page_size: int,
    offset: int,
    keep: Callable[[T], bool] | None,
    batch_size: int,
) -> Page[T]:
    """One page, or, with a filter, as many as it takes to find page_size
    matches. A batch's matches are never cut short, since the next offset would
    skip the rest."""
    if keep is None:
        # One extra tells whether anything is left.
        records = await fetch(offset, page_size + 1)
        more = len(records) > page_size
        return Page(
            records=records[:page_size],
            next_offset=offset + page_size if more else None,
        )
    found: list[T] = []
    for _ in range(MAX_SCAN_PAGES):
        batch = await fetch(offset, batch_size)
        if not batch:
            return Page(records=found)
        offset += len(batch)
        found += filter(keep, batch)
        if len(found) >= page_size:
            break
    return Page(records=found, next_offset=offset)


async def every(
    fetch: Fetch[Stored], batch_size: int, pages: Iterator[int], too_many: str
) -> list[Stored]:
    """All of a list, or an error when `pages` runs out: part of one would
    mislead. Lists that are given the same `pages` share what is left of it.

    Read until a page is empty, because a short page is not said to be the
    last. A record added meanwhile moves the rest along, so one can come up
    twice."""
    found: dict[str, Stored] = {}
    offset = 0
    for _ in pages:
        batch = await fetch(offset, batch_size)
        if not batch:
            return list(found.values())
        found.update({record.id: record for record in batch})
        offset += len(batch)
    raise ValueError(too_many)


async def paging_outputs(next_cursor: object) -> BlockOutput:
    yield "has_more", next_cursor is not None
    if next_cursor is not None:
        yield "next_cursor", str(next_cursor)
