"""Paging through Square's lists.

https://developer.squareup.com/docs/build-basics/common-api-patterns/pagination
"""

from collections.abc import Awaitable, Callable
from typing import Generic, TypeVar

from pydantic import BaseModel, Field

from backend.sdk import BlockOutput, BlockSchemaInput, BlockSchemaOutput, SchemaField

from ._config import SquareCredentialsInput, square_credentials_field

MAX_PAGE_SIZE = 100
# Square can't filter some lists by what people ask for, so those are read page
# by page and filtered here; a run looks through at most this many pages.
MAX_SCAN_PAGES = 20

Record = TypeVar("Record")


class Page(BaseModel, Generic[Record]):
    records: list[Record] = Field(default_factory=list)
    cursor: str = ""


class PageInput(BlockSchemaInput):
    credentials: SquareCredentialsInput = square_credentials_field()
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
            "inputs the same, and use it within five minutes"
        ),
        advanced=True,
    )


class PageOutput(BlockSchemaOutput):
    has_more: bool = SchemaField(
        description="True when there is more to look through, even if this page is empty"
    )
    next_cursor: str = SchemaField(
        description="Pass as cursor for the next page; left out on the last page",
        default="",
    )


async def scan(
    fetch: Callable[[str, int], Awaitable[Page[Record]]],
    page_size: int,
    cursor: str,
    keep: Callable[[Record], bool] | None,
) -> Page[Record]:
    """One page, or, with a filter, as many as it takes to find page_size
    matches. A page's matches are never cut short, since its cursor would skip
    the rest."""
    if keep is None:
        return await fetch(cursor, page_size)
    found: list[Record] = []
    for _ in range(MAX_SCAN_PAGES):
        page = await fetch(cursor, MAX_PAGE_SIZE)
        found += filter(keep, page.records)
        cursor = page.cursor
        if not cursor or len(found) >= page_size:
            break
    return Page(records=found, cursor=cursor)


async def paging_outputs(page: Page[Record]) -> BlockOutput:
    yield "has_more", bool(page.cursor)
    if page.cursor:
        yield "next_cursor", page.cursor
