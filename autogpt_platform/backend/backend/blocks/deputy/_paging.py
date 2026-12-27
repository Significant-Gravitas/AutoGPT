"""Paging through Deputy's records, and the inputs and outputs lists share."""

from collections.abc import Awaitable, Callable
from datetime import date
from typing import Generic, TypeVar

from pydantic import BaseModel, Field

from backend.sdk import BlockOutput, BlockSchemaInput, BlockSchemaOutput, SchemaField

from ._api import MAX_RECORDS
from ._config import DeputyCredentialsInput, deputy_credentials_field

# Some filters are applied here, so a run may read more records than it
# returns; this is where one run stops reading.
MAX_PAGES = 20

Row = TypeVar("Row")


class Page(BaseModel, Generic[Row]):
    rows: list[Row] = Field(default_factory=list)
    next_offset: int | None = None


async def read_page(
    fetch: Callable[[int], Awaitable[list[Row]]],
    limit: int = MAX_PAGES * MAX_RECORDS,
    offset: int = 0,
    keep: Callable[[Row], bool] | None = None,
) -> Page[Row]:
    """Up to `limit` rows that `keep` accepts, from the record at `offset` on.

    `next_offset` is the first record not looked at that could still matter."""
    found: list[Row] = []
    for _ in range(MAX_PAGES):
        rows = await fetch(offset)
        for position, row in enumerate(rows, offset):
            if keep and not keep(row):
                continue
            if len(found) == limit:
                return Page(rows=found, next_offset=position)
            found.append(row)
        offset += len(rows)
        if len(rows) < MAX_RECORDS:
            return Page(rows=found)
    return Page(rows=found, next_offset=offset)


class ListInput(BlockSchemaInput):
    credentials: DeputyCredentialsInput = deputy_credentials_field()
    limit: int = SchemaField(
        default=200, ge=1, le=1000, description="The most to return at once"
    )
    offset: int = SchemaField(
        default=0,
        ge=0,
        description=(
            "next_offset from the last run, for the next page. Keep the other "
            "inputs the same"
        ),
    )


class ListOutput(BlockSchemaOutput):
    has_more: bool = SchemaField(
        description="True when the list was cut short and there may be more"
    )
    next_offset: int = SchemaField(
        description="Pass as offset for the next page; left out on the last page"
    )


async def paging_outputs(page: Page[Row]) -> BlockOutput:
    yield "has_more", page.next_offset is not None
    if page.next_offset is not None:
        yield "next_offset", page.next_offset


def start_date_field() -> date:
    return SchemaField(
        description="First day to include, as the calendar reads at each location"
    )


def end_date_field() -> date | None:
    return SchemaField(
        default=None,
        description="Last day to include. Left out, it covers the first day only",
        advanced=False,
    )


def last_day(start: date, end: date | None) -> date:
    if end and end < start:
        raise ValueError("The end date is before the start date.")
    return end or start
