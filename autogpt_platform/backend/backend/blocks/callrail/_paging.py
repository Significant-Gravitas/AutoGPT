"""Paging through CallRail's lists.

https://apidocs.callrail.com/#offset-pagination
https://apidocs.callrail.com/#relative-pagination
"""

from typing import Generic, TypeVar

from pydantic import BaseModel, Field

from backend.sdk import BlockOutput, BlockSchemaInput, BlockSchemaOutput, SchemaField

from ._api import Params
from ._records import Record

MAX_PAGE_SIZE = 250

T = TypeVar("T")


class Page(BaseModel, Generic[T]):
    records: list[T] = Field(default_factory=list)
    # None on the last page.
    next_page: int | None = None
    # None for a list CallRail doesn't count.
    total: int | None = None


class PageInput(BlockSchemaInput):
    page_size: int = SchemaField(
        default=50,
        ge=1,
        le=MAX_PAGE_SIZE,
        description="About how many to return at once",
    )
    page: int = SchemaField(
        default=1,
        ge=1,
        description="next_page from the last run. Keep the other inputs the same",
        advanced=True,
    )

    def paging(self) -> Params:
        return [("page", str(self.page)), ("per_page", str(self.page_size))]


class PageOutput(BlockSchemaOutput):
    has_more: bool = SchemaField(
        description="True when there is more to look through, even if this page is empty"
    )
    next_page: int = SchemaField(
        description="Pass as page for the next one; left out on the last page"
    )


class CountedPageOutput(PageOutput):
    total: int = SchemaField(
        description="How many match in all, this page and the others together"
    )


class CountedReply(Record):
    page: int
    total_pages: int
    total_records: int

    def with_records(self, records: list[T]) -> Page[T]:
        return Page(
            records=records,
            next_page=self.page + 1 if self.page < self.total_pages else None,
            total=self.total_records,
        )


async def paging_outputs(page: Page[T]) -> BlockOutput:
    if page.total is not None:
        yield "total", page.total
    yield "has_more", page.next_page is not None
    if page.next_page is not None:
        yield "next_page", page.next_page
