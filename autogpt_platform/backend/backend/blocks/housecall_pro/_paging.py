"""Paging through Housecall Pro's lists, and the inputs and outputs they share.

Every list counts its pages from 1 and says how many there are.
"""

from datetime import date
from typing import Generic, Literal, TypeVar

from pydantic import BaseModel, Field, model_validator

from backend.sdk import BlockOutput, BlockSchemaInput, BlockSchemaOutput, SchemaField

from ._api import HousecallProAPI, Params
from ._config import HousecallProCredentialsInput, housecall_pro_credentials_field
from ._dates import check_range, company_zone, day_range

# The docs name no largest page.
MAX_PAGE_SIZE = 100

Row = TypeVar("Row")

WorkStatus = Literal["unscheduled", "scheduled", "in_progress", "completed", "canceled"]


class Listing(BaseModel):
    """What every list reply carries beside its records."""

    total_pages: int
    total_items: int


class Page(BaseModel, Generic[Row]):
    rows: list[Row] = Field(default_factory=list)
    total: int = 0
    next_page: int | None = None


def page_of(rows: list[Row], listing: Listing, page: int) -> Page[Row]:
    more = page < listing.total_pages
    return Page(
        rows=rows, total=listing.total_items, next_page=page + 1 if more else None
    )


class ListInput(BlockSchemaInput):
    credentials: HousecallProCredentialsInput = housecall_pro_credentials_field()
    page_size: int = SchemaField(
        default=50, ge=1, le=MAX_PAGE_SIZE, description="How many to return at once"
    )
    page: int = SchemaField(
        default=1,
        ge=1,
        description=(
            "next_page from the last run, for the next page. Keep the other "
            "inputs the same"
        ),
    )

    def paging(self) -> Params:
        # A fixed order keeps records from moving between pages.
        return {
            "page": str(self.page),
            "page_size": str(self.page_size),
            "sort_by": "created_at",
            "sort_direction": "desc",
        }


class ListOutput(BlockSchemaOutput):
    total_count: int = SchemaField(
        description="How many match in all, counting the ones on other pages"
    )
    has_more: bool = SchemaField(
        description="True when there are more pages after this one"
    )
    next_page: int = SchemaField(
        description="Pass as page for the next page; left out on the last page"
    )


async def paging_outputs(page: Page[Row]) -> BlockOutput:
    yield "total_count", page.total
    yield "has_more", page.next_page is not None
    if page.next_page is not None:
        yield "next_page", page.next_page


class ScheduledListInput(ListInput):
    """The filters that jobs and estimates share."""

    start_date: date | None = SchemaField(
        default=None,
        description=(
            "First day, on the company's calendar. With a day given, only ones "
            "scheduled to start in the period are listed"
        ),
        advanced=False,
    )
    end_date: date | None = SchemaField(
        default=None,
        description="Last day, all of it included",
        advanced=False,
    )
    customer_id: str = SchemaField(
        default="",
        description="Only this customer's, by ID from Find Housecall Pro Customers",
        advanced=False,
    )
    status: list[WorkStatus] = SchemaField(
        default_factory=list,
        description=(
            "Only these statuses; empty for all of them. The results name some "
            "of them differently: needs scheduling is unscheduled, and complete "
            "rated or unrated is completed"
        ),
        advanced=False,
    )

    @model_validator(mode="after")
    def _days_in_order(self):
        check_range(self.start_date, self.end_date)
        return self

    async def filters(self, api: HousecallProAPI) -> Params:
        params = self.paging()
        if customer_id := self.customer_id.strip():
            params["customer_id"] = customer_id
        if self.status:
            params["work_status[]"] = list(self.status)
        if self.start_date or self.end_date:
            zone = await company_zone(api)
            params |= day_range("scheduled_start", self.start_date, self.end_date, zone)
        return params
