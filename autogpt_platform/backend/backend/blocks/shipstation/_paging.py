"""Paging through ShipStation's lists, and the inputs and outputs lists share.

https://docs.shipstation.com/list-shipments#pagination-limits
"""

from datetime import date
from zoneinfo import ZoneInfo

from backend.sdk import (
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    CredentialsMetaInput,
    SchemaField,
)

from ._api import Params
from ._config import shipstation_credentials_field
from ._dates import first_moment, last_moment, parse_zone
from ._records import PageReply

MAX_PAGE_SIZE = 500


class ListInput(BlockSchemaInput):
    credentials: CredentialsMetaInput = shipstation_credentials_field()
    page_size: int = SchemaField(
        default=50, ge=1, le=MAX_PAGE_SIZE, description="How many to return at once"
    )


class PageInput(ListInput):
    page: int = SchemaField(
        default=1,
        ge=1,
        description="next_page from the last run. Keep the other inputs the same",
    )

    def paging(self) -> Params:
        return {"page": str(self.page), "page_size": str(self.page_size)}


class PeriodInput(PageInput):
    start_date: date | None = SchemaField(
        advanced=False,
        default=None,
        description="First day to include. Empty means from the start",
    )
    end_date: date | None = SchemaField(
        advanced=False,
        default=None,
        description="Last day to include, all of it. Empty means up to now",
    )
    time_zone: str = SchemaField(
        advanced=False,
        default="",
        description=(
            "The shop's time zone, e.g. America/Chicago. Needed with a date, since "
            "ShipStation doesn't say where the shop is"
        ),
    )

    def zone(self) -> ZoneInfo:
        if self.time_zone.strip():
            return parse_zone(self.time_zone)
        if self.start_date or self.end_date:
            raise ValueError(
                "Give the shop's time_zone, e.g. America/Chicago, so the days start "
                "and end when the shop's do."
            )
        return ZoneInfo("UTC")

    def period(self, start_name: str, end_name: str) -> Params:
        zone = self.zone()
        if self.start_date and self.end_date and self.end_date < self.start_date:
            raise ValueError("The end date is before the start date.")
        params: Params = {}
        try:
            if self.start_date:
                params[start_name] = first_moment(self.start_date, zone)
            if self.end_date:
                params[end_name] = last_moment(self.end_date, zone)
        except OverflowError:
            raise ValueError(
                "A date is too far away. Leave it empty for no limit."
            ) from None
        return params


class ListOutput(BlockSchemaOutput):
    total: int = SchemaField(
        description="How many match in all, this page and the others together"
    )
    has_more: bool = SchemaField(description="True when there are more pages")


class PageOutput(ListOutput):
    next_page: int = SchemaField(
        description="Pass as page for the next one; left out on the last page"
    )


async def paging_outputs(reply: PageReply) -> BlockOutput:
    has_more = reply.page < reply.pages
    yield "total", reply.total
    yield "has_more", has_more
    if has_more:
        yield "next_page", reply.page + 1
