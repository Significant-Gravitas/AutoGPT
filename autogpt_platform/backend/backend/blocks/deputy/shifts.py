"""List a Deputy account's shifts for some days."""

from collections.abc import Callable
from datetime import date
from typing import Literal

from backend.blocks._person import PersonUse
from backend.sdk import Block, BlockCategory, BlockEffect, BlockOutput, SchemaField

from ._api import DeputyAPI
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, DeputyCredentials
from ._lookups import employee_field, location_field, work_filters
from ._paging import (
    ListInput,
    ListOutput,
    Page,
    end_date_field,
    last_day,
    paging_outputs,
    read_page,
    start_date_field,
)
from ._shifts import TEST_SHIFT, Shift, query_shifts


class DeputyListShiftsBlock(Block):
    """Who is working when, and which shifts still need someone."""

    person_use = PersonUse.CANT_TELL

    class Input(ListInput):
        start_date: date = start_date_field()
        end_date: date | None = end_date_field()
        location: str = location_field()
        employee: str = employee_field()
        filled: Literal["any", "open", "assigned"] = SchemaField(
            default="any",
            description=(
                "open: only shifts staff can claim. assigned: only shifts "
                "someone has"
            ),
            advanced=False,
        )
        published: Literal["any", "published", "draft"] = SchemaField(
            default="any",
            description="draft: only shifts staff can't see yet",
            advanced=False,
        )

    class Output(ListOutput):
        shifts: list[Shift] = SchemaField(description="Earliest start first")

    def __init__(self):
        super().__init__(
            id="b01313f0-5f9a-40c0-b03e-50ace5d72f6c",
            description=(
                "List the shifts in Deputy that start on some days, open and "
                "draft ones included, by location or person. Shows only what "
                "the connected person may see in Deputy."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=DeputyListShiftsBlock.Input,
            output_schema=DeputyListShiftsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "start_date": "2026-11-16",
                "end_date": "2026-11-22",
            },
            test_output=[("shifts", [TEST_SHIFT]), ("has_more", False)],
            test_mock={"list_shifts": lambda *args: Page(rows=[TEST_SHIFT])},
            effect=BlockEffect.READ,
            display_name="List Deputy Shifts",
        )

    @staticmethod
    async def list_shifts(
        credentials: DeputyCredentials, input_data: Input
    ) -> Page[Shift]:
        until = last_day(input_data.start_date, input_data.end_date)
        api = DeputyAPI(credentials)
        filters = await work_filters(api, input_data.location, input_data.employee)
        if filters is None:
            return Page()
        # Date is the shift's own day at its location, whatever the time zone.
        where = [
            ("Date", "ge", input_data.start_date.isoformat()),
            ("Date", "le", until.isoformat()),
            *filters,
        ]
        return await read_page(
            lambda start: query_shifts(api, where, start),
            input_data.limit,
            input_data.offset,
            _wanted(input_data.filled, input_data.published),
        )

    async def run(
        self, input_data: Input, *, credentials: DeputyCredentials, **kwargs
    ) -> BlockOutput:
        page = await self.list_shifts(credentials, input_data)
        yield "shifts", page.rows
        async for output in paging_outputs(page):
            yield output


def _wanted(filled: str, published: str) -> Callable[[Shift], bool]:
    def keep(shift: Shift) -> bool:
        if filled == "open" and not shift.open:
            return False
        if filled == "assigned" and shift.employee_id is None:
            return False
        return published == "any" or shift.published == (published == "published")

    return keep
