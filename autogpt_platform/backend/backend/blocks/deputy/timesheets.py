"""List the hours people worked, from Deputy's timesheets."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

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
from ._records import WorkRecord

Approval = Literal["in_progress", "awaiting_approval", "approved"]


class Timesheet(BaseModel):
    id: int
    date: str = Field(description="The day it starts, at the location")
    start: str = Field(description="With the location's UTC offset")
    end: str = Field(description="Empty while the person is still working")
    hours: float | None = Field(
        description="Hours Deputy counts for pay; None while still working"
    )
    approval: Approval = Field(description="Whether a manager approved the hours")
    approved_for_payroll: bool
    is_leave: bool = Field(description="True for time off, not time worked")
    employee_id: int
    employee: str
    area_id: int
    area: str
    location_id: int | None
    location: str
    shift_id: int | None = Field(description="The scheduled shift, if there was one")


TEST_TIMESHEET = Timesheet(
    id=57,
    date="2026-11-09",
    start="2026-11-09T09:02:00-06:00",
    end="2026-11-09T17:00:00-06:00",
    hours=7.47,
    approval="awaiting_approval",
    approved_for_payroll=False,
    is_leave=False,
    employee_id=2,
    employee="Linda Park",
    area_id=1,
    area="Kitchen",
    location_id=1,
    location="Main Street",
    shift_id=714,
)


class DeputyListTimesheetsBlock(Block):
    """What people worked, and what still needs a manager's approval."""

    person_use = PersonUse.CANT_TELL

    class Input(ListInput):
        start_date: date = start_date_field()
        end_date: date | None = end_date_field()
        location: str = location_field()
        employee: str = employee_field()
        approval: Literal["any", "in_progress", "awaiting_approval", "approved"] = (
            SchemaField(
                default="any",
                description="Only timesheets at this stage",
                advanced=False,
            )
        )

    class Output(ListOutput):
        timesheets: list[Timesheet] = SchemaField(description="Earliest start first")

    def __init__(self):
        super().__init__(
            id="ec32f032-eec0-4389-ad5e-5b0a5bf47aec",
            description=(
                "List the timesheets in Deputy that start on some days, with "
                "hours and whether they are approved, by location or person. "
                "Leaves out discarded ones and all pay amounts. Shows only what "
                "the connected person may see in Deputy."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=DeputyListTimesheetsBlock.Input,
            output_schema=DeputyListTimesheetsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "start_date": "2026-11-09",
                "end_date": "2026-11-15",
            },
            test_output=[("timesheets", [TEST_TIMESHEET]), ("has_more", False)],
            test_mock={"list_timesheets": lambda *args: Page(rows=[TEST_TIMESHEET])},
            effect=BlockEffect.READ,
            display_name="List Deputy Timesheets",
        )

    @staticmethod
    async def list_timesheets(
        credentials: DeputyCredentials, input_data: Input
    ) -> Page[Timesheet]:
        until = last_day(input_data.start_date, input_data.end_date)
        api = DeputyAPI(credentials)
        filters = await work_filters(api, input_data.location, input_data.employee)
        if filters is None:
            return Page()
        # Date is the timesheet's own day at its location.
        where = [
            ("Date", "ge", input_data.start_date.isoformat()),
            ("Date", "le", until.isoformat()),
            *filters,
        ]
        page = await read_page(
            lambda start: api.query(
                _TimesheetRecord, "Timesheet", where, ["StartTime", "Id"], start=start
            ),
            input_data.limit,
            input_data.offset,
            lambda record: not record.discarded
            and input_data.approval in ("any", record.approval),
        )
        return Page(
            rows=[record.timesheet() for record in page.rows],
            next_offset=page.next_offset,
        )

    async def run(
        self, input_data: Input, *, credentials: DeputyCredentials, **kwargs
    ) -> BlockOutput:
        page = await self.list_timesheets(credentials, input_data)
        yield "timesheets", page.rows
        async for output in paging_outputs(page):
            yield output


class _TimesheetRecord(WorkRecord):
    time_approved: bool = False
    pay_rule_approved: bool = False
    is_in_progress: bool = False
    is_leave: bool = False
    discarded: bool = False
    roster: int = 0

    @property
    def approval(self) -> Approval:
        if self.is_in_progress:
            return "in_progress"
        return "approved" if self.time_approved else "awaiting_approval"

    def timesheet(self) -> Timesheet:
        area = self.related.operational_unit_info
        return Timesheet(
            id=self.id,
            date=self.day,
            start=self.start,
            end="" if self.is_in_progress else self.end,
            hours=None if self.is_in_progress else self.total_time,
            approval=self.approval,
            approved_for_payroll=self.pay_rule_approved,
            is_leave=self.is_leave,
            employee_id=self.employee,
            employee=self.related.employee_info.display_name,
            area_id=self.operational_unit,
            area=area.operational_unit_name,
            location_id=area.company or None,
            location=area.company_name,
            shift_id=self.roster or None,
        )
