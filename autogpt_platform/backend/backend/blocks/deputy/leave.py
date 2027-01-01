"""List leave requests in Deputy."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

from backend.blocks._person import PersonUse
from backend.sdk import Block, BlockCategory, BlockEffect, BlockOutput, SchemaField

from ._api import Clause, DeputyAPI
from ._config import TEST_CREDENTIALS, TEST_CREDENTIALS_INPUT, DeputyCredentials
from ._lookups import employee_field, find_employee, find_location, location_field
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
from ._records import DeputyRecord, LocationInfo, PersonInfo

LeaveStatus = Literal[
    "awaiting_approval",
    "approved",
    "declined",
    "cancelled",
    "dates_approved",
    "pay_approved",
    "unknown",
]
# https://developer.deputy.com/docs/leave
_STATUSES: dict[int, LeaveStatus] = {
    0: "awaiting_approval",
    1: "approved",
    2: "declined",
    3: "cancelled",
    4: "dates_approved",
    5: "pay_approved",
}


class LeaveRequest(BaseModel):
    id: int
    employee_id: int
    employee: str
    first_day: str
    last_day: str = Field(description="Included in the leave")
    all_day: bool = Field(description="False when it covers only part of a day")
    hours: float | None = Field(description="None until Deputy has worked it out")
    status: LeaveStatus = Field(
        description=(
            "dates_approved: the time off is approved, its pay is not. "
            "pay_approved: the other way round"
        )
    )
    location_id: int | None
    location: str


TEST_LEAVE = LeaveRequest(
    id=12,
    employee_id=2,
    employee="Linda Park",
    first_day="2026-11-18",
    last_day="2026-11-20",
    all_day=True,
    hours=24,
    status="awaiting_approval",
    location_id=1,
    location="Main Street",
)


class DeputyListLeaveRequestsBlock(Block):
    """Who asked for time off, and what was decided."""

    person_use = PersonUse.CANT_TELL

    class Input(ListInput):
        start_date: date = start_date_field()
        end_date: date | None = end_date_field()
        status: Literal[
            "any", "awaiting_approval", "approved", "declined", "cancelled"
        ] = SchemaField(
            default="any",
            description="approved: also when only the dates are approved",
            advanced=False,
        )
        location: str = location_field()
        employee: str = employee_field()

    class Output(ListOutput):
        leave_requests: list[LeaveRequest] = SchemaField(
            description="Earliest first day first"
        )

    def __init__(self):
        super().__init__(
            id="0ccc7924-c3c4-4363-b289-91cb2f1985dc",
            description=(
                "List the leave requests in Deputy that touch any of some days, "
                "with their dates and status. Leaves out the reason and type of "
                "leave. Shows only what the connected person may see in Deputy."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=DeputyListLeaveRequestsBlock.Input,
            output_schema=DeputyListLeaveRequestsBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "start_date": "2026-11-16",
                "end_date": "2026-11-22",
            },
            test_output=[("leave_requests", [TEST_LEAVE]), ("has_more", False)],
            test_mock={"list_leave": lambda *args: Page(rows=[TEST_LEAVE])},
            effect=BlockEffect.READ,
            display_name="List Deputy Leave Requests",
        )

    @staticmethod
    async def list_leave(
        credentials: DeputyCredentials, input_data: Input
    ) -> Page[LeaveRequest]:
        until = last_day(input_data.start_date, input_data.end_date)
        api = DeputyAPI(credentials)
        where: list[Clause] = [
            ("DateStart", "le", until.isoformat()),
            ("DateEnd", "ge", input_data.start_date.isoformat()),
        ]
        if input_data.location.strip():
            location = await find_location(api, input_data.location)
            where.append(("Company", "eq", location.id))
        if input_data.employee.strip():
            employee = await find_employee(api, input_data.employee)
            where.append(("Employee", "eq", employee.id))
        wanted = _WANTED.get(input_data.status)
        if wanted:
            codes = [code for code, label in _STATUSES.items() if label in wanted]
            where.append(("Status", "in", codes))
        page = await read_page(
            lambda start: api.query(
                _LeaveRecord,
                "Leave",
                where,
                ["DateStart", "Id"],
                start=start,
                join=["EmployeeObject", "CompanyObject"],
            ),
            input_data.limit,
            input_data.offset,
            lambda record: wanted is None or record.label in wanted,
        )
        return Page(
            rows=[record.request() for record in page.rows],
            next_offset=page.next_offset,
        )

    async def run(
        self, input_data: Input, *, credentials: DeputyCredentials, **kwargs
    ) -> BlockOutput:
        page = await self.list_leave(credentials, input_data)
        yield "leave_requests", page.rows
        async for output in paging_outputs(page):
            yield output


_WANTED: dict[str, set[LeaveStatus]] = {
    "awaiting_approval": {"awaiting_approval"},
    "approved": {"approved", "dates_approved"},
    "declined": {"declined"},
    "cancelled": {"cancelled"},
}


class _LeaveRecord(DeputyRecord):
    id: int
    employee: int = 0
    company: int = 0
    date_start: str = ""
    date_end: str = ""
    all_day: bool = False
    total_hours: float | None = None
    # Not 0, which would mean the request is awaiting approval.
    status: int = -1
    employee_object: PersonInfo = Field(default_factory=PersonInfo)
    company_object: LocationInfo = Field(default_factory=LocationInfo)

    @property
    def label(self) -> LeaveStatus:
        return _STATUSES.get(self.status, "unknown")

    def request(self) -> LeaveRequest:
        return LeaveRequest(
            id=self.id,
            employee_id=self.employee,
            employee=self.employee_object.display_name,
            first_day=self.date_start[:10],
            last_day=self.date_end[:10],
            all_day=self.all_day,
            hours=self.total_hours,
            status=self.label,
            location_id=self.company or None,
            location=self.company_object.company_name,
        )
