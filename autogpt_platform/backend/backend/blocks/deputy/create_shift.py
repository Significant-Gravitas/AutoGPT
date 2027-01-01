"""Add a draft shift to a Deputy schedule."""

from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel

from backend.blocks._person import PersonUse
from backend.sdk import (
    Block,
    BlockCategory,
    BlockEffect,
    BlockOutput,
    BlockSchemaInput,
    BlockSchemaOutput,
    SchemaField,
)

from ._api import DeputyAPI, DeputyError, refused
from ._config import (
    TEST_CREDENTIALS,
    TEST_CREDENTIALS_INPUT,
    DeputyCredentials,
    DeputyCredentialsInput,
    deputy_credentials_field,
)
from ._lookups import (
    Area,
    Employee,
    Location,
    find_area,
    find_employee,
    location_zone,
    parse_zone,
)
from ._records import V2Record
from ._shifts import TEST_SHIFT, Shift


class CreatedShift(BaseModel):
    shift: Shift
    warning: str = ""


class DeputyCreateShiftBlock(Block):
    """Put a shift on the schedule without telling staff yet."""

    person_use = PersonUse.CANT_TELL

    class Input(BlockSchemaInput):
        credentials: DeputyCredentialsInput = deputy_credentials_field()
        area: str = SchemaField(
            description="Name or ID of the area, from List Deputy Locations"
        )
        location: str = SchemaField(
            default="",
            description=(
                "Location name or ID. Only needed when several locations have an "
                "area with this name"
            ),
            advanced=False,
        )
        day: date = SchemaField(description="The day the shift starts")
        start_time: time = SchemaField(
            description="Start time at the location, such as 09:00"
        )
        end_time: time = SchemaField(
            description=(
                "End time at the location. One earlier than the start means the "
                "next day"
            )
        )
        employee: str = SchemaField(
            default="",
            description=(
                "Name or ID of who works it. Left out, it is an open shift that "
                "staff can claim once it is published"
            ),
            advanced=False,
        )
        meal_break_minutes: int = SchemaField(
            default=0, ge=0, le=480, description="Length of the meal break, if any"
        )
        note: str = SchemaField(
            default="", description="A note staff see on the shift", max_length=1000
        )
        time_zone: str = SchemaField(
            default="",
            description=(
                "Such as America/Chicago. Left out, the location's own time zone "
                "in Deputy is used"
            ),
            advanced=False,
        )

    class Output(BlockSchemaOutput):
        shift_id: int = SchemaField(
            description="Pass to Publish Deputy Shifts when it is ready"
        )
        shift: Shift = SchemaField(description="The shift as Deputy saved it")
        warning: str = SchemaField(
            description="Deputy's warning about the shift, when it has one"
        )

    def __init__(self):
        super().__init__(
            id="99163d49-0539-4a08-91bb-13a0e8b77f24",
            description=(
                "Add a shift to a Deputy schedule as an unpublished draft. Staff "
                "are not told until it is published. Deputy's own checks, such "
                "as leave and unavailability, are never overridden."
            ),
            categories={BlockCategory.PRODUCTIVITY},
            input_schema=DeputyCreateShiftBlock.Input,
            output_schema=DeputyCreateShiftBlock.Output,
            test_credentials=TEST_CREDENTIALS,
            test_input={
                "credentials": TEST_CREDENTIALS_INPUT,
                "area": "Kitchen",
                "day": "2026-11-16",
                "start_time": "09:00",
                "end_time": "17:00",
                "employee": "Linda Park",
                "meal_break_minutes": 30,
            },
            test_output=[("shift_id", TEST_SHIFT.id), ("shift", TEST_SHIFT)],
            test_mock={"create_shift": lambda *args: CreatedShift(shift=TEST_SHIFT)},
            effect=BlockEffect.EXTERNAL_JUDGED,
            display_name="Create Deputy Shift",
        )

    @staticmethod
    async def create_shift(
        credentials: DeputyCredentials, input_data: Input
    ) -> CreatedShift:
        api = DeputyAPI(credentials)
        area, location = await find_area(api, input_data.area, input_data.location)
        employee = None
        if input_data.employee.strip():
            employee = await find_employee(api, input_data.employee)
            if not employee.active:
                raise ValueError(f"{employee.name} is archived in Deputy.")
        if input_data.time_zone.strip():
            zone = parse_zone(input_data.time_zone)
        else:
            zone = await location_zone(api, location)
        start, end = _hours(input_data, zone)
        body = _new_shift(input_data, area, employee, start, end)
        reply = await api.write(_CreateReply, "/management/v2/shifts", body)
        if not reply.success:
            raise DeputyError(refused("the shift was not saved"), 400)
        return CreatedShift(
            shift=reply.data.shift(area, location, employee),
            warning=reply.data.warning,
        )

    async def run(
        self, input_data: Input, *, credentials: DeputyCredentials, **kwargs
    ) -> BlockOutput:
        created = await self.create_shift(credentials, input_data)
        yield "shift_id", created.shift.id
        yield "shift", created.shift
        if created.warning:
            yield "warning", created.warning


def _hours(
    input_data: DeputyCreateShiftBlock.Input, zone: ZoneInfo
) -> tuple[datetime, datetime]:
    first, last = input_data.start_time, input_data.end_time
    if first.tzinfo or last.tzinfo:
        raise ValueError(
            "Give the times as the clock reads at the location, such as 09:00, "
            "without a UTC offset."
        )
    if first == last:
        raise ValueError("The shift starts and ends at the same time.")
    end_day = input_data.day + timedelta(days=1 if last < first else 0)
    start = _at(input_data.day, first, zone)
    end = _at(end_day, last, zone)
    if timedelta(minutes=input_data.meal_break_minutes) >= _length(start, end):
        raise ValueError("The meal break is as long as the shift or longer.")
    return start, end


def _length(start: datetime, end: datetime) -> timedelta:
    # Two times in one zone subtract as clock readings, which is an hour off
    # across a clock change.
    return end.astimezone(timezone.utc) - start.astimezone(timezone.utc)


def _at(day: date, clock: time, zone: ZoneInfo) -> datetime:
    moment = datetime.combine(day, clock, zone)
    real = moment.astimezone(timezone.utc).astimezone(zone)
    if real.replace(tzinfo=None) != moment.replace(tzinfo=None):
        raise ValueError(
            f"There is no {clock:%H:%M} on {day} in {zone.key}: the clocks go "
            "forward then."
        )
    return moment


def _new_shift(
    input_data: DeputyCreateShiftBlock.Input,
    area: Area,
    employee: Employee | None,
    start: datetime,
    end: datetime,
) -> dict[str, Any]:
    """https://developer.deputy.com/reference/scheduleshiftv2controller_create

    Without `override`, Deputy applies its checks on leave and availability."""
    shift: dict[str, Any] = {
        "start": start.isoformat(),
        "end": end.isoformat(),
        "area": area.id,
        "employee": employee.id if employee else 0,
        "isOpen": employee is None,
        "isPublished": False,
    }
    if note := input_data.note.strip():
        shift["note"] = note
    if minutes := input_data.meal_break_minutes:
        shift["mealbreakSlots"] = [
            {
                "slotType": "BREAK",
                "type": "MEAL_BREAK",
                # A length in seconds, with no set time to take it.
                "state": "DURATION_ONLY",
                "start": 0,
                "end": minutes * 60,
            }
        ]
    return {"shift": shift}


class _SavedShift(V2Record):
    id: int
    start: str
    end: str
    duration: float = 0
    employee: int = 0
    note: str = ""
    warning: str = ""
    is_open: bool = False
    is_published: bool = False

    def shift(self, area: Area, location: Location, employee: Employee | None) -> Shift:
        return Shift(
            id=self.id,
            date=self.start[:10],
            start=self.start,
            end=self.end,
            hours=self.duration,
            employee_id=self.employee or None,
            employee=employee.name if employee else "",
            open=self.is_open,
            published=self.is_published,
            area_id=area.id,
            area=area.name,
            location_id=location.id,
            location=location.name,
            note=self.note,
        )


class _CreateReply(V2Record):
    success: bool = True
    data: _SavedShift
