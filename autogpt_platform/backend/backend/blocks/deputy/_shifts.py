"""Shifts, which Deputy's API calls rosters."""

from pydantic import BaseModel, Field

from ._api import Clause, DeputyAPI
from ._records import WorkRecord


class Shift(BaseModel):
    id: int = Field(description="Shift ID, which Publish Deputy Shifts takes")
    date: str = Field(description="The day it starts, at the location")
    start: str = Field(description="With the location's UTC offset")
    end: str
    hours: float = Field(description="Scheduled hours, as Deputy counts them")
    employee_id: int | None = Field(description="None while nobody has the shift")
    employee: str
    open: bool = Field(description="True when staff can claim it")
    published: bool = Field(description="False for a draft staff can't see")
    area_id: int
    area: str
    location_id: int | None
    location: str
    note: str


class ShiftRecord(WorkRecord):
    comment: str = ""
    open: bool = False
    published: bool = False

    def shift(self) -> Shift:
        area = self.related.operational_unit_info
        return Shift(
            id=self.id,
            date=self.day,
            start=self.start,
            end=self.end,
            hours=self.total_time,
            employee_id=self.employee or None,
            employee=self.related.employee_info.display_name,
            open=self.open,
            published=self.published,
            area_id=self.operational_unit,
            area=area.operational_unit_name,
            location_id=area.company or None,
            location=area.company_name,
            note=self.comment,
        )


async def query_shifts(
    api: DeputyAPI, where: list[Clause], start: int = 0
) -> list[Shift]:
    records = await api.query(
        ShiftRecord, "Roster", where, ["StartTime", "Id"], start=start
    )
    return [record.shift() for record in records]


TEST_SHIFT = Shift(
    id=714,
    date="2026-11-16",
    start="2026-11-16T09:00:00-06:00",
    end="2026-11-16T17:00:00-06:00",
    hours=7.5,
    employee_id=2,
    employee="Linda Park",
    open=False,
    published=False,
    area_id=1,
    area="Kitchen",
    location_id=1,
    location="Main Street",
    note="",
)
