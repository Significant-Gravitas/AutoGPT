"""Finding the location, area or person an input names."""

import re
from typing import Protocol, TypeVar
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from backend.sdk import SchemaField

from ._api import Clause, DeputyAPI, DeputyError
from ._paging import read_page
from ._records import DeputyRecord, LocationInfo


class Area(BaseModel):
    id: int = Field(description="Area ID")
    name: str
    active: bool


class Location(BaseModel):
    id: int = Field(description="Location ID")
    name: str
    active: bool
    areas: list[Area] = Field(description="The areas shifts are scheduled in")


class Employee(BaseModel):
    id: int = Field(description="Employee ID")
    name: str = Field(description="The name shown in Deputy")
    active: bool = Field(description="False once archived")
    main_location_id: int | None
    main_location: str


class _Named(Protocol):
    @property
    def id(self) -> int: ...
    @property
    def name(self) -> str: ...
    @property
    def active(self) -> bool: ...


Named = TypeVar("Named", bound=_Named)


def location_field() -> str:
    """Every list block's `location` input."""
    return SchemaField(
        default="",
        description="Location name or ID. Left out, it covers every location",
        advanced=False,
    )


def employee_field() -> str:
    """Every list block's `employee` input."""
    return SchemaField(
        default="",
        description="Employee name or ID. Left out, it covers everyone",
        advanced=False,
    )


async def list_locations(api: DeputyAPI) -> tuple[list[Location], bool]:
    """Every location with its areas, and whether that is all of them."""
    companies = await read_page(
        lambda start: api.query(
            _LocationRecord, "Company", [], ["CompanyName", "Id"], start=start
        )
    )
    units = await read_page(
        lambda start: api.query(
            _AreaRecord,
            "OperationalUnit",
            [],
            ["OperationalUnitName", "Id"],
            start=start,
        )
    )
    areas: dict[int, list[Area]] = {}
    for unit in units.rows:
        areas.setdefault(unit.company, []).append(
            Area(id=unit.id, name=unit.operational_unit_name, active=unit.active)
        )
    locations = [
        Location(
            id=company.id,
            name=company.company_name,
            active=company.active,
            areas=areas.get(company.id, []),
        )
        for company in companies.rows
    ]
    return locations, companies.next_offset is None and units.next_offset is None


async def _every_location(api: DeputyAPI) -> list[Location]:
    """For a lookup, where one that was not read could be the one meant."""
    locations, complete = await list_locations(api)
    if not complete:
        raise ValueError(
            "Deputy has more locations and areas than one run can look through, "
            "so this one can't be told apart for sure."
        )
    return locations


async def find_location(api: DeputyAPI, wanted: str) -> Location:
    locations = await _every_location(api)
    return _pick(locations, wanted, "location")


async def find_area(api: DeputyAPI, area: str, location: str) -> tuple[Area, Location]:
    """The area to schedule in. Areas such as "Kitchen" repeat across
    locations, so a name in several of them needs the location too."""
    places = await _every_location(api)
    if location.strip():
        places = [_pick(places, location, "location")]
    owners = {unit.id: place for place in places for unit in place.areas}
    names = {id: place.name for id, place in owners.items()}
    units = [unit for place in places for unit in place.areas]
    current = [unit for unit in units if owners[unit.id].active]
    # An archived location's area is only looked for to say that it is archived.
    matches = _matches(current, area) or _matches(units, area)
    if len(matches) > 1:
        raise ValueError(
            f"Deputy has several areas called {area.strip()!r}: "
            f"{_listed(matches, names)}. Name the location, or give the area's ID."
        )
    if not matches:
        raise ValueError(
            f"Deputy shows no area {area.strip()!r}. It has: "
            f"{_listed(current, names) or 'none'}."
        )
    unit = matches[0]
    if not unit.active or not owners[unit.id].active:
        raise ValueError(f"{unit.name} at {names[unit.id]} is archived in Deputy.")
    return unit, owners[unit.id]


async def find_employee(api: DeputyAPI, wanted: str) -> Employee:
    wanted = wanted.strip()
    where = name_like(wanted)
    if wanted.isdecimal():
        where = ("Id", "eq", int(wanted))
        wanted = str(int(wanted))
    people = await read_page(lambda start: query_employees(api, [where], start))
    if people.next_offset is not None:
        raise ValueError(
            f"Deputy has more people matching {wanted!r} than one run can look "
            "through. Give the employee's ID instead."
        )
    return _pick(people.rows, wanted, "employee")


def name_like(text: str) -> Clause:
    """Deputy's own `contains` only finds a whole name, so this is a LIKE."""
    escaped = re.sub(r"([\\%_])", r"\\\1", text)
    return ("DisplayName", "lk", f"%{escaped}%")


async def query_employees(
    api: DeputyAPI, where: list[Clause], start: int
) -> list[Employee]:
    records = await api.query(
        _EmployeeRecord,
        "Employee",
        where,
        ["DisplayName", "Id"],
        start=start,
        join=["CompanyObject"],
    )
    return [
        Employee(
            id=record.id,
            name=record.display_name,
            active=record.active,
            main_location_id=record.company or None,
            main_location=record.company_object.company_name,
        )
        for record in records
    ]


async def work_filters(
    api: DeputyAPI, location: str, employee: str
) -> list[Clause] | None:
    """What limits shifts or timesheets to a place and a person. Both carry
    only their area, so a location becomes its areas; None when it has none."""
    where: list[Clause] = []
    if location.strip():
        place = await find_location(api, location)
        if not place.areas:
            return None
        where.append(("OperationalUnit", "in", [area.id for area in place.areas]))
    if employee.strip():
        where.append(("Employee", "eq", (await find_employee(api, employee)).id))
    return where


async def location_zone(api: DeputyAPI, location: Location) -> ZoneInfo:
    try:
        name = (await api.get(_LocationClock, f"/v1/time/{location.id}")).timezone or ""
    except DeputyError as e:
        if e.status_code in (401, 429):
            raise
        name = ""
    try:
        return parse_zone(name)
    except ValueError:
        raise ValueError(
            f"Deputy did not say which time zone {location.name} is in. Put it "
            "in time_zone, for example America/Chicago."
        ) from None


def parse_zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name.strip())
    except (KeyError, ValueError, OSError):
        raise ValueError(
            f"{name.strip()!r} is not a time zone. Use a name such as "
            "America/Chicago or Australia/Sydney."
        ) from None


class _LocationRecord(DeputyRecord):
    id: int
    company_name: str = ""
    active: bool = False


class _AreaRecord(DeputyRecord):
    id: int
    company: int = 0
    operational_unit_name: str = ""
    active: bool = False


class _EmployeeRecord(DeputyRecord):
    id: int
    display_name: str = ""
    active: bool = False
    company: int = 0
    company_object: LocationInfo = Field(default_factory=LocationInfo)


class _LocationClock(BaseModel):
    timezone: str | None = None


def _pick(records: list[Named], wanted: str, kind: str) -> Named:
    matches = _matches(records, wanted)
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise ValueError(
            f"Deputy has several {kind}s called {wanted.strip()!r}: "
            f"{_listed(matches)}. Give the ID instead."
        )
    raise ValueError(
        f"Deputy shows no {kind} {wanted.strip()!r} to the connected person. "
        f"Look it up with List Deputy {kind.capitalize()}s."
    )


def _matches(records: list[Named], wanted: str) -> list[Named]:
    """By ID or exact name; of several with the name, the active ones."""
    wanted = wanted.strip()
    if by_id := [record for record in records if str(record.id) == wanted]:
        return by_id
    name = wanted.casefold()
    named = [record for record in records if record.name.strip().casefold() == name]
    return [record for record in named if record.active] or named


def _listed(records: list[Named], places: dict[int, str] | None = None) -> str:
    names = [
        f"{record.name}{f' at {places[record.id]}' if places else ''} ({record.id})"
        for record in records[:_MOST_LISTED]
    ]
    more = len(records) - len(names)
    return ", ".join(names) + (f" and {more} more" if more else "")


_MOST_LISTED = 20
