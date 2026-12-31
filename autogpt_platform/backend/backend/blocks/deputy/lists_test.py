"""The blocks that list shifts, timesheets, leave, people and places."""

from typing import Any

import pytest

from backend.blocks.deputy._api import MAX_RECORDS
from backend.blocks.deputy._fake_deputy_test import (
    AREAS,
    COMPANIES,
    COUNTER,
    EMPLOYEES,
    HARBOUR,
    KITCHEN,
    LEAVE,
    LINDA,
    MAIN_STREET,
    RELATED,
    SHIFTS,
    TIMESHEETS,
    fake_deputy,
    reply,
    run,
    shift,
)
from backend.blocks.deputy._paging import MAX_PAGES
from backend.blocks.deputy.employees import DeputyListEmployeesBlock
from backend.blocks.deputy.leave import DeputyListLeaveRequestsBlock
from backend.blocks.deputy.locations import DeputyListLocationsBlock
from backend.blocks.deputy.shifts import DeputyListShiftsBlock
from backend.blocks.deputy.timesheets import DeputyListTimesheetsBlock
from backend.util.exceptions import BlockError

WEEK = {"start_date": "2026-11-16", "end_date": "2026-11-22"}
OPEN_SHIFT = shift(
    715,
    Employee=0,
    Open=True,
    _DPMetaData={**RELATED, "EmployeeInfo": []},
)


def timesheet(id: int = 57, **fields: Any) -> dict[str, Any]:
    return {
        **shift(id),
        "TimeApproved": False,
        "PayRuleApproved": False,
        "IsInProgress": False,
        "IsLeave": False,
        "Discarded": None,
        "Roster": 714,
        **fields,
    }


def leave(id: int = 12, **fields: Any) -> dict[str, Any]:
    return {
        "Id": id,
        "Employee": 2,
        "Company": 1,
        "DateStart": "2026-11-18T00:00:00-06:00",
        "DateEnd": "2026-11-20T23:59:59-06:00",
        "AllDay": True,
        "TotalHours": None,
        "Status": 0,
        "Comment": "Surgery",
        "EmployeeObject": LINDA,
        "CompanyObject": MAIN_STREET,
        **fields,
    }


@pytest.fixture
def deputy():
    with fake_deputy() as fake:
        fake.on(SHIFTS, [shift(), OPEN_SHIFT])
        fake.on(TIMESHEETS, [timesheet()])
        fake.on(LEAVE, [leave()])
        yield fake


async def list_shifts(**inputs: Any) -> dict[str, Any]:
    return await run(DeputyListShiftsBlock(), **{**WEEK, **inputs})


async def list_timesheets(**inputs: Any) -> dict[str, Any]:
    return await run(DeputyListTimesheetsBlock(), **{**WEEK, **inputs})


async def list_leave(**inputs: Any) -> dict[str, Any]:
    return await run(DeputyListLeaveRequestsBlock(), **{**WEEK, **inputs})


def ids(records: list[dict[str, Any]]) -> list[int]:
    return [record["id"] for record in records]


async def test_a_shift_shows_who_where_and_when_but_not_its_cost(deputy):
    outputs = await list_shifts()

    assert outputs["shifts"][0] == {
        "id": 714,
        "date": "2026-11-16",
        "start": "2026-11-16T09:00:00-06:00",
        "end": "2026-11-16T17:00:00-06:00",
        "hours": 7.5,
        "employee_id": 2,
        "employee": "Linda Park",
        "open": False,
        "published": False,
        "area_id": 11,
        "area": "Kitchen",
        "location_id": 1,
        "location": "Main Street",
        "note": "",
    }
    assert outputs["has_more"] is False
    assert "next_offset" not in outputs


async def test_an_open_shift_has_no_employee(deputy):
    outputs = await list_shifts()

    open_shift = outputs["shifts"][1]
    assert (open_shift["open"], open_shift["employee_id"], open_shift["employee"]) == (
        True,
        None,
        "",
    )


async def test_the_days_are_each_locations_own_and_include_the_last(deputy):
    await list_shifts()

    assert deputy.searched(SHIFTS) == [
        ("Date", "ge", "2026-11-16"),
        ("Date", "le", "2026-11-22"),
    ]
    (call,) = deputy.sent(SHIFTS)
    assert list(call["json"]["sort"].items()) == [("StartTime", "asc"), ("Id", "asc")]


async def test_a_start_date_alone_covers_that_day(deputy):
    await list_shifts(end_date=None)

    assert deputy.searched(SHIFTS) == [
        ("Date", "ge", "2026-11-16"),
        ("Date", "le", "2026-11-16"),
    ]


@pytest.mark.parametrize("block", [list_shifts, list_timesheets, list_leave])
async def test_an_end_before_the_start_is_refused(deputy, block):
    with pytest.raises(BlockError, match="end date is before"):
        await block(end_date="2026-11-15")

    assert deputy.calls == []


@pytest.mark.parametrize("location", ["main street ", "1"])
@pytest.mark.parametrize(
    "block, route", [(list_shifts, SHIFTS), (list_timesheets, TIMESHEETS)]
)
async def test_a_location_is_searched_by_its_areas(deputy, block, route, location):
    await block(location=location)

    assert deputy.searched(route)[2:] == [("OperationalUnit", "in", [12, 11])]


async def test_a_location_without_areas_has_no_shifts(deputy):
    deputy.on(AREAS, [])

    outputs = await list_shifts(location="Harbour")

    assert (outputs["shifts"], outputs["has_more"]) == ([], False)
    assert deputy.sent(SHIFTS) == []


async def test_an_unknown_location_is_not_an_empty_schedule(deputy):
    with pytest.raises(BlockError, match="no location 'Mall'"):
        await list_shifts(location="Mall")


@pytest.mark.parametrize("block", [list_shifts, list_timesheets])
async def test_a_location_list_too_long_to_read_is_not_an_empty_schedule(deputy, block):
    """Harbour's areas could be among those that were not read."""
    deputy.on(AREAS, [{**KITCHEN, "Id": n} for n in range(1, MAX_RECORDS + 1)])

    with pytest.raises(BlockError, match="more locations and areas"):
        await block(location="Harbour")

    assert deputy.sent(SHIFTS) + deputy.sent(TIMESHEETS) == []


async def test_a_person_is_found_by_exact_name(deputy):
    deputy.on(EMPLOYEES, [LINDA, {**LINDA, "Id": 3, "DisplayName": "Linda Parker"}])

    await list_shifts(employee="linda park")

    assert deputy.searched(EMPLOYEES) == [("DisplayName", "lk", "%linda park%")]
    assert deputy.searched(SHIFTS)[2:] == [("Employee", "eq", 2)]


async def test_too_many_people_with_a_name_asks_for_the_id(deputy):
    """The one meant, or a second one, could be among those not read."""
    deputy.on(EMPLOYEES, [{**LINDA, "Id": n} for n in range(1, MAX_RECORDS + 1)])

    with pytest.raises(BlockError, match="employee's ID"):
        await list_shifts(employee="Linda Park")

    assert deputy.sent(SHIFTS) == []


@pytest.mark.parametrize("wanted", [" 2 ", "02"])
async def test_a_person_is_found_by_id(deputy, wanted):
    await list_shifts(employee=wanted)

    assert deputy.searched(EMPLOYEES) == [("Id", "eq", 2)]
    assert deputy.searched(SHIFTS)[2:] == [("Employee", "eq", 2)]


async def test_two_people_with_one_name_are_told_apart_by_id(deputy):
    deputy.on(EMPLOYEES, [LINDA, {**LINDA, "Id": 9}])

    with pytest.raises(BlockError, match=r"Linda Park \(2\), Linda Park \(9\)"):
        await list_shifts(employee="Linda Park")

    assert deputy.sent(SHIFTS) == []


async def test_of_two_people_with_one_name_the_one_still_there_is_meant(deputy):
    deputy.on(EMPLOYEES, [{**LINDA, "Id": 9, "Active": False}, LINDA])

    await list_shifts(employee="Linda Park")

    assert deputy.searched(SHIFTS)[2:] == [("Employee", "eq", 2)]


@pytest.mark.parametrize(
    "inputs, expected",
    [
        ({}, [1, 2, 3]),
        ({"filled": "open"}, [2]),
        ({"filled": "assigned"}, [1, 3]),
        ({"published": "draft"}, [1]),
        ({"published": "published"}, [2, 3]),
        ({"filled": "assigned", "published": "published"}, [3]),
    ],
)
async def test_shifts_are_filtered_by_who_has_them_and_who_sees_them(
    deputy, inputs, expected
):
    deputy.on(
        SHIFTS,
        [
            shift(1),
            shift(2, Employee=None, Open=True, Published=True),
            shift(3, Published=True, Open=None),
        ],
    )

    outputs = await list_shifts(**inputs)

    assert ids(outputs["shifts"]) == expected


async def test_a_full_page_is_followed_by_the_next(deputy):
    first = [shift(id) for id in range(1, MAX_RECORDS + 1)]
    deputy.on(SHIFTS, first, [shift(900)])

    outputs = await list_shifts(limit=1000)

    assert len(outputs["shifts"]) == MAX_RECORDS + 1
    assert outputs["has_more"] is False
    assert [call["json"]["start"] for call in deputy.sent(SHIFTS)] == [0, MAX_RECORDS]


async def test_a_list_cut_short_says_where_to_go_on(deputy):
    # Shift 3 is published, so the next draft is the record at position 3.
    rows = [shift(1), shift(2), shift(3, Published=True), shift(4)]
    deputy.on(SHIFTS, rows)

    outputs = await list_shifts(limit=2, published="draft")

    assert ids(outputs["shifts"]) == [1, 2]
    assert (outputs["has_more"], outputs["next_offset"]) == (True, 3)

    deputy.on(SHIFTS, rows[3:])
    outputs = await list_shifts(limit=2, published="draft", offset=3)

    assert ids(outputs["shifts"]) == [4]
    assert outputs["has_more"] is False
    assert deputy.sent(SHIFTS)[-1]["json"]["start"] == 3


async def test_nothing_more_that_fits_is_the_end_of_the_list(deputy):
    deputy.on(SHIFTS, [shift(1), shift(2, Published=True)])

    outputs = await list_shifts(limit=1, published="draft")

    assert outputs["has_more"] is False


async def test_a_search_that_gives_up_does_not_look_finished(deputy):
    deputy.on(SHIFTS, [shift(id, Published=True) for id in range(MAX_RECORDS)])

    outputs = await list_shifts(published="draft")

    assert outputs["shifts"] == []
    assert (outputs["has_more"], outputs["next_offset"]) == (
        True,
        MAX_PAGES * MAX_RECORDS,
    )


async def test_times_without_a_local_form_are_given_in_utc(deputy):
    deputy.on(SHIFTS, [shift(StartTimeLocalized=None)])

    outputs = await list_shifts()

    assert outputs["shifts"][0]["start"] == "2026-11-16T15:00:00+00:00"


@pytest.mark.parametrize("hours", [b"NaN", b"Infinity"])
async def test_hours_that_are_no_number_are_refused(deputy, hours):
    body = b'[{"Id": 1, "StartTime": 1, "EndTime": 2, "TotalTime": %s}]' % hours
    deputy.on(SHIFTS, reply(body))

    with pytest.raises(BlockError, match="could not be read"):
        await list_shifts()


async def test_a_timesheet_shows_hours_and_approval_but_no_money(deputy):
    outputs = await list_timesheets()

    (sheet,) = outputs["timesheets"]
    assert sheet == {
        "id": 57,
        "date": "2026-11-16",
        "start": "2026-11-16T09:00:00-06:00",
        "end": "2026-11-16T17:00:00-06:00",
        "hours": 7.5,
        "approval": "awaiting_approval",
        "approved_for_payroll": False,
        "is_leave": False,
        "employee_id": 2,
        "employee": "Linda Park",
        "area_id": 11,
        "area": "Kitchen",
        "location_id": 1,
        "location": "Main Street",
        "shift_id": 714,
    }


async def test_someone_still_working_has_no_end_or_hours_yet(deputy):
    running = {"IsInProgress": True, "EndTime": None, "EndTimeLocalized": None}
    deputy.on(TIMESHEETS, [timesheet(TotalTime=0, **running)])

    (sheet,) = (await list_timesheets())["timesheets"]

    assert (sheet["approval"], sheet["end"], sheet["hours"]) == (
        "in_progress",
        "",
        None,
    )


@pytest.mark.parametrize(
    "approval, expected",
    [
        ("any", [1, 2, 3]),
        ("in_progress", [1]),
        ("awaiting_approval", [2]),
        ("approved", [3]),
    ],
)
async def test_timesheets_are_filtered_by_approval_without_discarded_ones(
    deputy, approval, expected
):
    deputy.on(
        TIMESHEETS,
        [
            timesheet(1, IsInProgress=True),
            timesheet(2),
            timesheet(3, TimeApproved=True),
            timesheet(4, Discarded=True),
        ],
    )

    outputs = await list_timesheets(approval=approval)

    assert ids(outputs["timesheets"]) == expected


async def test_leave_that_touches_the_period_is_listed_without_its_reason(deputy):
    outputs = await list_leave()

    assert deputy.searched(LEAVE) == [
        ("DateStart", "le", "2026-11-22"),
        ("DateEnd", "ge", "2026-11-16"),
    ]
    assert outputs["leave_requests"] == [
        {
            "id": 12,
            "employee_id": 2,
            "employee": "Linda Park",
            "first_day": "2026-11-18",
            "last_day": "2026-11-20",
            "all_day": True,
            "hours": None,
            "status": "awaiting_approval",
            "location_id": 1,
            "location": "Main Street",
        }
    ]


async def test_leave_is_searched_by_location_and_person(deputy):
    await list_leave(location="Harbour", employee="Linda Park")

    assert deputy.searched(LEAVE)[2:] == [("Company", "eq", 2), ("Employee", "eq", 2)]


@pytest.mark.parametrize(
    "status, expected, asked",
    [
        ("any", [0, 1, 2, 3, 4, 5, 6, 7], []),
        ("awaiting_approval", [0], [("Status", "in", [0])]),
        ("approved", [1, 4], [("Status", "in", [1, 4])]),
        ("declined", [2], [("Status", "in", [2])]),
        ("cancelled", [3], [("Status", "in", [3])]),
    ],
)
async def test_leave_is_filtered_by_what_was_decided(deputy, status, expected, asked):
    deputy.on(LEAVE, [*(leave(n, Status=n) for n in range(7)), leave(7, Status=None)])

    outputs = await list_leave(status=status)

    assert ids(outputs["leave_requests"]) == expected
    assert deputy.searched(LEAVE)[2:] == asked


async def test_a_leave_status_deputy_never_described_is_not_guessed(deputy):
    deputy.on(LEAVE, [leave(Status=9), leave(Status=None)])

    outputs = await list_leave()

    assert [each["status"] for each in outputs["leave_requests"]] == ["unknown"] * 2


async def test_people_are_listed_without_personal_details(deputy):
    outputs = await run(DeputyListEmployeesBlock())

    assert outputs["employees"] == [
        {
            "id": 2,
            "name": "Linda Park",
            "active": True,
            "main_location_id": 1,
            "main_location": "Main Street",
        }
    ]


async def test_people_are_searched_by_name_and_main_location(deputy):
    await run(DeputyListEmployeesBlock(), name_contains=" lin_100% ", main_location="1")

    assert deputy.searched(EMPLOYEES) == [
        ("DisplayName", "lk", r"%lin\_100\%%"),
        ("Company", "eq", 1),
        ("Active", "eq", True),
    ]


@pytest.mark.parametrize(
    "status, expected, asked",
    [
        ("active", [2], [("Active", "eq", True)]),
        ("archived", [9], [("Active", "eq", False)]),
        ("any", [2, 9], []),
    ],
)
async def test_people_who_left_are_listed_only_when_asked(
    deputy, status, expected, asked
):
    deputy.on(EMPLOYEES, [LINDA, {**LINDA, "Id": 9, "Active": False}])

    outputs = await run(DeputyListEmployeesBlock(), status=status)

    assert ids(outputs["employees"]) == expected
    assert deputy.searched(EMPLOYEES) == asked


async def test_locations_come_with_their_areas(deputy):
    deputy.on(COMPANIES, [HARBOUR, MAIN_STREET, {**HARBOUR, "Id": 3, "Active": False}])
    deputy.on(AREAS, [{**COUNTER, "Active": False}, KITCHEN])

    current = await run(DeputyListLocationsBlock())
    everything = await run(DeputyListLocationsBlock(), include_archived=True)

    kitchen = {"id": 11, "name": "Kitchen", "active": True}
    assert current["locations"] == [
        {"id": 2, "name": "Harbour", "active": True, "areas": []},
        {"id": 1, "name": "Main Street", "active": True, "areas": [kitchen]},
    ]
    assert current["has_more"] is False
    assert ids(everything["locations"]) == [2, 1, 3]
    assert ids(everything["locations"][1]["areas"]) == [12, 11]
