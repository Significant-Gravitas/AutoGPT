"""Update hours and info: what each change sends Google, and what it leaves alone."""

import pytest

from backend.blocks.google._business_profile_api import INFO_API, LOCATION_FIELDS
from backend.blocks.google.business_profile_locations import TEST_LOCATION_RAW
from backend.blocks.google.business_profile_updates import (
    GoogleBusinessProfileUpdateHoursBlock,
    GoogleBusinessProfileUpdateInfoBlock,
)
from backend.blocks.google.conftest import FakeGoogle
from backend.util.exceptions import BlockInputError

_URL = f"{INFO_API}/locations/9876543210"
_MONDAY = {
    "openDay": "MONDAY",
    "openTime": {"hours": 9, "minutes": 0},
    "closeDay": "MONDAY",
    "closeTime": {"hours": 17, "minutes": 0},
}
_NEW_YEAR = {"startDate": {"year": 2027, "month": 1, "day": 1}, "closed": True}


@pytest.fixture
def location(fake_google: FakeGoogle) -> FakeGoogle:
    """A location open Mondays 9 to 5 and closed on New Year's Day."""
    fake_google.routes[("GET", _URL)] = [
        {
            "regularHours": {"periods": [_MONDAY]},
            "specialHours": {"specialHourPeriods": [_NEW_YEAR]},
            "phoneNumbers": {
                "primaryPhone": "+1 217-555-0100",
                "additionalPhones": ["+1 217-555-0101"],
            },
            "openInfo": {
                "status": "OPEN",
                "openingDate": {"year": 2019, "month": 5},
                "canReopen": True,
            },
        },
        TEST_LOCATION_RAW,
    ]
    fake_google.routes[("PATCH", _URL)] = {}
    return fake_google


def _patch(fake: FakeGoogle) -> dict:
    [patch] = fake.sent("PATCH", _URL)
    return {"mask": patch["params"]["updateMask"], "body": patch["body"]}


async def test_holiday_hours_leave_the_week_and_other_dates_alone(location, run):
    outputs = await run(
        GoogleBusinessProfileUpdateHoursBlock(),
        location="locations/9876543210",
        special_hours=[{"date": "2026-12-25", "closed": True}],
    )
    assert _patch(location) == {
        "mask": "specialHours",
        "body": {
            "specialHours": {
                "specialHourPeriods": [
                    {
                        "startDate": {"year": 2026, "month": 12, "day": 25},
                        "closed": True,
                    },
                    _NEW_YEAR,
                ]
            }
        },
    }
    reads = location.sent("GET", _URL)
    assert reads[-1]["params"] == {"readMask": LOCATION_FIELDS}
    assert outputs["location"][0].title == "Corner Bakery"


async def test_new_hours_for_one_day_keep_the_others(location, run):
    await run(
        GoogleBusinessProfileUpdateHoursBlock(),
        location="locations/9876543210",
        regular_hours=[{"day": "SATURDAY", "opens": "10am", "closes": "2pm"}],
    )
    saturday = {
        "openDay": "SATURDAY",
        "openTime": {"hours": 10, "minutes": 0},
        "closeDay": "SATURDAY",
        "closeTime": {"hours": 14, "minutes": 0},
    }
    assert _patch(location) == {
        "mask": "regularHours",
        "body": {"regularHours": {"periods": [_MONDAY, saturday]}},
    }


async def test_clearing_the_last_special_date_clears_the_field(location, run):
    await run(
        GoogleBusinessProfileUpdateHoursBlock(),
        location="locations/9876543210",
        remove_special_dates=["2027-01-01"],
    )
    assert _patch(location) == {"mask": "specialHours", "body": {}}


@pytest.mark.parametrize(
    "fields, message",
    [
        ({}, "Give the new regular hours"),
        (
            {"regular_hours": [{"day": "MONDAY", "closed": True}]},
            "leaves no opening hours",
        ),
        (
            {
                "replace_all_regular_hours": True,
                "special_hours": [{"date": "2026-12-25", "closed": True}],
            },
            "give the week's hours",
        ),
    ],
)
async def test_refuses_changes_that_would_go_wrong(location, run, fields, message):
    with pytest.raises(BlockInputError, match=message):
        await run(
            GoogleBusinessProfileUpdateHoursBlock(),
            location="locations/9876543210",
            **fields,
        )
    assert location.sent("PATCH", _URL) == []


async def test_a_new_main_number_keeps_the_extra_ones(location, run):
    await run(
        GoogleBusinessProfileUpdateInfoBlock(),
        location="locations/9876543210",
        primary_phone="+1 217-555-0199",
    )
    assert _patch(location) == {
        "mask": "phoneNumbers",
        "body": {
            "phoneNumbers": {
                "primaryPhone": "+1 217-555-0199",
                "additionalPhones": ["+1 217-555-0101"],
            }
        },
    }


async def test_closing_temporarily_keeps_the_opening_date(location, run):
    await run(
        GoogleBusinessProfileUpdateInfoBlock(),
        location="locations/9876543210",
        open_status="CLOSED_TEMPORARILY",
        description="  Closed for renovation until March.  ",
        website="https://cornerbakery.example/news",
    )
    assert _patch(location) == {
        "mask": "profile,websiteUri,openInfo",
        "body": {
            "profile": {"description": "Closed for renovation until March."},
            "websiteUri": "https://cornerbakery.example/news",
            "openInfo": {
                "status": "CLOSED_TEMPORARILY",
                "openingDate": {"year": 2019, "month": 5},
            },
        },
    }


@pytest.mark.parametrize(
    "fields, message",
    [
        ({}, "Fill in at least one thing"),
        ({"additional_phones": ["1", "2", "3"]}, "at most two extra phone numbers"),
    ],
)
async def test_refuses_info_it_cant_send(location, run, fields, message):
    with pytest.raises(BlockInputError, match=message):
        await run(
            GoogleBusinessProfileUpdateInfoBlock(),
            location="locations/9876543210",
            **fields,
        )
    assert location.sent("PATCH", _URL) == []
