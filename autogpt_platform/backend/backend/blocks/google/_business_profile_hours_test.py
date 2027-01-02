"""Opening hours: what people write, and the periods Business Profile stores."""

import pytest

from backend.blocks.google._business_profile_api import BusinessProfileInputError
from backend.blocks.google._business_profile_hours import (
    OpeningHours,
    SpecialHours,
    hours_from_periods,
    merge_regular_hours,
    merge_special_hours,
    parse_time,
    special_hours_from_periods,
    to_period,
)


def _period(day: str, opens: int, closes: int, close_day: str = "") -> dict:
    return {
        "openDay": day,
        "openTime": {"hours": opens, "minutes": 0},
        "closeDay": close_day or day,
        "closeTime": {"hours": closes, "minutes": 0},
    }


def _special(day: int, opens: int = 0, closes: int = 0, closed: bool = False) -> dict:
    start = {"year": 2026, "month": 12, "day": day}
    if closed:
        return {"startDate": start, "closed": True}
    return {
        "startDate": start,
        "openTime": {"hours": opens, "minutes": 0},
        "endDate": start,
        "closeTime": {"hours": closes, "minutes": 0},
        "closed": False,
    }


@pytest.mark.parametrize(
    "text, closing, expected",
    [
        ("09:00", False, (9, 0)),
        ("9", False, (9, 0)),
        ("9am", False, (9, 0)),
        ("5:30 pm", False, (17, 30)),
        ("5:30 p.m.", False, (17, 30)),
        ("12pm", False, (12, 0)),
        ("12am", False, (0, 0)),
        ("00:00", False, (0, 0)),
        ("00:00", True, (24, 0)),
        ("12am", True, (24, 0)),
        ("24:00", True, (24, 0)),
    ],
)
def test_reads_times_people_write(text: str, closing: bool, expected: tuple):
    hours, minutes = expected
    assert parse_time(text, closing=closing) == {"hours": hours, "minutes": minutes}


@pytest.mark.parametrize("text", ["24:00", "25:00", "9:60", "13pm", "5m", "noon", ""])
def test_refuses_what_isnt_an_opening_time(text: str):
    with pytest.raises(BusinessProfileInputError, match="isn't a time of day"):
        parse_time(text)


def test_a_closing_time_before_the_opening_time_is_after_midnight():
    assert to_period(OpeningHours(day="SUNDAY", opens="18:00", closes="2am")) == (
        _period("SUNDAY", 18, 2, close_day="MONDAY")
    )


def test_closing_at_midnight_ends_the_same_day():
    assert to_period(OpeningHours(day="FRIDAY", opens="17:00", closes="00:00")) == (
        _period("FRIDAY", 17, 24)
    )


def test_changing_some_days_keeps_the_others():
    current = [_period("MONDAY", 9, 17), _period("TUESDAY", 9, 17)]
    changes = [
        OpeningHours(day="MONDAY", opens="08:00", closes="12:00"),
        OpeningHours(day="MONDAY", opens="13:00", closes="18:00"),
        OpeningHours(day="SUNDAY", closed=True),
    ]
    assert merge_regular_hours(current, changes, replace_all=False) == [
        _period("MONDAY", 8, 12),
        _period("MONDAY", 13, 18),
        _period("TUESDAY", 9, 17),
    ]


def test_marking_a_day_closed_removes_its_hours():
    current = [_period("MONDAY", 9, 17), _period("SATURDAY", 10, 14)]
    changes = [OpeningHours(day="SATURDAY", closed=True)]
    assert merge_regular_hours(current, changes, replace_all=False) == [
        _period("MONDAY", 9, 17)
    ]


@pytest.mark.parametrize(
    "change, expected",
    [
        (
            OpeningHours(day="TUESDAY", closed=True),
            [_period("MONDAY", 9, 24)],
        ),
        (
            OpeningHours(day="MONDAY", opens="10:00", closes="16:00"),
            [_period("MONDAY", 10, 16), _period("TUESDAY", 0, 17)],
        ),
    ],
)
def test_a_period_longer_than_a_day_is_changed_one_day_at_a_time(
    change: OpeningHours, expected: list[dict]
):
    # Open from Monday 09:00 straight through to Tuesday 17:00.
    current = [_period("MONDAY", 9, 17, close_day="TUESDAY")]
    assert merge_regular_hours(current, [change], replace_all=False) == expected


def test_replacing_the_whole_week_drops_days_not_named():
    current = [_period("MONDAY", 9, 17), _period("TUESDAY", 9, 17)]
    changes = [OpeningHours(day="WEDNESDAY", opens="10:00", closes="16:00")]
    assert merge_regular_hours(current, changes, replace_all=True) == [
        _period("WEDNESDAY", 10, 16)
    ]


def test_a_day_cant_be_both_closed_and_open():
    changes = [
        OpeningHours(day="MONDAY", closed=True),
        OpeningHours(day="MONDAY", opens="09:00", closes="17:00"),
    ]
    with pytest.raises(BusinessProfileInputError, match="MONDAY is marked closed"):
        merge_regular_hours([], changes, replace_all=False)


def test_holiday_hours_replace_that_date_and_keep_the_rest():
    current = [_special(24, 9, 13), _special(25, closed=True), _special(31, 9, 15)]
    changes = [SpecialHours(date="2026-12-25", opens="10:00", closes="14:00")]
    merged = merge_special_hours(current, changes, remove=["2026-12-31"])
    assert merged == [_special(24, 9, 13), _special(25, 10, 14)]


def test_closed_dates_and_late_nights_are_written_as_google_wants():
    changes = [
        SpecialHours(date="2026-12-26", closed=True),
        SpecialHours(date="2026-12-31", opens="20:00", closes="11:59"),
    ]
    assert merge_special_hours([], changes, remove=[]) == [
        {"startDate": {"year": 2026, "month": 12, "day": 26}, "closed": True},
        {
            "startDate": {"year": 2026, "month": 12, "day": 31},
            "openTime": {"hours": 20, "minutes": 0},
            "endDate": {"year": 2027, "month": 1, "day": 1},
            "closeTime": {"hours": 11, "minutes": 59},
            "closed": False,
        },
    ]


@pytest.mark.parametrize(
    "change, message",
    [
        (SpecialHours(date="2026-12-24"), "an opening and a closing time"),
        (SpecialHours(date="24/12/2026", closed=True), "isn't a date"),
        (
            SpecialHours(date="2026-12-31", opens="20:00", closes="13:00"),
            "only until 11:59 the next morning",
        ),
        (
            SpecialHours(date="2026-12-31", opens="09:00", closes="09:00"),
            "opening and closing times are the same",
        ),
        (
            SpecialHours(date="2026-12-31", opens="00:00", closes="24:00"),
            "shorter than a full day",
        ),
    ],
)
def test_refuses_special_hours_it_cant_place(change: SpecialHours, message: str):
    with pytest.raises(BusinessProfileInputError, match=message):
        merge_special_hours([], [change], remove=[])


@pytest.mark.parametrize(
    "period, expected",
    [
        (
            _period("MONDAY", 9, 17, close_day="TUESDAY"),
            [("MONDAY", "09:00", "24:00"), ("TUESDAY", "00:00", "17:00")],
        ),
        (
            _period("FRIDAY", 18, 2, close_day="SUNDAY"),
            [
                ("FRIDAY", "18:00", "24:00"),
                ("SATURDAY", "00:00", "24:00"),
                ("SUNDAY", "00:00", "02:00"),
            ],
        ),
        (
            _period("SATURDAY", 20, 0, close_day="MONDAY"),
            [("SATURDAY", "20:00", "24:00"), ("SUNDAY", "00:00", "24:00")],
        ),
        (
            _period("FRIDAY", 18, 2, close_day="SATURDAY"),
            [("FRIDAY", "18:00", "02:00")],
        ),
    ],
)
def test_a_period_longer_than_a_day_reads_as_one_stretch_a_day(period, expected):
    stretches = hours_from_periods([period])
    assert [(s.day, s.opens, s.closes) for s in stretches] == expected
    # Written back, the stretches cover the same time.
    written = merge_regular_hours([], stretches, replace_all=True)
    assert hours_from_periods(written) == stretches


def test_reads_back_what_google_stores():
    all_day = {"openDay": "MONDAY", "openTime": {}, "closeTime": {"hours": 24}}
    periods = [_period("TUESDAY", 9, 17), all_day]
    assert hours_from_periods(periods) == [
        OpeningHours(day="MONDAY", opens="00:00", closes="24:00"),
        OpeningHours(day="TUESDAY", opens="09:00", closes="17:00"),
    ]
    assert special_hours_from_periods(
        [_special(25, closed=True), {"closed": True}]
    ) == [SpecialHours(date="2026-12-25", closed=True)]


def test_a_date_open_all_day_ends_a_minute_before_midnight():
    [period] = merge_special_hours(
        [], [SpecialHours(date="2026-12-31", opens="00:00", closes="23:59")], remove=[]
    )
    assert (period["openTime"], period["closeTime"], period["endDate"]["day"]) == (
        {"hours": 0, "minutes": 0},
        {"hours": 23, "minutes": 59},
        31,
    )
