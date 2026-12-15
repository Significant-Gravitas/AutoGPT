"""Opening hours as people write them, and as Business Profile stores them.

People write a day's hours as "09:00" to "17:00", or "9am" to "5pm". Google
stores periods that open on one day and close on the same day or the next,
with times as ``{"hours": 9, "minutes": 0}`` and the midnight that ends a day
as 24:00. A closing time earlier than the opening time means after midnight.
"""

import re
from datetime import date, timedelta
from typing import Any, Literal

from pydantic import BaseModel, Field

from ._business_profile_api import BusinessProfileInputError, as_dict, json_objects

Weekday = Literal[
    "MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY", "SATURDAY", "SUNDAY"
]
WEEKDAYS: tuple[Weekday, ...] = (
    "MONDAY",
    "TUESDAY",
    "WEDNESDAY",
    "THURSDAY",
    "FRIDAY",
    "SATURDAY",
    "SUNDAY",
)
# The latest a special-hours period may close on the morning after it opens.
_LATEST_NEXT_DAY_CLOSE = 11 * 60 + 59
_MINUTES_IN_A_DAY = 24 * 60
_TIME = re.compile(r"^(\d{1,2})(?::(\d{2}))?(?:\s*([ap])\.?\s*m?\.?)?$", re.IGNORECASE)


class OpeningHours(BaseModel):
    """One stretch of a day the business is open."""

    day: Weekday = Field(description="The day the stretch starts on")
    opens: str = Field(default="09:00", description="Opening time, e.g. 09:00 or 9am")
    closes: str = Field(
        default="17:00",
        description="Closing time, e.g. 17:00 or 5pm; earlier than opens means after midnight",
    )
    closed: bool = Field(
        default=False, description="Closed all day; opens and closes are ignored"
    )


class SpecialHours(BaseModel):
    """Hours for one date that differ from the usual ones, such as a holiday."""

    date: str = Field(description="The date, as YYYY-MM-DD")
    closed: bool = Field(default=False, description="Closed all day")
    opens: str = Field(default="", description="Opening time; blank when closed")
    closes: str = Field(default="", description="Closing time; blank when closed")


def merge_regular_hours(
    current: list[dict[str, Any]], changes: list[OpeningHours], replace_all: bool
) -> list[dict[str, Any]]:
    """Google's periods after the changes.

    Each day the changes name gets exactly the stretches given for it, or none
    when it is marked closed. Every other day keeps its hours, unless
    ``replace_all`` says the changes are the whole week.
    """
    _check_days(changes)
    named = {change.day for change in changes}
    # A period running past the next midnight covers more than its opening
    # day; split by day, each day keeps or loses only its own hours.
    daily = [to_period(stretch) for stretch in hours_from_periods(current)]
    kept = [] if replace_all else [p for p in daily if p["openDay"] not in named]
    added = [to_period(change) for change in changes if not change.closed]
    return sorted(kept + added, key=_period_order)


def to_period(hours: OpeningHours) -> dict[str, Any]:
    """One stretch as a Business Profile ``TimePeriod``."""
    opens = parse_time(hours.opens)
    closes = parse_time(hours.closes, closing=True)
    overnight = _minutes(closes) <= _minutes(opens)
    return {
        "openDay": hours.day,
        "openTime": opens,
        "closeDay": _next_day(hours.day) if overnight else hours.day,
        "closeTime": closes,
    }


def hours_from_periods(periods: Any) -> list[OpeningHours]:
    """A location's ``regularHours.periods`` as stretches people can read."""
    return [
        stretch
        for period in sorted(json_objects(periods), key=_period_order)
        if period.get("openDay") in WEEKDAYS
        for stretch in _daily_stretches(period)
    ]


def _daily_stretches(period: dict[str, Any]) -> list[OpeningHours]:
    """One period as stretches that each fit a day, as ``to_period`` reads them.

    A stretch closes the day it opens, or after midnight when it closes earlier
    than it opens. A period that runs past the next midnight, such as Monday
    09:00 to Tuesday 17:00, becomes one stretch a day: Monday 09:00 to 24:00,
    then Tuesday 00:00 to 17:00.
    """
    day: Weekday = period["openDay"]
    opens = format_time(period.get("openTime"))
    closes = format_time(period.get("closeTime"))
    close_day = period.get("closeDay")
    last: Weekday = close_day if close_day in WEEKDAYS else day
    days = (WEEKDAYS.index(last) - WEEKDAYS.index(day)) % 7
    if days == 0 or (days == 1 and closes <= opens):
        return [OpeningHours(day=day, opens=opens, closes=closes)]
    stretches = [OpeningHours(day=day, opens=opens, closes="24:00")]
    stretches += [
        OpeningHours(day=_day_after(day, step), opens="00:00", closes="24:00")
        for step in range(1, days)
    ]
    if closes != "00:00":
        stretches.append(OpeningHours(day=last, opens="00:00", closes=closes))
    return stretches


def merge_special_hours(
    current: list[dict[str, Any]], changes: list[SpecialHours], remove: list[str]
) -> list[dict[str, Any]]:
    """Google's special hour periods after the changes.

    The changes replace whatever a date had; ``remove`` clears dates back to
    the regular hours. Other dates keep theirs.
    """
    _check_dates(changes)
    dates = {parse_date(change.date) for change in changes}
    dates |= {parse_date(day) for day in remove}
    kept = [p for p in current if _special_date(p) not in dates]
    added = [to_special_period(change) for change in changes]
    return sorted(kept + added, key=_special_order)


def to_special_period(hours: SpecialHours) -> dict[str, Any]:
    """One date's hours as a Business Profile ``SpecialHourPeriod``."""
    day = parse_date(hours.date)
    if hours.closed:
        return {"startDate": _date_dict(day), "closed": True}
    if not (hours.opens.strip() and hours.closes.strip()):
        raise BusinessProfileInputError(
            f"Give {hours.date} an opening and a closing time, or mark it closed."
        )
    opens = parse_time(hours.opens)
    closes = parse_time(hours.closes, closing=True)
    _check_special_range(hours.date, _minutes(opens), _minutes(closes))
    end = day + timedelta(days=1) if _minutes(closes) < _minutes(opens) else day
    return {
        "startDate": _date_dict(day),
        "openTime": opens,
        "endDate": _date_dict(end),
        "closeTime": closes,
        "closed": False,
    }


def _check_special_range(day: str, opens: int, closes: int) -> None:
    """Google takes special hours shorter than a day that close by 11:59 the
    morning after they open."""
    if closes == opens:
        raise BusinessProfileInputError(
            f"On {day} the opening and closing times are the same. Give the "
            "hours, or mark the date closed."
        )
    if closes < opens and closes > _LATEST_NEXT_DAY_CLOSE:
        raise BusinessProfileInputError(
            f"Special hours on {day} can run past midnight only until 11:59 "
            "the next morning."
        )
    if opens == 0 and closes == _MINUTES_IN_A_DAY:
        # Google documents no way to say "open all day" on a special date.
        raise BusinessProfileInputError(
            f"Google takes special hours shorter than a full day. For {day} "
            "open all day, give 00:00 to 23:59."
        )


def special_hours_from_periods(periods: Any) -> list[SpecialHours]:
    """A location's ``specialHours.specialHourPeriods`` as dates people can read."""
    return [
        SpecialHours(
            date=_special_date(period).isoformat(),
            closed=bool(period.get("closed")),
            opens="" if period.get("closed") else format_time(period.get("openTime")),
            closes="" if period.get("closed") else format_time(period.get("closeTime")),
        )
        for period in sorted(json_objects(periods), key=_special_order)
        if _special_date(period) != date.min
    ]


def parse_time(value: str, *, closing: bool = False) -> dict[str, int]:
    """A time of day as Google's ``TimeOfDay``. A closing midnight is 24:00."""
    match = _TIME.match(value.strip())
    hours = int(match[1]) if match else -1
    minutes = int(match[2] or 0) if match else -1
    if match and match[3]:
        hours = (
            hours % 12 + (12 if match[3].lower() == "p" else 0) if hours <= 12 else -1
        )
    valid = 0 <= hours <= 23 and 0 <= minutes <= 59
    valid = valid or (closing and hours == 24 and minutes == 0)
    if not valid:
        raise BusinessProfileInputError(
            f"{value!r} isn't a time of day. Write it like 09:00, 17:30 or 5pm."
        )
    if closing and hours == 0 and minutes == 0:
        hours = 24
    return {"hours": hours, "minutes": minutes}


def format_time(value: Any) -> str:
    """Google's ``TimeOfDay`` as HH:MM. Google leaves zero fields out."""
    time_of_day = as_dict(value)
    return f"{int(time_of_day.get('hours') or 0):02d}:{int(time_of_day.get('minutes') or 0):02d}"


def parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        raise BusinessProfileInputError(
            f"{value!r} isn't a date. Write it as YYYY-MM-DD, e.g. 2026-12-25."
        ) from None


def _check_days(changes: list[OpeningHours]) -> None:
    closed = {change.day for change in changes if change.closed}
    if clash := closed & {change.day for change in changes if not change.closed}:
        raise BusinessProfileInputError(
            f"{', '.join(sorted(clash))} is marked closed and also given hours."
        )


def _check_dates(changes: list[SpecialHours]) -> None:
    closed = {parse_date(change.date) for change in changes if change.closed}
    opened = {parse_date(change.date) for change in changes if not change.closed}
    if clash := closed & opened:
        raise BusinessProfileInputError(
            f"{', '.join(sorted(d.isoformat() for d in clash))} is marked closed "
            "and also given hours."
        )


def _minutes(time_of_day: dict[str, int]) -> int:
    return time_of_day["hours"] * 60 + time_of_day["minutes"]


def _next_day(day: Weekday) -> Weekday:
    return _day_after(day, 1)


def _day_after(day: Weekday, days: int) -> Weekday:
    return WEEKDAYS[(WEEKDAYS.index(day) + days) % 7]


def _period_order(period: dict[str, Any]) -> tuple[int, str]:
    day = period.get("openDay")
    rank = WEEKDAYS.index(day) if day in WEEKDAYS else 7
    return rank, format_time(period.get("openTime"))


def _special_order(period: dict[str, Any]) -> tuple[date, str]:
    return _special_date(period), format_time(period.get("openTime"))


def _special_date(period: dict[str, Any]) -> date:
    start = as_dict(period.get("startDate"))
    try:
        return date(int(start["year"]), int(start["month"]), int(start["day"]))
    except (KeyError, TypeError, ValueError):
        return date.min


def _date_dict(day: date) -> dict[str, int]:
    return {"year": day.year, "month": day.month, "day": day.day}
