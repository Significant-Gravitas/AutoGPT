"""Calendar days in the shop's own time zone, as ShipStation's date filters.

ShipStation's filters take a moment with its UTC offset, and both ends count.
"""

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name.strip())
    except (KeyError, ValueError, OSError):
        raise ValueError(
            f"{name.strip()!r} is not a time zone. Use a name such as "
            "America/Chicago or Europe/London."
        ) from None


def first_moment(day: date, zone: ZoneInfo) -> str:
    return iso_utc(datetime.combine(day, time.min, zone))


def last_moment(day: date, zone: ZoneInfo) -> str:
    """Just before the next day starts, on days of 23 and 25 hours too."""
    next_day = datetime.combine(day + timedelta(days=1), time.min, zone)
    return iso_utc(next_day.astimezone(timezone.utc) - timedelta(milliseconds=1))


def iso_utc(moment: datetime) -> str:
    utc = moment.astimezone(timezone.utc).replace(tzinfo=None)
    return f"{utc.isoformat(timespec='milliseconds')}Z"


def local_time(moment: datetime | None, zone: ZoneInfo) -> str:
    try:
        return moment.astimezone(zone).isoformat(timespec="seconds") if moment else ""
    except OverflowError:
        # A date at the very end of the calendar, which stands for none.
        return ""


def plain_day(moment: datetime | None) -> str:
    """The day of a field that holds a date only, which ShipStation sends as a
    time in UTC."""
    return moment.date().isoformat() if moment else ""
