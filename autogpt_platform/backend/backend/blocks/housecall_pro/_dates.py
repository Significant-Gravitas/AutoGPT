"""Days and times on the company's own clock.

The API's times are UTC, while people mean the clock on their own wall.
"""

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from ._api import HousecallProAPI
from ._records import Company


async def company_zone(api: HousecallProAPI) -> ZoneInfo:
    return parse_zone((await api.get(Company, "/company")).time_zone)


def parse_zone(name: str) -> ZoneInfo:
    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError):
        raise ValueError(
            "Housecall Pro does not say which time zone this company is in. "
            "Check the company's time zone in Housecall Pro's settings."
        ) from None


def check_year(day: date) -> None:
    if not 2000 <= day.year <= 2100:
        raise ValueError(f"{day:%Y-%m-%d} is not a likely date. Check the year.")


def check_range(start: date | None, end: date | None) -> None:
    for day in (start, end):
        if day:
            check_year(day)
    if start and end and end < start:
        raise ValueError("The end date is before the start date.")


def day_range(
    field: str, start: date | None, end: date | None, zone: ZoneInfo
) -> dict[str, str | list[str]]:
    """`<field>_min` and `<field>_max` for the days from start to end, both
    included. Both limits are inclusive in the API, so the range stops a second
    short of the next midnight."""
    params: dict[str, str | list[str]] = {}
    if start:
        params[f"{field}_min"] = utc_text(_midnight(start, zone))
    if end:
        next_day = _midnight(end + timedelta(days=1), zone)
        params[f"{field}_max"] = utc_text(next_day - timedelta(seconds=1))
    return params


def _midnight(day: date, zone: ZoneInfo) -> datetime:
    return datetime.combine(day, time.min, zone).astimezone(timezone.utc)


def on_clock(moment: datetime, zone: ZoneInfo) -> datetime:
    """The moment a person means: as the clock in `zone` reads, unless they
    gave a UTC offset themselves."""
    check_year(moment)
    # Housecall Pro is sent whole seconds.
    moment = moment.replace(microsecond=0)
    if moment.tzinfo:
        return moment.astimezone(zone)
    local = moment.replace(tzinfo=zone)
    real = local.astimezone(timezone.utc).astimezone(zone)
    if real.replace(tzinfo=None) != moment:
        raise ValueError(
            f"There is no {moment:%H:%M} on {moment:%Y-%m-%d} in {zone.key}: the "
            "clocks go forward then."
        )
    return local


def check_order(start: datetime, end: datetime) -> None:
    # Two times in one zone compare as clock readings, which is wrong across a
    # clock change.
    if end.astimezone(timezone.utc) <= start.astimezone(timezone.utc):
        raise ValueError("The end has to be after the start.")


def utc_text(moment: datetime) -> str:
    utc = moment.astimezone(timezone.utc).replace(tzinfo=None)
    return utc.isoformat(timespec="seconds") + "Z"
