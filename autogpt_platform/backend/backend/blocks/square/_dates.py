"""Calendar days and timestamps in a location's own time zone."""

from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def day_start(day: date, zone: ZoneInfo) -> datetime:
    return datetime.combine(day, time.min, zone).astimezone(timezone.utc)


def day_after(day: date, zone: ZoneInfo) -> datetime:
    """The moment `day` ends, on days of 23 and 25 hours too."""
    return day_start(day + timedelta(days=1), zone)


def counted_until(day: date, zone: ZoneInfo) -> datetime:
    """The moment `day` ends, or this second while it is still under way."""
    return min(day_after(day, zone), utc_now().replace(microsecond=0))


def rfc3339(moment: datetime) -> str:
    utc = moment.astimezone(timezone.utc).replace(tzinfo=None)
    return (
        utc.isoformat(timespec="milliseconds" if utc.microsecond else "seconds") + "Z"
    )


def payment_range(
    start: date | None, end: date | None, zone: ZoneInfo
) -> dict[str, str]:
    """begin_time and end_time for the days from start to end, both included.

    Square's own start is a year before now, which is no use for an end date
    further back, so an end date alone covers the year up to it."""
    if end and not start:
        start = end - timedelta(days=365)
    if start and end and end < start:
        raise ValueError("The end date is before the start date.")
    now = utc_now()
    params: dict[str, str] = {}
    if start:
        begins = day_start(start, zone)
        if begins > now:
            raise ValueError(f"{start} has not started yet at this location.")
        params["begin_time"] = rfc3339(begins)
    # Square's own end is now, which is also right for a day still under way.
    if end and (ends := day_after(end, zone)) <= now:
        # Square includes a payment made exactly at end_time, and keeps
        # milliseconds, so the day's last one is just short of midnight.
        params["end_time"] = rfc3339(ends - timedelta(milliseconds=1))
    return params
