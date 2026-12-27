"""Calendar days in the business's own time zone, as Clover's time filters.

https://docs.clover.com/dev/docs/applying-filters
Clover keeps times in milliseconds. A filter that spans more than 90 days is
silently cut to its latest 90, so no request here asks for that much.
"""

from collections.abc import Iterator
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict

from ._api import Params

# A day short of the limit, since 90 local days can be an hour over it.
MAX_DAYS_PER_REQUEST = 89
_DAY_MS = 24 * 3600 * 1000


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Period(BaseModel):
    """From `start` up to, but not including, `end`, in milliseconds."""

    model_config = ConfigDict(frozen=True)

    start: int
    end: int

    def holds(self, moment: int | None) -> bool:
        return moment is not None and self.start <= moment < self.end

    def filters(self) -> Params:
        return [
            ("filter", f"createdTime>={self.start}"),
            ("filter", f"createdTime<{self.end}"),
        ]

    def requests(self) -> Iterator["Period"]:
        """The same time in pieces Clover answers in full."""
        step = MAX_DAYS_PER_REQUEST * _DAY_MS
        for start in range(self.start, self.end, step):
            yield Period(start=start, end=min(start + step, self.end))


def days(first: date, last: date | None, zone: ZoneInfo, max_days: int) -> Period:
    """`first` to `last`, both whole, or up to now while `last` is under way."""
    last = last or first
    if last < first:
        raise ValueError("The end date is before the start date.")
    if (last - first).days >= max_days:
        raise ValueError(f"Ask for at most {max_days} days at a time.")
    now = _milliseconds(utc_now())
    start = _milliseconds(datetime.combine(first, time.min, zone))
    if start >= now:
        raise ValueError(f"{first} has not started yet where the business is.")
    end = _milliseconds(datetime.combine(last + timedelta(days=1), time.min, zone))
    return Period(start=start, end=min(end, now))


def local_time(moment: int | None, zone: ZoneInfo) -> str:
    if moment is None:
        return ""
    return datetime.fromtimestamp(moment / 1000, zone).isoformat(timespec="seconds")


def _milliseconds(moment: datetime) -> int:
    return round(moment.timestamp() * 1000)
