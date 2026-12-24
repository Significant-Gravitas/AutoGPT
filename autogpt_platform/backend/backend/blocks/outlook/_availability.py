"""Working out when a calendar is busy and when it is free.

Microsoft's own free/busy call doesn't work for personal accounts, so this
reads the events and does the same sums for every account.
"""

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

from pydantic import BaseModel, Field

from ._events import GraphEvent
from ._times import in_utc

Span = tuple[datetime, datetime]

# Free and working elsewhere leave time open, as they do in Outlook itself.
_BUSY = {"busy", "oof", "unknown"}


class TimeSlot(BaseModel):
    start_time: str = Field(description="With its UTC offset")
    end_time: str = Field(description="With its UTC offset")
    minutes: int


class DayHours(BaseModel):
    """The part of each day to offer free times in."""

    opens: time
    closes: time
    weekends: bool


def busy_spans(
    events: list[GraphEvent],
    start: datetime,
    end: datetime,
    zone: ZoneInfo,
    tentative_is_busy: bool,
) -> list[Span]:
    """When the calendar is taken between `start` and `end`, in UTC, with
    overlapping and back-to-back events joined."""
    busy = _BUSY | {"tentative"} if tentative_is_busy else _BUSY
    first, last = in_utc(start), in_utc(end)
    spans = sorted(
        (max(in_utc(event.starts(zone)), first), min(in_utc(event.ends(zone)), last))
        for event in events
        if event.show_as in busy and not event.is_cancelled and not event.is_declined
    )
    joined: list[Span] = []
    for span_start, span_end in spans:
        if span_start >= span_end:
            continue
        if joined and span_start <= joined[-1][1]:
            joined[-1] = (joined[-1][0], max(joined[-1][1], span_end))
        else:
            joined.append((span_start, span_end))
    return joined


def free_spans(
    busy: list[Span], start: datetime, end: datetime, hours: DayHours, minimum: int
) -> list[Span]:
    """The gaps of at least `minimum` minutes inside each day's hours, in UTC."""
    free: list[Span] = []
    for opens, closes in _open_hours(start, end, hours):
        at = opens
        for busy_start, busy_end in busy:
            if busy_end <= at or busy_start >= closes:
                continue
            free.append((at, busy_start))
            at = busy_end
        free.append((at, closes))
    shortest = timedelta(minutes=minimum)
    return [
        (free_start, free_end)
        for free_start, free_end in free
        if free_end - free_start >= shortest
    ]


def to_slot(span: Span, zone: ZoneInfo) -> TimeSlot:
    start, end = span
    return TimeSlot(
        start_time=start.astimezone(zone).isoformat(),
        end_time=end.astimezone(zone).isoformat(),
        minutes=int((end - start).total_seconds() // 60),
    )


def _open_hours(start: datetime, end: datetime, hours: DayHours) -> list[Span]:
    """Each day's hours between `start` and `end`, set by the local clock."""
    days = (end.date() - start.date()).days + 1
    spans = []
    for offset in range(days):
        day = start.date() + timedelta(days=offset)
        if day.weekday() >= 5 and not hours.weekends:
            continue
        opens = datetime.combine(day, hours.opens, start.tzinfo)
        closes = datetime.combine(day, hours.closes, start.tzinfo)
        span = max(in_utc(opens), in_utc(start)), min(in_utc(closes), in_utc(end))
        if span[0] < span[1]:
            spans.append(span)
    return spans
