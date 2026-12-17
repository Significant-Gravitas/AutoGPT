"""How many weeks in a row a repeat delivered, from the ``delivered`` events
the keeper logs for its runs (``copilot/tasks/delivered.py``). Pure: the
events and the clock are read beforehand."""

from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta, tzinfo
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

DELIVERIES_WEEKS = 26
"""How far back Home reads a repeat's delivered runs."""
_WEEK = timedelta(weeks=1)


def weeks_in_a_row(
    delivered: Sequence[datetime], now: datetime, zone: str | None = None
) -> int:
    """Calendar weeks (Monday to Sunday, in *zone*, else UTC) in a row with a
    delivered run, counted back from the week of the latest one, when that
    is this week or last; 0 otherwise. A week with two runs counts once."""
    where = _zone(zone)
    weeks = {_monday(moment, where) for moment in delivered}
    if not weeks:
        return 0
    latest = max(weeks)
    if latest < _monday(now, where) - _WEEK:
        return 0
    count = 0
    while latest - count * _WEEK in weeks:
        count += 1
    return count


def _monday(moment: datetime, where: tzinfo) -> date:
    day = moment.astimezone(where).date()
    return day - timedelta(days=day.weekday())


def _zone(zone: str | None) -> tzinfo:
    if not zone:
        return UTC
    try:
        return ZoneInfo(zone)
    except (ZoneInfoNotFoundError, ValueError):
        return UTC
