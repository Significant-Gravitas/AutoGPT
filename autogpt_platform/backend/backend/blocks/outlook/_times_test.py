"""Time zones and the hours around a clock change."""

from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from backend.blocks.outlook._availability import DayHours, busy_spans, free_spans
from backend.blocks.outlook._events import GraphEvent
from backend.blocks.outlook._times import (
    _GRAPH_ZONES,
    after_minutes,
    chosen_zone,
    graph_time,
    graph_window,
    graph_zone,
    utc_text,
)

NEW_YORK = ZoneInfo("America/New_York")
SYDNEY = ZoneInfo("Australia/Sydney")


def event(start: str, end: str, **fields) -> GraphEvent:
    return GraphEvent.model_validate(
        {"id": "e", "start": {"dateTime": start}, "end": {"dateTime": end}, **fields}
    )


@pytest.mark.parametrize("name", _GRAPH_ZONES)
def test_every_listed_zone_exists(name):
    ZoneInfo(name)


@pytest.mark.parametrize(
    "zone, sent",
    [
        ("Europe/London", "Europe/London"),
        ("America/Toronto", "America/New_York"),
        ("America/Boise", "America/Denver"),
        ("Europe/Madrid", "Europe/Berlin"),
        ("Pacific/Chatham", "UTC"),
    ],
)
def test_a_zone_graph_lacks_is_sent_as_one_that_keeps_the_same_time(zone, sent):
    assert graph_zone(ZoneInfo(zone), 2026) == sent


def test_a_zone_with_no_match_still_names_the_right_moment():
    chatham = ZoneInfo("Pacific/Chatham")
    start = datetime(2026, 7, 1, 9, tzinfo=chatham)
    assert graph_time(start, chatham) == {
        "dateTime": "2026-06-30T20:15:00",
        "timeZone": "UTC",
    }


def test_an_unknown_zone_is_refused_when_asked_for_and_utc_when_from_the_profile():
    with pytest.raises(ValueError, match="is not a time zone"):
        chosen_zone("Eastern", "Europe/London")
    assert chosen_zone("", "Not/AZone").key == "UTC"
    assert chosen_zone("Europe/Paris", "Europe/London").key == "Europe/Paris"


def test_an_hour_across_a_clock_change_is_a_real_hour():
    # Clocks go from 02:00 to 03:00 on 8 March 2026.
    start = datetime(2026, 3, 8, 1, 30, tzinfo=NEW_YORK)
    assert after_minutes(start, 60).isoformat() == "2026-03-08T03:30:00-04:00"


def test_the_range_reaches_all_day_events_of_its_first_and_last_days():
    # 8 pm on the 24th in New York is already the 25th in UTC, after the
    # 24th's all-day events end there.
    evening = datetime(2026, 12, 24, 20, tzinfo=NEW_YORK)
    first, _ = graph_window(evening, evening + timedelta(days=1))
    assert utc_text(first) == "2026-12-24T23:59:59Z"
    # 8 am on the 25th in Sydney is still the 24th in UTC, before the 25th's
    # all-day events start there.
    morning = datetime(2026, 12, 25, 8, tzinfo=SYDNEY)
    _, last = graph_window(morning - timedelta(hours=8), morning)
    assert utc_text(last) == "2026-12-25T00:00:01Z"


def test_a_range_is_not_stretched_when_it_already_covers_its_days():
    start = datetime(2026, 12, 24, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    assert graph_window(start, end) == (start, end)


def test_opening_hours_follow_the_clock_across_a_clock_change():
    # Clocks go back at 02:00 on 1 November 2026, a Sunday.
    start = datetime(2026, 10, 31, tzinfo=NEW_YORK)
    hours = DayHours(opens=time(0), closes=time(9), weekends=True)
    free = free_spans([], start, start + timedelta(days=2), hours, 30)
    assert [(utc_text(a), utc_text(b)) for a, b in free] == [
        ("2026-10-31T04:00:00Z", "2026-10-31T13:00:00Z"),
        ("2026-11-01T04:00:00Z", "2026-11-01T14:00:00Z"),
    ]


def test_overlapping_and_touching_events_become_one_busy_time():
    start = datetime(2026, 10, 5, tzinfo=timezone.utc)
    spans = busy_spans(
        [
            event("2026-10-05T12:00:00", "2026-10-05T13:00:00"),
            event("2026-10-05T10:00:00", "2026-10-05T11:30:00"),
            event("2026-10-05T11:00:00", "2026-10-05T12:00:00"),
            event("2026-10-04T23:00:00", "2026-10-05T01:00:00"),
        ],
        start,
        start + timedelta(days=1),
        ZoneInfo("UTC"),
        True,
    )
    assert [(utc_text(a), utc_text(b)) for a, b in spans] == [
        ("2026-10-05T00:00:00Z", "2026-10-05T01:00:00Z"),
        ("2026-10-05T10:00:00Z", "2026-10-05T13:00:00Z"),
    ]
