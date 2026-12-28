"""Reading a calendar, finding free times, and creating, changing and
cancelling events."""

import threading
from unittest.mock import patch

import pytest

from backend.blocks.outlook.change_calendar import (
    OutlookCancelEventBlock,
    OutlookUpdateEventBlock,
)
from backend.blocks.outlook.create_event import OutlookCreateEventBlock
from backend.blocks.outlook.free_times import OutlookFindFreeTimesBlock
from backend.blocks.outlook.read_calendar import OutlookReadEventsBlock
from backend.util.exceptions import (
    BlockExecutionError,
    BlockInputError,
    BlockUnknownError,
)

from .conftest import FakeGraph, listing, refusal, reply, run_block

VIEW = "/me/calendar/calendarView"


def event(event_id: str = "e1", start="2026-10-05T14:00", end="2026-10-05T15:00", **f):
    return {
        "id": event_id,
        "subject": "Measure wall",
        "start": {"dateTime": f"{start}:00.0000000", "timeZone": "UTC"},
        "end": {"dateTime": f"{end}:00.0000000", "timeZone": "UTC"},
        "showAs": "busy",
        "isOrganizer": True,
        **f,
    }


def guest(address: str, kind: str = "required") -> dict:
    return {
        "type": kind,
        "status": {"response": "accepted"},
        "emailAddress": {"name": "Guest", "address": address},
    }


async def test_events_come_back_in_the_users_zone(graph: FakeGraph):
    graph.on(
        "GET",
        VIEW,
        listing(
            event(
                location={"displayName": "Tulsa"},
                attendees=[guest("sam@example.com")],
                onlineMeeting={"joinUrl": "https://teams.example/j"},
                isOnlineMeeting=True,
                type="occurrence",
            )
        ),
    )
    (found,) = (
        await run_block(
            OutlookReadEventsBlock(),
            start_time="2026-10-05T00:00:00",
            time_range_days=1,
        )
    )["events"]
    assert (found.start_time, found.end_time) == (
        "2026-10-05T10:00:00-04:00",
        "2026-10-05T11:00:00-04:00",
    )
    assert found.attendees == ["sam@example.com"]
    assert found.video_link == "https://teams.example/j"
    assert found.is_recurring is True
    (call,) = graph.calls
    assert call.query["startDateTime"] == "2026-10-05T04:00:00Z"
    assert call.query["endDateTime"] == "2026-10-06T04:00:00Z"
    assert 'outlook.timezone="UTC"' in call.headers["Prefer"]


async def test_a_weekly_event_keeps_its_local_time_across_a_clock_change(
    graph: FakeGraph,
):
    # 10 am in New York is 14:00 UTC until clocks go back on 1 November 2026.
    graph.on(
        "GET",
        VIEW,
        listing(
            event("before", "2026-10-30T14:00", "2026-10-30T15:00"),
            event("after", "2026-11-06T15:00", "2026-11-06T16:00"),
        ),
    )
    outputs = await run_block(
        OutlookReadEventsBlock(), start_time="2026-10-30T00:00:00", time_range_days=8
    )
    assert [found.start_time for found in outputs["events"]] == [
        "2026-10-30T10:00:00-04:00",
        "2026-11-06T10:00:00-05:00",
    ]
    assert graph.calls[0].query["endDateTime"] == "2026-11-07T05:00:00Z"


async def test_an_event_in_the_repeated_hour_is_found(graph: FakeGraph):
    # 01:45 the first time round is 05:45 UTC; 01:15 the second time is 06:15.
    graph.on(
        "GET",
        VIEW,
        listing(
            event("earlier", "2026-11-01T05:15", "2026-11-01T05:30"),
            event("later", "2026-11-01T06:15", "2026-11-01T06:30"),
        ),
    )
    outputs = await run_block(
        OutlookReadEventsBlock(),
        start_time="2026-11-01T01:45:00-04:00",
        time_range_days=1,
    )
    (found,) = outputs["events"]
    assert (found.id, found.start_time) == ("later", "2026-11-01T01:15:00-05:00")


async def test_an_all_day_event_comes_after_the_evening_before_it(graph: FakeGraph):
    # Graph has the all-day event at 00:00 UTC, before 22:00 in New York.
    graph.on(
        "GET",
        VIEW,
        listing(
            event("all-day", "2026-10-05T00:00", "2026-10-06T00:00", isAllDay=True),
            event("evening", "2026-10-05T02:00", "2026-10-05T03:00"),
        ),
    )
    outputs = await run_block(
        OutlookReadEventsBlock(), start_time="2026-10-04T00:00:00", time_range_days=2
    )
    assert [found.id for found in outputs["events"]] == ["evening", "all-day"]


async def test_an_all_day_event_stays_on_its_own_date(graph: FakeGraph):
    # New York's 25th runs until 05:00 UTC on the 26th, so Graph also returns
    # the 26th's all-day event for it.
    days = [
        event(f"d{day}", f"2026-12-{day}T00:00", f"2026-12-{day + 1}T00:00", isAllDay=1)
        for day in (24, 25, 26)
    ]
    graph.on("GET", VIEW, listing(*days))
    outputs = await run_block(
        OutlookReadEventsBlock(), start_time="2026-12-25T00:00:00", time_range_days=1
    )
    (found,) = outputs["events"]
    assert (found.id, found.start_time, found.end_time) == (
        "d25",
        "2026-12-25",
        "2026-12-26",
    )


async def test_declined_cancelled_and_unrelated_events_are_left_out(graph: FakeGraph):
    graph.on(
        "GET",
        VIEW,
        listing(
            event("cancelled", isCancelled=True),
            event("declined", responseStatus={"response": "declined"}),
            event("other", subject="Lunch"),
            event("by-guest", subject="Visit", attendees=[guest("wall@example.com")]),
            event("by-title"),
        ),
    )
    inputs = {"start_time": "2026-10-05T00:00:00", "search_term": "WALL"}
    outputs = await run_block(OutlookReadEventsBlock(), **inputs)
    assert [found.id for found in outputs["events"]] == ["by-guest", "by-title"]
    outputs = await run_block(
        OutlookReadEventsBlock(), **inputs, include_declined_events=True
    )
    assert "declined" in [found.id for found in outputs["events"]]


async def test_a_calendar_can_be_named(graph: FakeGraph):
    graph.on("GET", "/me/calendars", listing({"id": "k1", "name": "Crew"}))
    graph.on("GET", "/me/calendars/k1/calendarView", listing())
    outputs = await run_block(
        OutlookReadEventsBlock(), start_time="2026-10-05T00:00:00", calendar="crew"
    )
    assert outputs == {"events": []}
    with pytest.raises(BlockExecutionError, match='no calendar called "Van".*Crew'):
        await run_block(OutlookReadEventsBlock(), calendar="Van")


async def test_free_times_skip_busy_events_and_closed_hours(graph: FakeGraph):
    graph.on(
        "GET",
        VIEW,
        listing(
            event("meeting"),
            event("maybe", "2026-10-05T16:00", "2026-10-05T17:00", showAs="tentative"),
            event("free", "2026-10-05T18:00", "2026-10-05T19:00", showAs="free"),
            event("short-gap", "2026-10-05T17:15", "2026-10-05T18:00"),
            event("holiday", "2026-10-06T00:00", "2026-10-07T00:00", isAllDay=True),
        ),
    )
    outputs = await run_block(
        OutlookFindFreeTimesBlock(), start_time="2026-10-05T00:00:00", time_range_days=2
    )
    assert [(slot.start_time, slot.minutes) for slot in outputs["free_times"]] == [
        ("2026-10-05T09:00:00-04:00", 60),
        ("2026-10-05T11:00:00-04:00", 60),
        ("2026-10-05T14:00:00-04:00", 180),
    ]
    assert outputs["busy_times"][-1].minutes == 24 * 60


async def test_cancelled_and_declined_events_leave_the_time_free(graph: FakeGraph):
    graph.on(
        "GET",
        VIEW,
        listing(
            event("cancelled", isCancelled=True),
            event("declined", responseStatus={"response": "declined"}),
        ),
    )
    outputs = await run_block(
        OutlookFindFreeTimesBlock(), start_time="2026-10-05T00:00:00", time_range_days=1
    )
    assert outputs["busy_times"] == []
    assert [slot.minutes for slot in outputs["free_times"]] == [480]


async def test_a_long_description_is_converted_away_from_the_event_loop(
    graph: FakeGraph,
):
    body = {"contentType": "html", "content": "<p>Bring a tape</p>"}
    graph.on("GET", VIEW, listing(event(body=body)))
    threads = []

    def convert(body) -> str:
        threads.append(threading.get_ident())
        return "Bring a tape"

    with patch("backend.blocks.outlook._events.readable_text", convert):
        outputs = await run_block(
            OutlookReadEventsBlock(), start_time="2026-10-05T00:00:00"
        )

    assert outputs["events"][0].description == "Bring a tape"
    assert threads and threading.get_ident() not in threads


async def test_weekends_and_tentative_events_can_be_offered(graph: FakeGraph):
    # 10 October 2026 is a Saturday.
    graph.on(
        "GET",
        VIEW,
        listing(event("e", "2026-10-10T14:00", "2026-10-10T15:00", showAs="tentative")),
    )
    inputs = {"start_time": "2026-10-10T00:00:00", "time_range_days": 1}
    assert (await run_block(OutlookFindFreeTimesBlock(), **inputs))["free_times"] == []
    outputs = await run_block(
        OutlookFindFreeTimesBlock(),
        **inputs,
        include_weekends=True,
        tentative_is_busy=False,
    )
    assert [slot.minutes for slot in outputs["free_times"]] == [480]


async def test_free_times_read_every_page_or_say_they_cannot(graph: FakeGraph):
    next_link = f"https://graph.microsoft.com/v1.0{VIEW}?$skip=100"
    graph.on("GET", VIEW, listing(event(), next_link=next_link), listing(event("e2")))
    await run_block(OutlookFindFreeTimesBlock(), start_time="2026-10-05T00:00:00")
    assert len(graph.calls) == 2

    crowded = FakeGraph()
    crowded.on("GET", VIEW, listing(*[event()] * 100, next_link=next_link))
    graph._routes = crowded._routes
    with pytest.raises(BlockExecutionError, match="Look at fewer days"):
        await run_block(OutlookFindFreeTimesBlock(), start_time="2026-10-05T00:00:00")


async def test_an_event_is_created_in_the_users_zone(graph: FakeGraph):
    graph.on("POST", "/me/calendar/events", reply(event(webLink="https://e"), 201))
    outputs = await run_block(
        OutlookCreateEventBlock(),
        event_title="Measure wall",
        start_time="2026-11-01T01:30:00",
        duration_minutes=60,
        location="Tulsa",
        description="Bring a tape",
        guest_emails=["sam@example.com"],
        reminder_minutes=0,
    )
    (call,) = graph.calls
    assert call.body.pop("transactionId")
    # Clocks go back at 02:00 that day, so an hour after 01:30 is 01:30 again,
    # and only UTC tells the two apart.
    assert call.body == {
        "subject": "Measure wall",
        "start": {"dateTime": "2026-11-01T05:30:00", "timeZone": "UTC"},
        "end": {"dateTime": "2026-11-01T06:30:00", "timeZone": "UTC"},
        "location": {"displayName": "Tulsa"},
        "body": {"contentType": "Text", "content": "Bring a tape"},
        "attendees": [
            {"type": "required", "emailAddress": {"address": "sam@example.com"}}
        ],
        "isReminderOn": True,
        "reminderMinutesBeforeStart": 0,
    }
    assert outputs == {"event_id": "e1", "event_link": "https://e"}


async def test_a_lost_reply_is_asked_for_again_under_the_same_key(graph: FakeGraph):
    graph.on("POST", "/me/calendar/events", TimeoutError(), reply(event(), 201))
    await run_block(
        OutlookCreateEventBlock(), event_title="Wall", start_time="2026-10-05T10:00:00"
    )
    first, second = graph.calls
    assert first.body == second.body and first.body["transactionId"]


async def test_an_event_outlook_already_made_is_not_reported_as_new(graph: FakeGraph):
    graph.on("POST", "/me/calendar/events", refusal(409, "ErrorDuplicateTransactionId"))
    with pytest.raises(BlockExecutionError, match="already made this event"):
        await run_block(
            OutlookCreateEventBlock(),
            event_title="Wall",
            start_time="2026-10-05T10:00:00",
        )
    assert len(graph.calls) == 1


async def test_an_event_that_may_exist_says_to_check_the_calendar(graph: FakeGraph):
    graph.on("POST", "/me/calendar/events", reply(status=503))
    with pytest.raises(BlockUnknownError, match="Check your Outlook calendar"):
        await run_block(
            OutlookCreateEventBlock(),
            event_title="Wall",
            start_time="2026-10-05T10:00:00",
        )


async def test_a_teams_meeting_returns_its_link(graph: FakeGraph):
    allowed = {"id": "k", "allowedOnlineMeetingProviders": ["teamsForBusiness"]}
    graph.on("GET", "/me/calendar", reply(allowed))
    meeting = {"joinUrl": "https://teams.example/j"}
    graph.on("POST", "/me/calendar/events", reply(event(onlineMeeting=meeting), 201))
    outputs = await run_block(
        OutlookCreateEventBlock(),
        event_title="Wall",
        start_time="2026-10-05T10:00:00",
        add_teams_meeting=True,
    )
    assert outputs["meeting_link"] == "https://teams.example/j"
    assert graph.calls[-1].body["onlineMeetingProvider"] == "teamsForBusiness"


async def test_a_restarted_step_does_not_invite_the_guests_again(graph: FakeGraph):
    graph.on("POST", "/me/calendar/events", reply(event(), 201))
    for step in ("step-1", "step-1", "step-2"):
        await run_block(
            OutlookCreateEventBlock(),
            node_exec_id=step,
            event_title="Wall",
            start_time="2026-10-05T10:00:00",
        )
    first, restarted, another = (call.body["transactionId"] for call in graph.calls)
    assert first == restarted != another


async def test_no_guest_is_invited_when_teams_is_not_available(graph: FakeGraph):
    graph.on("GET", "/me/calendar", reply({"id": "k"}))
    with pytest.raises(BlockExecutionError, match="can't add Teams meetings"):
        await run_block(
            OutlookCreateEventBlock(),
            event_title="Wall",
            start_time="2026-10-05T10:00:00",
            add_teams_meeting=True,
        )
    assert graph.sent("POST") == []


def own_event(graph: FakeGraph, **fields) -> None:
    graph.on("GET", "/me/events/e1", reply(event(**fields)))
    graph.on("PATCH", "/me/events/e1", reply(event(**fields)))
    graph.on("POST", "/me/events/e1/cancel", reply(status=202))
    graph.on("DELETE", "/me/events/e1", reply(status=204))


async def test_moving_an_event_keeps_its_length(graph: FakeGraph):
    own_event(graph, end="2026-10-05T15:30")
    await run_block(
        OutlookUpdateEventBlock(), event_id="e1", start_time="2026-10-06T09:00:00"
    )
    assert graph.only("PATCH", "/me/events/e1").body == {
        "start": {"dateTime": "2026-10-06T09:00:00", "timeZone": "America/New_York"},
        "end": {"dateTime": "2026-10-06T10:30:00", "timeZone": "America/New_York"},
    }


async def test_moving_an_event_keeps_its_seconds(graph: FakeGraph):
    ends = {"dateTime": "2026-10-05T14:01:30.0000000", "timeZone": "UTC"}
    graph.on("GET", "/me/events/e1", reply({**event(), "end": ends}))
    own_event(graph)
    await run_block(
        OutlookUpdateEventBlock(), event_id="e1", start_time="2026-10-06T09:00:00"
    )
    changes = graph.only("PATCH", "/me/events/e1").body
    assert changes["end"]["dateTime"] == "2026-10-06T09:01:30"


async def test_changing_the_length_keeps_the_start(graph: FakeGraph):
    own_event(graph)
    await run_block(OutlookUpdateEventBlock(), event_id="e1", duration_minutes=15)
    changes = graph.only("PATCH", "/me/events/e1").body
    assert changes["start"]["dateTime"] == "2026-10-05T10:00:00"
    assert changes["end"]["dateTime"] == "2026-10-05T10:15:00"


async def test_inviting_more_people_keeps_those_already_invited(graph: FakeGraph):
    own_event(graph, attendees=[guest("sam@example.com", "optional")])
    await run_block(
        OutlookUpdateEventBlock(),
        event_id="e1",
        add_guest_emails=["SAM@example.com", "jo@example.com"],
    )
    assert graph.only("PATCH", "/me/events/e1").body == {
        "attendees": [
            {
                "type": "optional",
                "emailAddress": {"name": "Guest", "address": "sam@example.com"},
            },
            {"type": "required", "emailAddress": {"address": "jo@example.com"}},
        ]
    }


async def test_an_update_with_no_changes_is_refused(graph: FakeGraph):
    with pytest.raises((BlockInputError, BlockExecutionError), match="thing to change"):
        await run_block(OutlookUpdateEventBlock(), event_id="e1")
    assert graph.calls == []


async def test_an_all_day_event_is_not_given_a_time(graph: FakeGraph):
    own_event(graph, isAllDay=True)
    with pytest.raises(BlockExecutionError, match="all-day event"):
        await run_block(OutlookUpdateEventBlock(), event_id="e1", duration_minutes=15)
    assert graph.sent("PATCH") == []


@pytest.mark.parametrize(
    "block, inputs",
    [
        (OutlookUpdateEventBlock, {"location": "Tulsa"}),
        (OutlookCancelEventBlock, {}),
    ],
)
async def test_someone_elses_event_is_left_alone(graph: FakeGraph, block, inputs):
    own_event(graph, isOrganizer=False, organizer=guest("boss@example.com"))
    with pytest.raises(BlockExecutionError, match="Only the organizer, boss@"):
        await run_block(block(), event_id="e1", **inputs)
    assert [call.method for call in graph.calls] == ["GET"]


async def test_cancelling_a_meeting_tells_its_guests(graph: FakeGraph):
    own_event(graph, attendees=[guest("sam@example.com")])
    outputs = await run_block(
        OutlookCancelEventBlock(), event_id="e1", message="Rain, sorry"
    )
    assert graph.only("POST", "/me/events/e1/cancel").body == {"comment": "Rain, sorry"}
    assert graph.sent("DELETE") == []
    assert outputs == {
        "event_title": "Measure wall",
        "guests_notified": ["sam@example.com"],
    }


async def test_cancelling_an_event_without_guests_deletes_it(graph: FakeGraph):
    own_event(graph)
    outputs = await run_block(OutlookCancelEventBlock(), event_id="e1")
    assert graph.sent("DELETE") == ["/me/events/e1"] and graph.sent("POST") == []
    assert outputs["guests_notified"] == []
