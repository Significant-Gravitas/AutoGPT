from datetime import datetime, timedelta, timezone

import pytest

from backend.copilot.scheduled_chats.outcomes import RunFailure, RunOutcome
from backend.copilot.scheduled_chats.run_log import (
    STOPPED_UNSEEN,
    finished_event,
    run_result,
    runs_from_events,
    started_event,
)
from backend.data.activity_event import ActivityEvent, ActivityEventDraft

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=timezone.utc)


def _logged(draft: ActivityEventDraft, at: datetime) -> ActivityEvent:
    return ActivityEvent(
        **draft.model_dump(), id=f"{draft.event_type}:{at}", user_id="u", created_at=at
    )


def _start(turn_id: str, at: datetime) -> ActivityEvent:
    draft = started_event(
        routine_id="r", turn_id=turn_id, session_id="s", title="Morning digest"
    )
    return _logged(draft, at)


def _end(turn_id: str, at: datetime, status, reason=None) -> ActivityEvent:
    draft = finished_event(
        routine_id="r",
        turn_id=turn_id,
        session_id="s",
        title="Morning digest",
        status=status,
        reason=reason,
    )
    return _logged(draft, at)


def test_runs_pair_start_and_end_newest_first():
    events = [
        _start("running", NOW - timedelta(minutes=1)),
        _end("failed", NOW - timedelta(hours=1), "failed", "It hit a limit."),
        _start("failed", NOW - timedelta(hours=1, minutes=2)),
        _end("worked", NOW - timedelta(days=1), "succeeded"),
        _start("worked", NOW - timedelta(days=1, minutes=3)),
    ]

    runs = runs_from_events(events, now=NOW)

    assert [(r.turn_id, r.status, r.reason) for r in runs] == [
        ("running", "running", None),
        ("failed", "failed", "It hit a limit."),
        ("worked", "succeeded", None),
    ]
    assert runs[2].started_at == NOW - timedelta(days=1, minutes=3)
    assert runs[2].ended_at == NOW - timedelta(days=1)


def test_a_long_run_still_reads_as_running_within_a_turns_lifetime():
    runs = runs_from_events([_start("long", NOW - timedelta(hours=5))], now=NOW)

    assert runs[0].status == "running"
    assert runs[0].reason is None


def test_a_run_that_never_logged_an_end_stops_reading_as_running():
    runs = runs_from_events([_start("lost", NOW - timedelta(hours=7))], now=NOW)

    assert runs[0].status == "failed"
    assert runs[0].reason == STOPPED_UNSEEN


@pytest.mark.parametrize(
    "outcome, cancelled, usage_limit, expected",
    [
        (RunOutcome(), False, False, ("succeeded", None)),
        (RunOutcome(neutral=True), True, False, ("failed", "It was stopped")),
        (RunOutcome(neutral=True), False, True, ("failed", "Your usage limit")),
        (RunOutcome(neutral=True), False, False, ("failed", "Something went wrong")),
        (
            RunOutcome(
                failure=RunFailure(
                    key="connection:github", kind="connection", provider="github"
                ),
                whole_run=True,
            ),
            False,
            False,
            ("failed", "It couldn't use GitHub"),
        ),
        (
            RunOutcome(
                failure=RunFailure(
                    key="connection:github", kind="connection", provider="github"
                ),
            ),
            False,
            False,
            ("succeeded", "It went ahead without GitHub"),
        ),
        (
            RunOutcome(
                failure=RunFailure(key="turn:max_turns_exhausted", kind="budget"),
                whole_run=True,
            ),
            False,
            False,
            ("failed", "It hit the step limit"),
        ),
    ],
)
def test_run_result_says_why_without_quoting_the_error(
    outcome, cancelled, usage_limit, expected
):
    status, reason = run_result(outcome, cancelled=cancelled, usage_limit=usage_limit)

    assert status == expected[0]
    if expected[1] is None:
        assert reason is None
    else:
        assert reason is not None and reason.startswith(expected[1])
