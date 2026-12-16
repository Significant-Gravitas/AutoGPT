"""The task events' senders: names, properties, dedup keys and the group."""

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, Mock

import pytest
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus

from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskFile,
    ExpertTaskResult,
    ExpertTaskStep,
)
from backend.util import posthog_client, task_analytics, task_email_analytics
from backend.util.task_analytics import TaskAnswerSurface

START = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
ARM = "$feature/expert-tasks-test"


@pytest.fixture
def capture(monkeypatch: pytest.MonkeyPatch) -> Mock:
    client = Mock()
    monkeypatch.setattr(posthog_client, "get_posthog_client", lambda: client)
    return client.capture


def _task(**fields: object) -> ExpertTask:
    values: dict[str, object] = {
        "id": "task-1",
        "user_id": "user-1",
        "expert_id": "expert-1",
        "session_id": "chat-1",
        "from_session_id": None,
        "start_message_id": None,
        "start_sequence": None,
        "origin_ref": "call-1",
        "title": "Plan the trip",
        "status": ExpertTaskStatus.WORKING,
        "origin": ExpertTaskOrigin.TODO_LIST,
        "steps": [
            ExpertTaskStep(name="Find flights", state="done"),
            ExpertTaskStep(name="Book the hotel", state="doing"),
        ],
        "standing": None,
        "waiting_on": None,
        "result": None,
        "next_step": None,
        "last_sequence": 4,
        "skipped_at": None,
        "seen_at": None,
        "finished_at": None,
        "last_turn_at": None,
        "version": 3,
        "created_at": START,
        "updated_at": START + timedelta(minutes=5),
    }
    return ExpertTask.model_validate(values | fields)


def _sent(capture: Mock) -> tuple[str, dict, dict]:
    assert capture.call_count == 1
    kwargs = capture.call_args.kwargs
    return kwargs["event"], kwargs["properties"], kwargs


def _common(**overrides: object) -> dict:
    return {
        "task_id": "task-1",
        "expert_id": "expert-1",
        "owner": "expert",
        "origin": "todo_list",
        "chat_session_id": "chat-1",
        "tasks_group": "flag",
    } | overrides


def _has(properties: dict, expected: dict) -> None:
    assert {key: properties.get(key) for key in expected} == expected


def test_created_carries_how_it_started(capture: Mock) -> None:
    task_analytics.track_expert_task_created(task=_task(), group="flag")

    event, properties, kwargs = _sent(capture)
    assert event == "expert_task_created"
    _has(properties, _common(status="working", steps_total=2))
    assert "via" not in properties
    assert ARM not in properties
    assert properties["$insert_id"] == "task-1:created"
    assert kwargs["timestamp"] == START


def test_created_from_a_next_step_says_so(capture: Mock) -> None:
    task = _task(origin=ExpertTaskOrigin.STARTER, origin_ref="next:task-0")

    task_analytics.track_expert_task_created(task=task, group="flag")

    _, properties, _ = _sent(capture)
    _has(properties, {"origin": "starter", "via": "next_step"})


def test_the_on_arm_carries_the_test_arm_property(capture: Mock) -> None:
    task_analytics.track_expert_task_created(task=_task(), group="on")

    _, properties, _ = _sent(capture)
    _has(properties, {"tasks_group": "on", ARM: "on"})


def test_an_otto_task_has_no_expert(capture: Mock) -> None:
    task_analytics.track_expert_task_created(task=_task(expert_id=None), group="flag")

    _, properties, _ = _sent(capture)
    assert properties["owner"] == "otto"
    assert "expert_id" not in properties


def test_waiting_started(capture: Mock) -> None:
    task = _task(status=ExpertTaskStatus.NEEDS_YOU)

    task_analytics.track_expert_task_waiting_started(
        task=task, group="flag", waiting_for="question", new_ask=False
    )

    event, properties, _ = _sent(capture)
    assert event == "expert_task_waiting_started"
    _has(properties, _common(status="needs_you", waiting_for="question"))
    assert properties["new_ask"] is False
    assert properties["$insert_id"] == "task-1:3:needs_you"


@pytest.mark.parametrize("surface", ["chat", "home"])
def test_a_question_answered(capture: Mock, surface: TaskAnswerSurface) -> None:
    task_analytics.track_expert_task_question_answered(
        task=_task(), group="flag", surface=surface
    )

    event, properties, _ = _sent(capture)
    assert event == "expert_task_answered"
    _has(
        properties,
        {
            "answer_kind": "question",
            "surface": surface,
            "decision": "replied",
            "seconds_from_start": 300,
        },
    )
    assert properties["$insert_id"] == "task-1:3:answered"


@pytest.mark.parametrize(
    "approved, declined, decision",
    [(2, 1, "mixed"), (3, 0, "approved"), (0, 2, "declined")],
)
def test_approvals_answered(
    capture: Mock, approved: int, declined: int, decision: str
) -> None:
    task_analytics.track_expert_task_approvals_answered(
        task=_task(),
        group="flag",
        surface="home",
        approved=approved,
        declined=declined,
        answered_at=START + timedelta(hours=1),
        dedup_key="task-1:answered:abc",
    )

    event, properties, _ = _sent(capture)
    assert event == "expert_task_answered"
    _has(
        properties,
        {
            "answer_kind": "approval",
            "surface": "home",
            "decision": decision,
            "approved": approved,
            "declined": declined,
            "seconds_from_start": 3600,
        },
    )
    assert properties["$insert_id"] == "task-1:answered:abc"


def test_finished_counts_time_steps_and_results(capture: Mock) -> None:
    task = _task(
        status=ExpertTaskStatus.DONE,
        finished_at=START + timedelta(minutes=90),
        steps=[ExpertTaskStep(name="One", state="done")] * 3,
        result=ExpertTaskResult(
            summary="Booked it",
            files=[ExpertTaskFile(id="f1", name="trip.pdf")],
            sent=8,
            not_sent=1,
            failed=1,
            unconfirmed=2,
        ),
    )

    task_analytics.track_expert_task_finished(
        task=task, group="flag", reason="jev_finished", decided_by_level=2
    )

    event, properties, _ = _sent(capture)
    assert event == "expert_task_finished"
    _has(
        properties,
        _common(
            status="done",
            seconds_from_start=5400,
            steps_total=3,
            steps_done=3,
            files=1,
            sent=8,
            not_sent=1,
            failed=1,
            unconfirmed=2,
            reason="jev_finished",
            decided_by_level=2,
        ),
    )
    assert properties["$insert_id"] == "task-1:3:finished"


def test_stuck(capture: Mock) -> None:
    task_analytics.track_expert_task_stuck(
        task=_task(status=ExpertTaskStatus.STUCK), group="flag", reason="failed"
    )

    event, properties, _ = _sent(capture)
    assert event == "expert_task_stuck"
    _has(properties, {"reason": "failed", "steps_total": 2, "steps_done": 1})
    assert properties["$insert_id"] == "task-1:3:stuck"


def test_cancelled(capture: Mock) -> None:
    task_analytics.track_expert_task_cancelled(
        task=_task(status=ExpertTaskStatus.CANCELLED),
        group="flag",
        reason="untracked",
        from_status="needs_you",
    )

    event, properties, _ = _sent(capture)
    assert event == "expert_task_cancelled"
    _has(properties, {"reason": "untracked", "from_status": "needs_you"})
    assert properties["$insert_id"] == "task-1:3:cancelled"


def test_next_step_offered_and_accepted(capture: Mock) -> None:
    task_analytics.track_expert_task_next_step_offered(
        task=_task(), group="flag", is_recurring=True
    )
    task_analytics.track_expert_task_next_step_accepted(
        task=_task(version=4), group="flag", is_recurring=False, surface="home"
    )

    offered, accepted = (call.kwargs for call in capture.call_args_list)
    assert offered["event"] == "expert_task_next_step_offered"
    assert offered["properties"]["is_recurring"] is True
    assert offered["properties"]["$insert_id"] == "task-1:3:next_step_offered"
    assert accepted["event"] == "expert_task_next_step_accepted"
    _has(accepted["properties"], {"is_recurring": False, "surface": "home"})
    assert accepted["properties"]["$insert_id"] == "task-1:4:next_step_accepted"


def test_email_sent(capture: Mock) -> None:
    task_email_analytics.track_expert_task_email_sent(
        user_id="user-1",
        group="on",
        task_id="task-1",
        expert_id=None,
        origin=ExpertTaskOrigin.TODO_LIST,
        kind="needs_you",
        email_id="email-1",
        tasks_in_email=4,
        position=3,
        listed=False,
    )

    event, properties, _ = _sent(capture)
    assert event == "expert_task_email_sent"
    _has(
        properties,
        {
            "task_id": "task-1",
            "owner": "otto",
            "origin": "todo_list",
            "kind": "needs_you",
            "email_id": "email-1",
            "tasks_in_email": 4,
            "position": 3,
            "listed": False,
            "tasks_group": "on",
            ARM: "on",
        },
    )
    assert properties["$insert_id"] == "email-1:task-1"


def test_email_opened_at_a_task_and_at_home(capture: Mock) -> None:
    task_email_analytics.track_expert_task_email_opened(
        user_id="user-1", group="flag", task=_task(), email_id="e1", link="task"
    )
    task_email_analytics.track_expert_task_email_opened(
        user_id="user-1", group="flag", task=None, email_id="e1", link="button"
    )

    at_task, at_home = (call.kwargs["properties"] for call in capture.call_args_list)
    _has(at_task, _common(email_id="e1", link="task", opened="task"))
    assert at_task["$insert_id"] == "e1:task-1"
    _has(at_home, {"email_id": "e1", "link": "button", "opened": "home"})
    assert "task_id" not in at_home
    assert at_home["$insert_id"] == "e1:home"


@pytest.mark.parametrize(
    "value, expected",
    [("question", "question"), ("Book my flight to Paris", "other"), (None, "other")],
)
def test_a_word_from_storage_is_kept_only_when_known(value, expected) -> None:
    assert task_analytics.one_of(value, task_analytics.WAITING_FOR) == expected


def test_an_opening_question_closed_quietly_has_its_own_cancel_reason() -> None:
    assert (
        task_analytics.one_of("setup_closed", task_analytics.CANCEL_REASONS)
        == "setup_closed"
    )


@pytest.mark.parametrize(
    "value, expected",
    [("home", "home"), ("email", "email"), ("Slack", "other"), (None, "other")],
)
def test_where_an_answer_was_given_is_a_known_place_or_other(value, expected) -> None:
    assert task_analytics.one_of(value, task_analytics.SURFACES) == expected


async def test_with_no_posthog_key_the_group_is_never_read(monkeypatch) -> None:
    monkeypatch.setattr(posthog_client, "get_posthog_client", lambda: None)
    group = AsyncMock(return_value="flag")
    monkeypatch.setattr(task_analytics, "tasks_group", group)

    assert await task_analytics.analytics_group("user-1") is None
    group.assert_not_awaited()


@pytest.mark.parametrize("group", ["on", "flag", None])
async def test_the_group_events_are_sent_with(capture, monkeypatch, group) -> None:
    monkeypatch.setattr(task_analytics, "tasks_group", AsyncMock(return_value=group))

    assert await task_analytics.analytics_group("user-1") == group


async def test_a_slow_or_failing_group_read_is_no_group(capture, monkeypatch) -> None:
    async def never_answers(_: str) -> str:
        await asyncio.Event().wait()
        return "flag"

    monkeypatch.setattr(task_analytics, "GROUP_READ_TIMEOUT_S", 0.01)
    monkeypatch.setattr(task_analytics, "tasks_group", never_answers)
    assert await task_analytics.analytics_group("user-1") is None

    broken = AsyncMock(side_effect=ConnectionError("database down"))
    monkeypatch.setattr(task_analytics, "tasks_group", broken)
    assert await task_analytics.analytics_group("user-1") is None
