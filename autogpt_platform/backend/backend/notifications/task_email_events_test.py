"""The task email's sent event: once the email has really gone, one
``expert_task_email_sent`` per task it told the person about, keyed by the
email's own id so a redelivery is the same event."""

import asyncio
from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest

from backend.data.notifications import TaskEmailTold, TaskUpdateData, TaskUpdateItem
from backend.notifications import task_update_runner
from backend.util import task_analytics
from backend.util.task_analytics_fixtures import (
    capture_events,
    sent,
    switch_tasks,
    task_events,
)

pytestmark = pytest.mark.asyncio

_EMAIL = TaskUpdateData(
    tasks=[
        TaskUpdateItem(
            kind="needs_you",
            title="Quote follow-ups",
            expert="Max",
            url="https://platform.example/copilot?sessionId=c1#task-t1",
        )
    ],
    more_ready=1,
    task_ids=["t1", "t2"],
    email_id="email-1",
    queued_at=datetime(2026, 12, 4, 23, 59, tzinfo=UTC),
    told=[
        TaskEmailTold(
            task_id="t1", expert_id="expert-1", origin="SCHEDULE", kind="needs_you"
        ),
        TaskEmailTold(task_id="t2", origin="TODO_LIST", kind="ready"),
    ],
)


_BASE = ("environment", "source")


def _own(properties: dict) -> dict:
    """The event's own properties, without the ones every event carries."""
    return {k: v for k, v in properties.items() if k not in _BASE}


@pytest.fixture
def capture(monkeypatch: pytest.MonkeyPatch) -> Mock:
    switch_tasks(monkeypatch, on=True)
    return capture_events(monkeypatch)


async def test_each_task_the_email_told_is_sent_once_with_the_emails_id(capture):
    await task_update_runner.on_task_email_sent("user-1", _EMAIL)

    events = sent(capture, "expert_task_email_sent")
    assert [e.pop("$insert_id") for e in events] == ["email-1:t1", "email-1:t2"]
    assert [_own(e) for e in events] == [
        {
            "task_id": "t1",
            "expert_id": "expert-1",
            "owner": "expert",
            "origin": "schedule",
            "kind": "needs_you",
            "email_id": "email-1",
            "tasks_in_email": 2,
            "position": 0,
            "listed": True,
            "tasks_group": "flag",
        },
        {
            "task_id": "t2",
            "owner": "otto",
            "origin": "todo_list",
            "kind": "ready",
            "email_id": "email-1",
            "tasks_in_email": 2,
            "position": 1,
            "listed": False,
            "tasks_group": "flag",
        },
    ]
    assert [call.kwargs["distinct_id"] for call in capture.call_args_list] == [
        "user-1",
        "user-1",
    ]


async def test_a_redelivered_email_sends_the_same_events_again(capture):
    await task_update_runner.on_task_email_sent("user-1", _EMAIL)
    first = [call.kwargs["uuid"] for call in capture.call_args_list]
    capture.reset_mock()

    await task_update_runner.on_task_email_sent("user-1", _EMAIL)

    assert [call.kwargs["uuid"] for call in capture.call_args_list] == first
    assert all(first) and len(set(first)) == 2


async def test_each_event_is_dated_when_the_email_was_queued(capture):
    """A redelivery after midnight still merges with the first send: PostHog
    merges a dedup key only within one day, so the time is the email's own."""
    await task_update_runner.on_task_email_sent("user-1", _EMAIL)

    assert [call.kwargs["timestamp"] for call in capture.call_args_list] == [
        _EMAIL.queued_at,
        _EMAIL.queued_at,
    ]


async def test_the_test_arm_is_named_on_each_event(
    capture, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(task_analytics, "tasks_group", AsyncMock(return_value="on"))

    await task_update_runner.on_task_email_sent("user-1", _EMAIL)

    for event in sent(capture, "expert_task_email_sent"):
        assert event["tasks_group"] == "on"
        assert event["$feature/expert-tasks-test"] == "on"


async def test_nothing_is_sent_for_an_account_with_tasks_off(
    monkeypatch: pytest.MonkeyPatch,
):
    switch_tasks(monkeypatch, on=False)
    capture = capture_events(monkeypatch)

    await task_update_runner.on_task_email_sent("user-1", _EMAIL)

    assert task_events(capture) == []


async def test_with_no_posthog_key_the_group_is_not_even_asked(
    monkeypatch: pytest.MonkeyPatch,
):
    switch_tasks(monkeypatch, on=True)
    group = AsyncMock(return_value="flag")
    monkeypatch.setattr(task_analytics, "tasks_group", group)

    await task_update_runner.on_task_email_sent("user-1", _EMAIL)

    group.assert_not_awaited()


async def test_an_email_queued_before_it_had_an_id_sends_nothing(capture):
    older = _EMAIL.model_copy(update={"email_id": "", "told": []})

    await task_update_runner.on_task_email_sent("user-1", older)

    assert task_events(capture) == []


async def test_a_slow_group_read_gives_up_without_raising(
    capture, monkeypatch: pytest.MonkeyPatch
):
    async def slow(_: str) -> str:
        await asyncio.Event().wait()
        return "flag"

    monkeypatch.setattr(task_analytics, "tasks_group", slow)
    monkeypatch.setattr(task_analytics, "GROUP_READ_TIMEOUT_S", 0.01)

    await task_update_runner.on_task_email_sent("user-1", _EMAIL)

    assert task_events(capture) == []
