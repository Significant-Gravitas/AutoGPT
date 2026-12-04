"""``data.expert_task_emails`` against the real Postgres: which task states are
still to be emailed, and the record that one was."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatMessage, ChatSession, ExpertTask

from backend.data import expert_task_emails, expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    task_draft,
    task_user,
)
from backend.data.expert_task_models import (
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskResult,
)
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")

_NOW = datetime.now(UTC)
_QUIET_SINCE = _NOW - timedelta(minutes=10)
_LOOKBACK = _NOW - timedelta(hours=48)


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


async def _task(
    user_id: str,
    *,
    status: ExpertTaskStatus,
    changed_minutes_ago: float = 30,
    waiting_on: str | None = None,
    result: ExpertTaskResult | None = None,
    session_id: str | None = None,
    expert_id: str | None = None,
    origin_ref: str = "call-1",
) -> str:
    chat = session_id or await new_chat(user_id, expert_id)
    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat, origin_ref=origin_ref, expert_id=expert_id)
    )
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(status=status, waiting_on=waiting_on, result=result),
        events=[],
    )
    await _changed_at(task.id, changed_minutes_ago)
    return task.id


async def _changed_at(task_id: str, minutes_ago: float) -> None:
    await ExpertTask.prisma().update(
        where={"id": task_id},
        data={"updatedAt": _NOW - timedelta(minutes=minutes_ago)},
    )


async def _due(user_id: str) -> list[expert_task_emails.TaskEmailDue]:
    return await expert_task_emails.list_due_task_emails(
        user_id, changed_after=_LOOKBACK, changed_before=_QUIET_SINCE
    )


async def test_a_task_that_needs_you_and_a_finished_one_are_due(user_id):
    expert = await new_expert(user_id)
    needs = await _task(
        user_id,
        status=ExpertTaskStatus.NEEDS_YOU,
        waiting_on="Your OK on the first email",
        expert_id=expert,
        changed_minutes_ago=40,
    )
    done = await _task(
        user_id,
        status=ExpertTaskStatus.DONE,
        result=ExpertTaskResult(summary="20 agencies found"),
        changed_minutes_ago=20,
    )

    due = await _due(user_id)

    assert [(d.task_id, d.status) for d in due] == [
        (needs, ExpertTaskStatus.NEEDS_YOU),
        (done, ExpertTaskStatus.DONE),
    ]
    assert (due[0].expert_name, due[0].waiting_on) == (
        "Scout",
        "Your OK on the first email",
    )
    assert due[1].expert_name is None
    assert due[1].result == ExpertTaskResult(summary="20 agencies found")
    assert all(d.state_key and d.user_id == user_id for d in due)


@pytest.mark.parametrize(
    "status, result",
    [
        (ExpertTaskStatus.WORKING, None),
        (ExpertTaskStatus.SCHEDULED, None),
        (ExpertTaskStatus.STUCK, None),
        (ExpertTaskStatus.CANCELLED, None),
        (ExpertTaskStatus.DONE, None),
    ],
)
async def test_other_states_and_a_finish_without_a_result_are_not_due(
    user_id, status, result
):
    await _task(user_id, status=status, result=result)

    assert await _due(user_id) == []


async def test_a_seen_result_is_not_due(user_id):
    task_id = await _task(
        user_id,
        status=ExpertTaskStatus.DONE,
        result=ExpertTaskResult(summary="Done"),
    )
    await ExpertTask.prisma().update(where={"id": task_id}, data={"seenAt": _NOW})
    await _changed_at(task_id, 30)

    assert await _due(user_id) == []


async def test_a_task_in_an_archived_chat_is_not_due(user_id):
    chat = await new_chat(user_id)
    await _task(user_id, status=ExpertTaskStatus.NEEDS_YOU, session_id=chat)
    await ChatSession.prisma().update(where={"id": chat}, data={"archivedAt": _NOW})

    assert await _due(user_id) == []


@pytest.mark.parametrize("minutes_ago", [5, 60 * 49])
async def test_a_task_changed_inside_the_quiet_period_or_before_the_lookback_waits(
    user_id, minutes_ago
):
    await _task(
        user_id, status=ExpertTaskStatus.NEEDS_YOU, changed_minutes_ago=minutes_ago
    )

    assert await _due(user_id) == []


async def test_an_emailed_state_is_not_due_until_it_changes(user_id):
    task_id = await _task(
        user_id, status=ExpertTaskStatus.NEEDS_YOU, waiting_on="The refund amount"
    )
    [due] = await _due(user_id)

    recorded = await expert_task_emails.record_task_emails_sent(user_id, [due.sent()])

    assert recorded == [due.sent()]
    assert await _due(user_id) == []
    assert await expert_task_emails.record_task_emails_sent(user_id, [due.sent()]) == []
    events = await expert_tasks.list_task_events(task_id, user_id)
    assert events[-1].kind == "email_sent"
    assert events[-1].data == {"state_key": due.state_key, "status": "NEEDS_YOU"}

    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(waiting_on="The refund amount and the order"),
        events=[],
    )
    await _changed_at(task_id, 30)

    [again] = await _due(user_id)
    assert again.task_id == task_id
    assert again.state_key != due.state_key


async def test_a_state_left_and_entered_again_is_due_again(user_id):
    task_id = await _task(
        user_id, status=ExpertTaskStatus.NEEDS_YOU, waiting_on="Your answer"
    )
    [first] = await _due(user_id)
    await expert_task_emails.record_task_emails_sent(user_id, [first.sent()])

    for status in (ExpertTaskStatus.WORKING, ExpertTaskStatus.NEEDS_YOU):
        task = await expert_tasks.get_expert_task(task_id, user_id)
        assert task is not None
        await expert_tasks.update_expert_task(
            task_id,
            user_id,
            expected_version=task.version,
            changes=ExpertTaskChanges(status=status),
            events=[
                ExpertTaskEventDraft(
                    kind="status_changed",
                    data={"from": task.status.value, "to": status.value},
                )
            ],
        )
    await _changed_at(task_id, 30)

    [again] = await _due(user_id)
    assert (again.task_id, again.state_key) == (task_id, first.state_key)
    assert await expert_task_emails.record_task_emails_sent(
        user_id, [again.sent()]
    ) == [again.sent()]
    assert await _due(user_id) == []


async def test_a_finished_task_is_due_again_with_a_new_result(user_id):
    task_id = await _task(
        user_id,
        status=ExpertTaskStatus.DONE,
        result=ExpertTaskResult(summary="First pass"),
    )
    [due] = await _due(user_id)
    await expert_task_emails.record_task_emails_sent(user_id, [due.sent()])
    await ExpertTask.prisma().update(
        where={"id": task_id},
        data={"result": SafeJson({"summary": "Second pass", "files": []})},
    )
    await _changed_at(task_id, 30)

    assert [d.task_id for d in await _due(user_id)] == [task_id]


async def test_the_email_record_is_only_written_for_the_users_own_tasks(user_id):
    await _task(user_id, status=ExpertTaskStatus.NEEDS_YOU)
    [due] = await _due(user_id)
    async with task_user() as other:
        recorded = await expert_task_emails.record_task_emails_sent(other, [due.sent()])

    assert recorded == []
    assert [d.task_id for d in await _due(user_id)] == [due.task_id]


async def test_of_writers_recording_one_state_at_once_only_one_gets_it(user_id):
    await _task(user_id, status=ExpertTaskStatus.NEEDS_YOU)
    [due] = await _due(user_id)

    results = await asyncio.gather(
        *(
            expert_task_emails.record_task_emails_sent(user_id, [due.sent()])
            for _ in range(8)
        )
    )

    assert sorted(len(r) for r in results) == [0] * 7 + [1]
    events = await expert_tasks.list_task_events(due.task_id, user_id)
    assert [e.kind for e in events].count("email_sent") == 1


async def test_users_with_due_tasks_are_listed_in_pages(user_id):
    async with task_user() as second, task_user() as idle:
        await _task(user_id, status=ExpertTaskStatus.NEEDS_YOU)
        await _task(second, status=ExpertTaskStatus.NEEDS_YOU)
        await _task(second, status=ExpertTaskStatus.NEEDS_YOU, origin_ref="call-2")
        await _task(idle, status=ExpertTaskStatus.WORKING)
        mine = sorted([user_id, second])

        listed: list[str] = []
        cursor: str | None = None
        while True:
            page = await expert_task_emails.list_task_email_users(
                changed_after=_LOOKBACK,
                changed_before=_QUIET_SINCE,
                after_user_id=cursor,
                limit=1,
            )
            if not page:
                break
            listed += page
            cursor = page[-1]

    assert [u for u in listed if u in (user_id, second, idle)] == mine


async def test_a_chat_message_from_the_person_marks_the_account_active(user_id):
    chat = await new_chat(user_id)
    since = datetime.now(UTC) - timedelta(minutes=10)
    assert not await expert_task_emails.sent_chat_message_since(user_id, since)

    await ChatMessage.prisma().create(
        data={"sessionId": chat, "role": "assistant", "content": "Hi", "sequence": 0}
    )
    assert not await expert_task_emails.sent_chat_message_since(user_id, since)

    await ChatMessage.prisma().create(
        data={"sessionId": chat, "role": "user", "content": "Go on", "sequence": 1}
    )
    await ChatSession.prisma().update(
        where={"id": chat}, data={"updatedAt": datetime.now(UTC)}
    )
    assert await expert_task_emails.sent_chat_message_since(user_id, since)
    assert not await expert_task_emails.sent_chat_message_since(
        user_id, datetime.now(UTC) + timedelta(minutes=1)
    )
