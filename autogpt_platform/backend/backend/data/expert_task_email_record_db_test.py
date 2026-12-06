"""``data.expert_task_emails`` against the real Postgres: the record that an
email told a task, written once under the task's lock and only for the state
its worker read, the accounts whose email is due, and whether the person is
here."""

import asyncio
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatMessage, ChatSession, ExpertTaskEvent

from backend.data import expert_task_emails, expert_tasks
from backend.data.expert_task_email_fixtures import (
    ask_again,
    enter,
    move_back,
    task_in,
    window,
)
from backend.data.expert_task_fixtures import new_chat, task_user
from backend.data.expert_task_models import ExpertTaskChanges, ExpertTaskResult

pytestmark = pytest.mark.asyncio(loop_scope="session")

S = ExpertTaskStatus
_NOW = datetime.now(UTC)


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


async def _task(
    user_id: str, status: ExpertTaskStatus, *, now: datetime = _NOW, **fields
) -> str:
    return await task_in(user_id, status, now=now, **fields)


async def _due(user_id: str, now: datetime = _NOW):
    return await expert_task_emails.list_due_task_emails(user_id, window(now))


async def _record(user_id: str, due) -> list:
    return await expert_task_emails.record_task_emails_sent(
        user_id, [d.sent() for d in due], window(_NOW)
    )


async def test_an_emailed_state_is_not_due_until_the_task_is_asked_anew(user_id):
    task_id = await _task(user_id, S.NEEDS_YOU, waiting_on="The refund amount")
    [due] = await _due(user_id)

    recorded = await _record(user_id, [due])

    assert [r.task_id for r in recorded] == [task_id]
    assert await _due(user_id) == []
    assert await _record(user_id, [due]) == []
    events = await expert_tasks.list_task_events(task_id, user_id)
    assert events[-1].kind == "email_sent"
    assert events[-1].data == {"items": due.items, "status": "NEEDS_YOU"}

    await ask_again(task_id, user_id, "The refund amount and the order")
    asked = datetime.now(UTC)

    assert await _due(user_id, asked) == []
    [again] = await _due(user_id, asked + timedelta(minutes=11))
    assert again.task_id == task_id
    assert again.state_key != due.state_key


async def test_a_state_the_task_left_after_it_was_read_is_never_recorded(user_id):
    """Worker A reads the task while it needs the person and stalls; worker B
    tells the person about it; the task finishes. A must not record (and
    email) the old state, though its email_sent is older than the change."""
    task_id = await _task(user_id, S.NEEDS_YOU, waiting_on="Your answer")
    [read_by_a] = await _due(user_id)
    [read_by_b] = await _due(user_id)
    assert [r.task_id for r in await _record(user_id, [read_by_b])] == [task_id]

    await enter(task_id, user_id, S.DONE, result=ExpertTaskResult(summary="ok"))
    await move_back(task_id, _NOW - timedelta(minutes=30))

    assert await _record(user_id, [read_by_a]) == []
    told = await ExpertTaskEvent.prisma().count(
        where={"taskId": task_id, "kind": "email_sent"}
    )
    assert told == 1
    [now_due] = await _due(user_id)
    assert now_due.status == S.DONE


async def test_a_state_changed_since_it_was_read_is_not_recorded(user_id):
    task_id = await _task(user_id, S.NEEDS_YOU, waiting_on="A date")
    [read] = await _due(user_id)
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(waiting_on="A date and a time"),
        events=[],
    )

    assert await _record(user_id, [read]) == []


async def test_of_writers_recording_one_state_at_once_only_one_gets_it(user_id):
    await _task(user_id, S.NEEDS_YOU)
    [due] = await _due(user_id)

    results = await asyncio.gather(*(_record(user_id, [due]) for _ in range(8)))

    assert sorted(len(r) for r in results) == [0] * 7 + [1]
    events = await expert_tasks.list_task_events(due.task_id, user_id)
    assert [e.kind for e in events].count("email_sent") == 1


async def test_the_email_record_is_only_written_for_the_users_own_tasks(user_id):
    await _task(user_id, S.NEEDS_YOU)
    [due] = await _due(user_id)
    async with task_user() as other:
        assert await _record(other, [due]) == []

    assert [d.task_id for d in await _due(user_id)] == [due.task_id]


async def test_accounts_whose_email_is_due_are_listed_in_pages(user_id):
    async with task_user() as second, task_user() as idle, task_user() as settling:
        await _task(user_id, S.NEEDS_YOU)
        await _task(second, S.NEEDS_YOU)
        await _task(second, S.NEEDS_YOU, origin_ref="call-2")
        await _task(idle, S.WORKING)
        await _task(settling, S.NEEDS_YOU, entered_minutes_ago=2)
        ours = (user_id, second, idle, settling)

        listed: list[str] = []
        cursor: str | None = None
        while True:
            page = await expert_task_emails.list_task_email_users(
                window(_NOW), after_user_id=cursor, limit=1
            )
            if not page:
                break
            listed += page
            cursor = page[-1]

    assert [u for u in listed if u in ours] == sorted([user_id, second])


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
