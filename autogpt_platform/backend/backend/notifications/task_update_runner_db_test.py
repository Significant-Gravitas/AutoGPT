"""Otto's task email against the real Postgres: when it is sent, what it
carries, and that what a task holds is told about once."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus, NotificationType
from prisma.models import ChatMessage, ExpertTaskEvent

from backend.copilot.tasks.facts import RowFacts, TaskFacts
from backend.copilot.tasks.level1 import derive, task_changes
from backend.data import expert_tasks
from backend.data.expert_task_email_fixtures import (
    enter,
    move_back,
    park_card,
    task_in,
)
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user
from backend.data.expert_task_models import ExpertTaskResult
from backend.data.notifications import NotificationResult, PassWorkKind
from backend.notifications import task_update_runner

pytestmark = pytest.mark.asyncio(loop_scope="session")

S = ExpertTaskStatus
_NOW = datetime.now(UTC)


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture
def tasks_on():
    with patch.object(
        task_update_runner, "tasks_enabled", AsyncMock(return_value=True)
    ) as switch:
        yield switch


@pytest.fixture
def queued(tasks_on):
    with patch.object(
        task_update_runner,
        "queue_notification_async",
        AsyncMock(return_value=NotificationResult(success=True)),
    ) as queue:
        yield queue


async def _task(user_id: str, status: ExpertTaskStatus, **fields) -> str:
    return await task_in(user_id, status, now=_NOW, **fields)


async def _send(user_id: str, now: datetime = _NOW) -> bool:
    return await task_update_runner.send_task_update(user_id, now)


def _emails(queue: AsyncMock) -> list:
    return [call.args[0] for call in queue.await_args_list]


async def test_a_task_that_needs_you_is_emailed_once(user_id, queued):
    expert = await new_expert(user_id)
    task_id = await _task(
        user_id, S.NEEDS_YOU, waiting_on="Your OK on the first email", expert_id=expert
    )

    assert await _send(user_id) is True
    assert await _send(user_id) is False

    [email] = _emails(queued)
    assert (email.type, email.user_id) == (NotificationType.TASK_UPDATE, user_id)
    [task] = email.data.tasks
    assert (task.kind, task.expert, task.waiting_on) == (
        "needs_you",
        "Scout",
        "Your OK on the first email",
    )
    assert task.url.endswith(f"#task-{task_id}")
    assert email.data.task_ids == [task_id]


async def test_the_emails_id_is_kept_with_what_it_told_and_carried_by_its_links(
    user_id, queued
):
    """The id the email's links carry is the one its sent records hold, so
    an open from it can be checked against the person it went to."""
    task_id = await _task(user_id, S.NEEDS_YOU, waiting_on="Your answer")

    assert await _send(user_id) is True

    [email] = _emails(queued)
    email_id = email.data.email_id
    assert email_id and f"email={email_id}" in email.data.tasks[0].url
    assert email.data.queued_at == _NOW
    [record] = await ExpertTaskEvent.prisma().find_many(
        where={"taskId": task_id, "kind": "email_sent"}
    )
    assert record.data["email_id"] == email_id


async def test_a_finished_task_with_a_result_is_emailed_once(user_id, queued):
    await _task(user_id, S.DONE, result=ExpertTaskResult(summary="20 agencies found"))

    assert await _send(user_id) is True
    assert await _send(user_id) is False

    [email] = _emails(queued)
    [task] = email.data.tasks
    assert (task.kind, task.expert, task.summary) == (
        "ready",
        None,
        "20 agencies found",
    )


async def test_a_task_is_emailed_again_once_its_state_changes(user_id, queued):
    task_id = await _task(user_id, S.NEEDS_YOU, waiting_on="A date")
    assert await _send(user_id) is True

    await enter(task_id, user_id, S.DONE, result=ExpertTaskResult(summary="Booked"))
    await move_back(task_id, _NOW - timedelta(minutes=30))

    assert await _send(user_id) is True
    assert [e.data.tasks[0].kind for e in _emails(queued)] == ["needs_you", "ready"]


async def test_nothing_is_sent_while_the_person_is_chatting(user_id, queued):
    await _task(user_id, S.NEEDS_YOU)
    chat = await new_chat(user_id)
    await ChatMessage.prisma().create(
        data={"sessionId": chat, "role": "user", "content": "Hi", "sequence": 0}
    )

    assert await _send(user_id) is False
    queued.assert_not_awaited()

    assert await _send(user_id, _NOW + timedelta(hours=1)) is True


async def test_nothing_is_sent_inside_the_quiet_period(user_id, queued):
    await _task(user_id, S.NEEDS_YOU, entered_minutes_ago=2)

    assert await _send(user_id) is False
    queued.assert_not_awaited()


async def test_tasks_due_minutes_apart_go_out_in_one_email(user_id, queued):
    """A is due at 10:00 and B at 10:04: nothing at 10:01, one email with both
    at 10:05, with _NOW as 10:05 and a quiet period of 10 minutes."""
    await _task(user_id, S.NEEDS_YOU, title="A", entered_minutes_ago=15)
    await _task(
        user_id,
        S.DONE,
        title="B",
        result=ExpertTaskResult(summary="Ready"),
        entered_minutes_ago=11,
    )

    assert await _send(user_id, _NOW - timedelta(minutes=4)) is False
    assert await _send(user_id) is True

    [email] = _emails(queued)
    assert [t.title for t in email.data.tasks] == ["A", "B"]


async def _keeper_finds_approvals_waiting(
    task_id: str, user_id: str, waiting: int
) -> None:
    """The keeper's write after a turn that parked another approval card on
    the task, through level 1 as the keeper makes it."""
    await park_card(task_id, user_id)
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    facts = TaskFacts(
        outcome="completed",
        paused=False,
        archived=False,
        question_open=False,
        waiting_approvals=waiting,
        scheduled=False,
        status=task.status,
        steps=task.steps,
        result=task.result,
        waiting_on=task.waiting_on,
        rows=RowFacts(fresh=True),
    )
    decision = derive(facts)
    assert decision is not None
    changes, events = task_changes(
        facts,
        decision,
        turn_id="turn-2",
        last_sequence=task.last_sequence + 1,
        now=datetime.now(UTC),
    )
    assert await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=changes,
        events=events,
    )


async def test_another_approval_on_a_told_task_waits_its_own_quiet_period(
    user_id, queued
):
    """Approvals parked minutes apart on a task already emailed are not one
    email each: each new card is news from when it was parked, and the
    account waits for its newest news, a task that started waiting meanwhile
    included."""
    first = await _task(
        user_id,
        S.NEEDS_YOU,
        title="First",
        waiting_on="Your OK on 1 action",
        entered_minutes_ago=60,
    )
    assert await _send(user_id) is True
    second = await _task(
        user_id,
        S.NEEDS_YOU,
        title="Second",
        waiting_on="Your answer",
        entered_minutes_ago=1,
        origin_ref="call-2",
    )

    await _keeper_finds_approvals_waiting(first, user_id, 2)
    assert await _send(user_id, datetime.now(UTC)) is False
    await _keeper_finds_approvals_waiting(first, user_id, 3)
    later = datetime.now(UTC)
    assert await _send(user_id, later) is False

    assert await _send(user_id, later + timedelta(minutes=11)) is True
    assert await _send(user_id, later + timedelta(minutes=12)) is False
    emails = _emails(queued)
    assert len(emails) == 2
    assert set(emails[1].data.task_ids) == {first, second}
    told = {t.title: t.waiting_on for t in emails[1].data.tasks}
    assert told == {"First": "Your OK on 3 actions (2 new)", "Second": "Your answer"}


async def test_several_tasks_go_in_one_email_most_urgent_first(user_id, queued):
    await _task(
        user_id,
        S.DONE,
        result=ExpertTaskResult(summary="A"),
        title="Old result",
        entered_minutes_ago=90,
    )
    await _task(user_id, S.NEEDS_YOU, title="New ask", entered_minutes_ago=20)
    await _task(
        user_id,
        S.DONE,
        result=ExpertTaskResult(summary="B"),
        title="New result",
        entered_minutes_ago=15,
    )
    await _task(user_id, S.NEEDS_YOU, title="Old ask", entered_minutes_ago=60)

    assert await _send(user_id) is True

    [email] = _emails(queued)
    assert [t.title for t in email.data.tasks] == [
        "Old ask",
        "New ask",
        "Old result",
        "New result",
    ]


async def test_nothing_is_read_or_sent_for_an_account_with_tasks_off(user_id):
    await _task(user_id, S.NEEDS_YOU)
    reads = MagicMock()
    with patch.object(
        task_update_runner, "tasks_enabled", AsyncMock(return_value=False)
    ), patch.object(task_update_runner, "expert_tasks_db", reads), patch.object(
        task_update_runner, "queue_notification_async", AsyncMock()
    ) as queue:
        assert await _send(user_id) is False

    reads.assert_not_called()
    queue.assert_not_awaited()


async def test_a_failed_hand_off_raises_so_the_consumer_knows(user_id, tasks_on):
    await _task(user_id, S.NEEDS_YOU)
    with patch.object(
        task_update_runner,
        "queue_notification_async",
        AsyncMock(return_value=NotificationResult(success=False)),
    ), pytest.raises(RuntimeError):
        await _send(user_id)


async def test_the_pass_hands_out_one_piece_of_work_per_due_account(user_id):
    async with task_user() as other, task_user() as idle:
        await _task(user_id, S.NEEDS_YOU)
        await _task(other, S.DONE, result=ExpertTaskResult(summary="Done"))
        await _task(other, S.NEEDS_YOU, title="two")
        await _task(idle, S.WORKING)
        with patch.object(
            task_update_runner, "tasks_may_be_on", return_value=True
        ), patch.object(task_update_runner, "queue_pass_work", AsyncMock()) as publish:
            await task_update_runner.send_due_task_updates()

    published = [c.args[1] for c in publish.await_args_list]
    assert sorted(u for u in published if u in (user_id, other, idle)) == sorted(
        [user_id, other]
    )
    assert {c.args[0] for c in publish.await_args_list} == {
        PassWorkKind.TASK_UPDATE.value
    }


async def test_with_tasks_off_for_everyone_the_pass_reads_nothing(user_id):
    await _task(user_id, S.NEEDS_YOU)
    reads = MagicMock()
    with patch.object(
        task_update_runner, "tasks_may_be_on", return_value=False
    ), patch.object(task_update_runner, "expert_tasks_db", reads), patch.object(
        task_update_runner, "queue_pass_work", AsyncMock()
    ) as publish:
        await task_update_runner.send_due_task_updates()

    reads.assert_not_called()
    publish.assert_not_awaited()
