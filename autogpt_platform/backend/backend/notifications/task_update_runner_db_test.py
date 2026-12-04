"""Otto's task email against the real Postgres: when it is sent, what it
carries, and that each task state is told about once."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus, NotificationType
from prisma.models import ChatMessage, ExpertTask

from backend.data import expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    task_draft,
    task_user,
)
from backend.data.expert_task_models import ExpertTaskChanges, ExpertTaskResult
from backend.data.notifications import NotificationResult, PassWorkKind
from backend.notifications import task_update_runner

pytestmark = pytest.mark.asyncio(loop_scope="session")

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


async def _task(
    user_id: str,
    status: ExpertTaskStatus,
    *,
    minutes_ago: float = 30,
    waiting_on: str | None = None,
    summary: str | None = None,
    title: str = "Plan the trip",
    expert_id: str | None = None,
) -> str:
    chat = await new_chat(user_id, expert_id)
    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat, expert_id=expert_id, title=title)
    )
    result = ExpertTaskResult(summary=summary) if summary is not None else None
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(status=status, waiting_on=waiting_on, result=result),
        events=[],
    )
    await _changed(task.id, minutes_ago)
    return task.id


async def _changed(task_id: str, minutes_ago: float) -> None:
    await ExpertTask.prisma().update(
        where={"id": task_id}, data={"updatedAt": _NOW - timedelta(minutes=minutes_ago)}
    )


async def _send(user_id: str) -> bool:
    return await task_update_runner.send_task_update(user_id, _NOW)


def _emails(queue: AsyncMock) -> list:
    return [call.args[0] for call in queue.await_args_list]


async def test_a_task_that_needs_you_is_emailed_once(user_id, queued):
    expert = await new_expert(user_id)
    task_id = await _task(
        user_id,
        ExpertTaskStatus.NEEDS_YOU,
        waiting_on="Your OK on the first email",
        expert_id=expert,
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


async def test_a_finished_task_with_a_result_is_emailed_once(user_id, queued):
    await _task(user_id, ExpertTaskStatus.DONE, summary="20 agencies found")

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
    task_id = await _task(user_id, ExpertTaskStatus.NEEDS_YOU, waiting_on="A date")
    assert await _send(user_id) is True

    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(
            status=ExpertTaskStatus.DONE, result=ExpertTaskResult(summary="Booked")
        ),
        events=[],
    )
    await _changed(task_id, 30)

    assert await _send(user_id) is True
    assert [e.data.tasks[0].kind for e in _emails(queued)] == ["needs_you", "ready"]


async def test_nothing_is_sent_while_the_person_is_chatting(user_id, queued):
    await _task(user_id, ExpertTaskStatus.NEEDS_YOU)
    chat = await new_chat(user_id)
    await ChatMessage.prisma().create(
        data={"sessionId": chat, "role": "user", "content": "Hi", "sequence": 0}
    )

    assert await _send(user_id) is False
    queued.assert_not_awaited()

    later = _NOW + timedelta(hours=1)
    assert await task_update_runner.send_task_update(user_id, later) is True


async def test_nothing_is_sent_inside_the_quiet_period(user_id, queued):
    await _task(user_id, ExpertTaskStatus.NEEDS_YOU, minutes_ago=2)

    assert await _send(user_id) is False
    queued.assert_not_awaited()


async def test_several_tasks_go_in_one_email_most_urgent_first(user_id, queued):
    await _task(
        user_id, ExpertTaskStatus.DONE, summary="A", title="Old result", minutes_ago=90
    )
    await _task(user_id, ExpertTaskStatus.NEEDS_YOU, title="New ask", minutes_ago=20)
    await _task(
        user_id, ExpertTaskStatus.DONE, summary="B", title="New result", minutes_ago=15
    )
    await _task(user_id, ExpertTaskStatus.NEEDS_YOU, title="Old ask", minutes_ago=60)

    assert await _send(user_id) is True

    [email] = _emails(queued)
    assert [t.title for t in email.data.tasks] == [
        "Old ask",
        "New ask",
        "Old result",
        "New result",
    ]


async def test_nothing_is_read_or_sent_for_an_account_with_tasks_off(user_id):
    await _task(user_id, ExpertTaskStatus.NEEDS_YOU)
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
    await _task(user_id, ExpertTaskStatus.NEEDS_YOU)
    with patch.object(
        task_update_runner,
        "queue_notification_async",
        AsyncMock(return_value=NotificationResult(success=False)),
    ), pytest.raises(RuntimeError):
        await _send(user_id)


async def test_the_pass_hands_out_one_piece_of_work_per_account(user_id):
    async with task_user() as other, task_user() as idle:
        await _task(user_id, ExpertTaskStatus.NEEDS_YOU)
        await _task(other, ExpertTaskStatus.DONE, summary="Done")
        await _task(other, ExpertTaskStatus.NEEDS_YOU)
        await _task(idle, ExpertTaskStatus.WORKING)
        with patch.object(
            task_update_runner, "queue_pass_work", AsyncMock()
        ) as publish:
            await task_update_runner.send_due_task_updates()

    published = [c.args[1] for c in publish.await_args_list]
    assert sorted(u for u in published if u in (user_id, other, idle)) == sorted(
        [user_id, other]
    )
    assert {c.args[0] for c in publish.await_args_list} == {
        PassWorkKind.TASK_UPDATE.value
    }
