"""A reset cancels the open tasks of the chats it archives, while tasks are
on, against the real Postgres."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatSession

from backend.api.features.experts import reset
from backend.copilot.tasks import gating
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    task_draft,
    task_user,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture
def tasks_on(mocker):
    return mocker.patch.object(gating, "tasks_enabled", return_value=True)


async def _archived_chat_with_a_task(user_id: str) -> tuple[str, str]:
    expert_id = await new_expert(user_id)
    chat_id = await new_chat(user_id, expert_id)
    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat_id, expert_id=expert_id)
    )
    await ChatSession.prisma().update(
        where={"id": chat_id}, data={"archivedAt": datetime.now(UTC)}
    )
    return expert_id, task.id


async def test_a_reset_cancels_the_tasks_of_the_chats_it_archived(
    user_id, tasks_on
):
    expert_id, task_id = await _archived_chat_with_a_task(user_id)

    cancelled = await reset._cancel_tasks(user_id, expert_id)

    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert cancelled == 1
    assert task is not None and task.status == ExpertTaskStatus.CANCELLED
    events = await expert_tasks.list_task_events(task_id, user_id)
    assert events[-1].kind == "cancelled"
    assert events[-1].data["reason"] == "expert_reset"


async def test_with_tasks_off_a_reset_reads_no_task(user_id, mocker):
    mocker.patch.object(gating, "tasks_enabled", return_value=False)
    store = mocker.patch.object(reset, "expert_tasks_db")
    expert_id, task_id = await _archived_chat_with_a_task(user_id)

    assert await reset._cancel_tasks(user_id, expert_id) == 0

    store.assert_not_called()
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None and task.status == ExpertTaskStatus.WORKING


async def test_a_task_store_that_fails_never_fails_the_reset(
    user_id, tasks_on, mocker
):
    broken = MagicMock(cancel_chat_tasks=AsyncMock(side_effect=RuntimeError("x")))
    mocker.patch.object(reset, "expert_tasks_db", return_value=broken)
    expert_id, _ = await _archived_chat_with_a_task(user_id)

    assert await reset._cancel_tasks(user_id, expert_id) == 0
    broken.cancel_chat_tasks.assert_awaited_once()
