"""``delegate_to_expert`` against the real Postgres: work that never reached a
thread the tool opened leaves no task behind."""

import asyncio
from collections.abc import AsyncIterator, Coroutine
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from prisma.models import ChatSession as PrismaChatSession
from prisma.models import ExpertTask as PrismaExpertTask
from pytest_mock import MockerFixture

from backend.api.features.experts.models import Expert
from backend.copilot.model import ChatSession
from backend.copilot.sdk.session_waiter import TurnNotDispatched
from backend.copilot.tasks import early
from backend.copilot.tools import delegate_to_expert
from backend.copilot.tools.delegate_to_expert import run_delegated_turn
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user
from backend.data.tenancy import tenancy_for_new_row
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


async def _thread(user_id: str, parent_id: str, expert_id: str) -> str:
    """A thread *parent_id* opened for *expert_id*, as the tool opens one."""
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    row = await PrismaChatSession.prisma().create(
        data={
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "expertId": expert_id,
            "metadata": SafeJson({"delegated_by_session_id": parent_id}),
        }
    )
    return row.id


async def test_work_that_never_reached_its_thread_leaves_no_task(
    user_id: str, mocker: MockerFixture
):
    """The task start runs before the send and may finish first; when the
    send then fails (``TurnNotDispatched``) the thread is deleted, and its
    task with it (``ExpertTask.Session`` cascades)."""
    parent_id = await new_chat(user_id)
    expert_id = await new_expert(user_id)
    thread_id = await _thread(user_id, parent_id, expert_id)
    started: list[asyncio.Task[None]] = []

    def spawn(coro: Coroutine[Any, Any, None], *, name: str) -> asyncio.Task[None]:
        started.append(asyncio.create_task(coro, name=name))
        return started[-1]

    async def send_fails(**_kwargs: Any) -> None:
        await asyncio.gather(*started)
        tasks = await PrismaExpertTask.prisma().count(where={"sessionId": thread_id})
        assert tasks == 1, "the task must have started before the send failed"
        raise TurnNotDispatched("redis down")

    mocker.patch.object(delegate_to_expert, "tasks_may_be_on", return_value=True)
    mocker.patch.object(early, "tasks_enabled", AsyncMock(return_value=True))
    mocker.patch.object(delegate_to_expert, "spawn_background_task", spawn)
    mocker.patch.object(
        delegate_to_expert, "_caller_name", AsyncMock(return_value="Otto")
    )
    mocker.patch.object(
        delegate_to_expert,
        "run_copilot_turn_via_queue",
        AsyncMock(side_effect=send_fails),
    )

    with pytest.raises(TurnNotDispatched):
        await run_delegated_turn(
            user_id=user_id,
            session=ChatSession.new(user_id, dry_run=False, session_id=parent_id),
            target=Mock(spec=Expert),
            inner_session_id=thread_id,
            prompt="Write the weekly report",
            opened_here=True,
            wait_for_result=0,
        )

    assert await PrismaChatSession.prisma().find_unique(where={"id": thread_id}) is None
    left = await PrismaExpertTask.prisma().count(
        where={"OR": [{"sessionId": thread_id}, {"fromSessionId": parent_id}]}
    )
    assert left == 0
