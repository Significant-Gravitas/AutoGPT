"""``handoff_to_expert`` against the real Postgres: a chat another participant
of a shared chat handed work to keeps no task."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from pytest_mock import MockerFixture

from backend.copilot.model import ChatSession
from backend.copilot.sdk.session_waiter import SessionResult
from backend.copilot.tasks import keeper
from backend.copilot.tools import handoff_to_expert
from backend.copilot.tools.expert_thread_fixtures import (
    target_expert,
    thread_turn_tasks,
)
from backend.copilot.tools.handoff_to_expert import HandoffToExpertTool
from backend.copilot.tools.models import SubSessionStatusResponse
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def creator() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest_asyncio.fixture(loop_scope="session")
async def guest() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.mark.parametrize("sender", ["creator", "participant"])
async def test_a_handed_over_chat_keeps_a_task_only_when_the_creator_sent_it(
    creator: str, guest: str, sender: str, mocker: MockerFixture
):
    """The receiving chat is opened under whoever sent the handing turn. When
    that is another participant of the creator's chat, the turn kept no task,
    nor may the chat it handed to."""
    mocker.patch.object(keeper, "tasks_enabled", AsyncMock(return_value=True))
    queued = AsyncMock(return_value=("queued", SessionResult()))
    mocker.patch.object(handoff_to_expert, "run_copilot_turn_via_queue", queued)
    mocker.patch.object(
        handoff_to_expert, "build_spawn_state_note", AsyncMock(return_value="")
    )
    chat_id = await new_chat(creator)
    sent_by = creator if sender == "creator" else guest
    shared_chat = ChatSession.new(creator, dry_run=False, session_id=chat_id)
    target = target_expert(await new_expert(sent_by))

    handed = await HandoffToExpertTool()._transfer(
        sent_by, shared_chat, target, "Write the weekly report", ""
    )

    assert isinstance(handed, SubSessionStatusResponse)
    assert handed.sub_session_id is not None
    expected = 1 if sender == "creator" else 0
    assert await thread_turn_tasks(sent_by, handed.sub_session_id, chat_id) == expected
