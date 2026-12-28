"""The keeper keeps tasks only for the creator's own turns, and never in a
team's chat (against the real Postgres)."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from prisma.models import ChatSession as PrismaChatSession
from prisma.models import ExpertTask as PrismaExpertTask
from pytest_mock import MockerFixture

from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    save_rows,
    todo_call,
    user_row,
)
from backend.copilot.tasks.keeper import keep_tasks_after_turn
from backend.copilot.tasks.keeper_db_test import _turn
from backend.data.expert_task_fixtures import task_user
from backend.data.tenancy import tenancy_for_new_row
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def creator() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest_asyncio.fixture(loop_scope="session")
async def guest() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch.object(keeper, "tasks_enabled", AsyncMock(return_value=True))


@pytest.fixture
def delivered(mocker: MockerFixture) -> AsyncMock:
    return mocker.patch.object(keeper, "log_delivered", AsyncMock())


async def _chat(user_id: str, **metadata: object) -> str:
    """A chat of *user_id*'s where a to-do list went through."""
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    row = await PrismaChatSession.prisma().create(
        data={
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "metadata": SafeJson(metadata),
        }
    )
    await save_rows(
        row.id,
        [
            user_row(0, "Email the three venues"),
            *todo_call(1, "todo-1", ("Draft", "in_progress"), ("Send", "pending")),
            assistant_row(3, "Drafting now."),
        ],
    )
    return row.id


async def _tasks_of(chat_id: str) -> int:
    return await PrismaExpertTask.prisma().count(where={"sessionId": chat_id})


async def test_the_creators_own_turn_keeps_its_task(creator):
    chat_id = await _chat(creator)

    await keep_tasks_after_turn(_turn(creator, chat_id))

    assert await _tasks_of(chat_id) == 1


async def test_a_turn_another_participant_sent_writes_no_task(creator, guest):
    """A task is its creator's own; in a chat others take part in, their turns
    touch none."""
    chat_id = await _chat(creator)

    await keep_tasks_after_turn(_turn(guest, chat_id))

    assert await _tasks_of(chat_id) == 0


@pytest.mark.parametrize(
    "metadata",
    [
        {"team_expert": True},
        {"team_expert": True, "team_routine_id": "routine-1"},
    ],
    ids=["a chat with a team's expert", "a run of its routine"],
)
async def test_a_turn_in_a_teams_chat_writes_no_task(creator, delivered, metadata):
    chat_id = await _chat(creator, **metadata)

    await keep_tasks_after_turn(_turn(creator, chat_id, scheduled=True))

    assert await _tasks_of(chat_id) == 0
    delivered.assert_not_awaited()


async def test_a_run_of_a_teams_routine_reads_nothing(creator, delivered, tasks_on):
    """Known from the scheduled turn alone, before the switch or the chat is
    read: its routine is the team's, which no task of the person's follows."""
    chat_id = await _chat(creator)

    await keep_tasks_after_turn(
        _turn(
            creator,
            chat_id,
            scheduled=True,
            routine_id="routine-1",
            team_expert_id="expert-1",
        )
    )

    assert await _tasks_of(chat_id) == 0
    tasks_on.assert_not_awaited()
    delivered.assert_not_awaited()
