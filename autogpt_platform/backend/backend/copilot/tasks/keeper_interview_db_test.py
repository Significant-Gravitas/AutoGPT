"""The onboarding interview is an ordinary chat that asks with ``ask_question``,
yet it is never a task: the keeper starts and keeps none there, against the
real Postgres. The same turn in an ordinary chat starts one, so the test can
fail."""

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from prisma.models import ChatSession, ExpertTask

from backend.copilot.model import ONBOARDING_INTERVIEW_KIND
from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import call_row, todos, tool_row, user_row
from backend.copilot.tasks.keeper_asks_fixtures import question, turn_ends
from backend.data.expert_task_fixtures import new_chat, task_user
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    return mocker.patch.object(keeper, "tasks_enabled", return_value=True)


async def _as_interview(chat_id: str) -> None:
    """Mark the chat an onboarding interview, keeping its open question."""
    row = await ChatSession.prisma().find_unique_or_raise(where={"id": chat_id})
    metadata = dict(row.metadata or {})
    metadata["kind"] = ONBOARDING_INTERVIEW_KIND
    await ChatSession.prisma().update(
        where={"id": chat_id}, data={"metadata": SafeJson(metadata)}
    )


async def _asked(chat_id: str, signal: str) -> list:
    if signal == "question":
        return await question(chat_id, 1, "q1", "What does your team do?")
    return [
        call_row(1, "call-todo", "TodoWrite", todos(("Learn the business", "pending"))),
        tool_row(2, "call-todo", "Todos have been modified successfully."),
    ]


@pytest.mark.parametrize("signal", ["question", "to-do list"])
@pytest.mark.parametrize("interview", [True, False], ids=["interview", "ordinary"])
async def test_an_interview_turn_that_asks_gets_no_task(user_id, signal, interview):
    chat_id = await new_chat(user_id)
    rows = await _asked(chat_id, signal)
    if interview:
        await _as_interview(chat_id)

    await turn_ends(user_id, chat_id, 1, [user_row(0, "Hi, I run a studio"), *rows])

    tasks = await ExpertTask.prisma().find_many(where={"sessionId": chat_id})
    assert len(tasks) == (0 if interview else 1)
