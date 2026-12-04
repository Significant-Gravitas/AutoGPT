"""A task that finishes is told by Otto's task email whether or not the
optional small model words its result, against the real Postgres: with the
model off, unavailable or answering, the finished task has a result line
(the plain one, or the model's), and the email tells it once."""

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import todo_call, user_row
from backend.copilot.tasks.keeper_asks_fixtures import emailed, turn_ends
from backend.copilot.tasks.keeper_fixtures import words_reply
from backend.copilot.tasks.words import FINISHED
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, task_user

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)


async def _finish(user_id: str) -> str:
    """A turn that writes a to-do list and ticks every step of it."""
    chat_id = await new_chat(user_id)
    await turn_ends(
        user_id,
        chat_id,
        1,
        [
            user_row(1, "Book the hotel"),
            *todo_call(
                2, "todo-1", ("Find a hotel", "completed"), ("Book it", "completed")
            ),
        ],
    )
    return chat_id


async def _summary(user_id: str, chat_id: str) -> str:
    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.status == ExpertTaskStatus.DONE
    assert task.result is not None
    return task.result.summary


async def test_with_the_small_model_off_a_finish_is_emailed(user_id):
    chat_id = await _finish(user_id)

    assert await _summary(user_id, chat_id) == FINISHED
    assert await emailed(user_id) == [None]
    assert await emailed(user_id) == []


async def test_with_the_small_model_unavailable_a_finish_is_emailed(
    user_id, small_model
):
    small_model.side_effect = RuntimeError("provider down")
    chat_id = await _finish(user_id)

    assert await _summary(user_id, chat_id) == FINISHED
    assert await emailed(user_id) == [None]


async def test_the_small_models_words_replace_the_plain_result(user_id, small_model):
    small_model.return_value = words_reply(result="Booked the hotel")
    chat_id = await _finish(user_id)

    assert await _summary(user_id, chat_id) == "Booked the hotel"
    assert await emailed(user_id) == [None]
