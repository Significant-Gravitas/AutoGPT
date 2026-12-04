"""What the keeper records of a task waiting on the person's answer, as Otto's
task email reads it, turn by turn against the real Postgres: a question
asked after the person answered the last one is told, a credential request
is a question too, and a question asked again in turns the person did not
start is told once."""

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, user_row
from backend.copilot.tasks.keeper_asks_fixtures import (
    emailed,
    grant_request,
    question,
    turn_ends,
)
from backend.data.expert_task_fixtures import new_chat, task_user

pytestmark = pytest.mark.asyncio(loop_scope="session")

ANSWER = "Your answer"
# What the question card sends when the person answers on it.
CARD_ANSWER = "**Here are my answers:**\n\n> Question q1?\n\nIn May\n\nPlease proceed."


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    return mocker.patch.object(keeper, "tasks_enabled", return_value=True)


@pytest.mark.parametrize("answer", ["In May", CARD_ANSWER], ids=["typed", "card"])
async def test_a_question_answered_and_another_asked_in_one_turn_is_told(
    user_id, answer
):
    chat_id = await new_chat(user_id)
    asked = await question(chat_id, 1, "q1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    assert await emailed(user_id) == [ANSWER]

    asked = await question(chat_id, 4, "q2")
    await turn_ends(user_id, chat_id, 2, [user_row(3, answer), *asked])
    assert await emailed(user_id) == [ANSWER]

    await turn_ends(user_id, chat_id, 3, [assistant_row(6, "I will wait for you.")])
    assert await emailed(user_id) == []


async def test_answered_then_grant_requested_in_one_turn(user_id):
    """The person answers, and in the same turn the Expert asks them for a
    credential: a new ask, told once."""
    chat_id = await new_chat(user_id)
    asked = await question(chat_id, 1, "q1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    assert await emailed(user_id) == [ANSWER]

    requested = await grant_request(chat_id, 4, "g1")
    await turn_ends(user_id, chat_id, 2, [user_row(3, "In May"), *requested])

    assert await emailed(user_id) == [ANSWER]


async def test_same_question_reasked_with_no_answer(user_id):
    """A schedule and a subtask's follow-up start turns in which the Expert
    asks the same question again; the person never answered, so the one
    email already told them all of it."""
    chat_id = await new_chat(user_id)
    asked = await question(chat_id, 1, "q1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    assert await emailed(user_id) == [ANSWER]

    prompt = assistant_row(3, "Check on the trip plan.")
    asked = await question(chat_id, 4, "q2")
    await turn_ends(user_id, chat_id, 2, [prompt, *asked], scheduled=True)
    assert await emailed(user_id) == []

    followup = user_row(6, "The subtask finished.", background_task_stage="followup")
    asked = await question(chat_id, 7, "q3")
    await turn_ends(user_id, chat_id, 3, [followup, *asked])
    assert await emailed(user_id) == []
