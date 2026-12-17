"""Otto's task email names every item it records, turn by turn against the
real Postgres: a card that waits behind the question is named beside it, a
card no earlier email told is named as new, and a question the task's record
has not caught up with yet (its turn still runs, or tasks were off when it
was asked) waits until the record says it, so no email records it in other
words. The chat's awaiting-review alert leaves out a card a task holds: the
email is the one that tells it."""

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio
from prisma.models import AlertCondition

from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, user_row
from backend.copilot.tasks.keeper_asks_fixtures import (
    approve,
    approve_in_table,
    card,
    emailed,
    question,
    reply,
    turn_ends,
)
from backend.data.expert_task_fixtures import new_chat, task_user
from backend.notifications import review_alerts

pytestmark = pytest.mark.asyncio(loop_scope="session")

ANSWER = "Your answer"
ONE = "Your OK on 1 action"
TWO = "Your OK on 2 actions"
ANSWER_AND_ONE = "Your answer and your OK on 1 action"
ANSWER_AND_ONE_NEW = "Your answer and your OK on 1 new action"
TWO_ONE_NEW = "Your OK on 2 actions (1 new)"
Q1 = "Question q1?"


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    mocker.patch.object(review_alerts, "tasks_enabled", return_value=True)
    return mocker.patch.object(keeper, "tasks_enabled", return_value=True)


async def test_a_card_behind_the_question_is_named_by_the_email_that_records_it(
    user_id,
):
    """One turn parks a card and asks a question, which comes first. The
    email names both; once the question is answered the card shows on its
    own, told already, and the chat's alert leaves it to the task."""
    chat_id = await new_chat(user_id)
    asked = [*await question(chat_id, 1, "q1"), *await card(user_id, chat_id, 3, "c1")]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat_id)
    assert await emailed(user_id) == [ANSWER_AND_ONE]

    await turn_ends(user_id, chat_id, 2, [await reply(chat_id, 5, "In May")])
    await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat_id)

    assert await emailed(user_id) == []
    assert await _review_alert(user_id, chat_id) is None


async def test_a_card_parked_behind_a_told_question_is_named_as_new(user_id):
    chat_id = await new_chat(user_id)
    asked = await question(chat_id, 1, "q1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    assert await emailed(user_id) == [ANSWER]

    parked = await card(user_id, chat_id, 4, "c2")
    prompt = assistant_row(3, "Check on the trip plan.")
    await turn_ends(user_id, chat_id, 2, [prompt, *parked], scheduled=True)

    assert await emailed(user_id) == [ANSWER_AND_ONE_NEW]


async def test_a_card_that_takes_a_told_ones_place_is_named_as_new(user_id):
    """Two cards told; in one turn one is answered and another parks: the
    count is the same, and the email says which part is new."""
    chat_id = await new_chat(user_id)
    cards = [
        *await card(user_id, chat_id, 1, "c1"),
        *await card(user_id, chat_id, 3, "c2"),
    ]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *cards])
    assert await emailed(user_id) == [TWO]

    rows = [await approve(chat_id, 5, "c1"), *await card(user_id, chat_id, 6, "c3")]
    await turn_ends(user_id, chat_id, 2, rows)

    assert await emailed(user_id) == [TWO_ONE_NEW]


@pytest.mark.parametrize("card_answered", [False, True])
async def test_a_question_asked_while_tasks_were_off_waits_for_the_record(
    user_id, tasks_on, card_answered
):
    """The card was told. Tasks are off while the Expert asks a question, so
    the task's record still says the card; once tasks are back on nothing
    is told in the card's words, and the next turn's record tells the
    question."""
    chat_id = await new_chat(user_id)
    first = await card(user_id, chat_id, 1, "c1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *first])
    assert await emailed(user_id) == [ONE]
    if card_answered:
        await approve_in_table(chat_id, "c1")

    tasks_on.return_value = False
    asked = await question(chat_id, 4, "q1")
    await turn_ends(user_id, chat_id, 2, [user_row(3, "Which venue first?"), *asked])
    tasks_on.return_value = True
    assert await emailed(user_id) == []

    again = await question(chat_id, 7, "q1b", Q1)
    await turn_ends(user_id, chat_id, 3, [assistant_row(6, "Check"), *again])
    assert await emailed(user_id) == [ANSWER if card_answered else ANSWER_AND_ONE]


async def test_a_question_asked_in_a_turn_still_running_waits_for_the_record(
    user_id,
):
    """The card was told; a turn asks a question and is still running (or
    its keeping failed) when the email is checked."""
    chat_id = await new_chat(user_id)
    first = await card(user_id, chat_id, 1, "c1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *first])
    assert await emailed(user_id) == [ONE]

    asked = await question(chat_id, 4, "q1")
    assert await emailed(user_id) == []

    await turn_ends(user_id, chat_id, 2, [assistant_row(3, "Check"), *asked])
    assert await emailed(user_id) == [ANSWER_AND_ONE]


async def _review_alert(user_id: str, chat_id: str) -> AlertCondition | None:
    return await AlertCondition.prisma().find_unique(
        where={
            "userId_causeKey": {
                "userId": user_id,
                "causeKey": f"awaiting_review:chat:{chat_id}",
            }
        }
    )
