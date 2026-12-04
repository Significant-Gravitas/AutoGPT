"""What the keeper records of a task waiting on the person's answer, as Otto's
task email reads it, turn by turn against the real Postgres: a question
asked after the person answered the last one is told, a credential request
is a question too, and a question asked again in turns the person did not
start, another session's message among them, is told once. The question
comes before approval cards: a card it hid is told once it is answered,
unless the email told that card before."""

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, user_row
from backend.copilot.tasks.keeper_asks_fixtures import (
    approve,
    approve_in_table,
    card,
    emailed,
    grant_request,
    question,
    reply,
    turn_ends,
)
from backend.data.expert_task_fixtures import new_chat, task_user

pytestmark = pytest.mark.asyncio(loop_scope="session")

ANSWER = "Your answer"
ONE = "Your OK on 1 action"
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


async def test_a_question_reasked_after_a_message_from_another_session(user_id):
    """Another session's message wakes the chat (a user-role row stamped with
    where it came from, which clears the open question) and the Expert asks
    again. The person never answered."""
    chat_id = await new_chat(user_id)
    asked = await question(chat_id, 1, "q1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    assert await emailed(user_id) == [ANSWER]

    sent = user_row(
        3, "The venue list is ready.", from_session_id="other", from_expert_id=None
    )
    asked = await question(chat_id, 4, "q2")
    await turn_ends(user_id, chat_id, 2, [sent, *asked])

    assert await emailed(user_id) == []


async def test_a_told_question_an_approval_hid_for_a_while_is_not_told_again(
    user_id,
):
    """A scheduled turn parks a card while the told question is open; the
    person approves the card, and the question shows again. They never
    answered it, and the email told it."""
    chat_id = await new_chat(user_id)
    asked = await question(chat_id, 1, "q1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    assert await emailed(user_id) == [ANSWER]

    parked = await card(user_id, chat_id, 4, "c2")
    prompt = assistant_row(3, "Check on the trip plan.")
    await turn_ends(user_id, chat_id, 2, [prompt, *parked], scheduled=True)
    await approve_in_table(chat_id, "c2")
    again = assistant_row(6, "Check on the trip plan again.")
    await turn_ends(user_id, chat_id, 3, [again], scheduled=True)

    assert await emailed(user_id) == []


async def test_a_card_parked_with_the_question_waits_behind_it(user_id):
    """The question and a card in one turn: the question comes first, so the
    email tells it. The card's answer coming in asks nothing new: the person
    still owes the question they were told about."""
    chat_id = await new_chat(user_id)
    asked = [*await question(chat_id, 1, "q1"), *await card(user_id, chat_id, 3, "c1")]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    assert await emailed(user_id) == [ANSWER]

    await turn_ends(user_id, chat_id, 2, [await approve(chat_id, 5, "c1")])

    assert await emailed(user_id) == []


async def test_a_card_the_question_hid_is_told_once_the_question_is_answered(
    user_id,
):
    """The question and a card in one turn: the email tells the question. Once
    the person answers it the card shows, and nobody has told it."""
    chat_id = await new_chat(user_id)
    asked = [*await question(chat_id, 1, "q1"), *await card(user_id, chat_id, 3, "c1")]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    assert await emailed(user_id) == [ANSWER]

    answer = await reply(chat_id, 5, "In May")
    await turn_ends(user_id, chat_id, 2, [answer, assistant_row(6, "Noted.")])

    assert await emailed(user_id) == [ONE]


async def test_a_told_card_a_question_hid_for_a_while_is_not_told_again(user_id):
    """A told card waits while the Expert asks a question, which comes first
    and is told; once the person answers it the card shows again. The email
    told it before."""
    chat_id = await new_chat(user_id)
    parked = await card(user_id, chat_id, 1, "c1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *parked])
    assert await emailed(user_id) == [ONE]

    asked = await question(chat_id, 4, "q1")
    await turn_ends(user_id, chat_id, 2, [user_row(3, "Which dates?"), *asked])
    assert await emailed(user_id) == [ANSWER]

    await turn_ends(user_id, chat_id, 3, [await reply(chat_id, 6, "In May")])

    assert await emailed(user_id) == []


async def test_a_card_a_question_hid_before_any_email_is_told_once_it_shows(
    user_id,
):
    """A card parks, and before any email the Expert asks a question, which
    comes first: the email tells the question only. Once the person answers
    it the card shows, and nobody has told it."""
    chat_id = await new_chat(user_id)
    parked = await card(user_id, chat_id, 1, "c1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *parked])
    asked = await question(chat_id, 4, "q1")
    await turn_ends(user_id, chat_id, 2, [user_row(3, "Which dates?"), *asked])
    assert await emailed(user_id) == [ANSWER]

    await turn_ends(user_id, chat_id, 3, [await reply(chat_id, 6, "In May")])

    assert await emailed(user_id) == [ONE]


async def test_a_new_question_after_the_person_answered_is_told(user_id):
    """The person answers the told question and the Expert parks a card; once
    it is answered, the Expert asks something new in the turn that wakes."""
    chat_id = await new_chat(user_id)
    asked = await question(chat_id, 1, "q1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    assert await emailed(user_id) == [ANSWER]

    answer = await reply(chat_id, 3, "In May")
    await turn_ends(
        user_id, chat_id, 2, [answer, *await card(user_id, chat_id, 4, "c2")]
    )
    assert await emailed(user_id) == [ONE]

    asked = await question(chat_id, 7, "q2")
    await turn_ends(user_id, chat_id, 3, [await approve(chat_id, 6, "c2"), *asked])

    assert await emailed(user_id) == [ANSWER]
