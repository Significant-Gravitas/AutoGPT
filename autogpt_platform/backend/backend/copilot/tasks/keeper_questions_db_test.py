"""What the keeper records of a task waiting on the person's answer, as Otto's
task email reads it, turn by turn against the real Postgres. The chat's open
question is one item of the task, known by its words and the person's last
message before it was asked: asked again before they wrote, by a schedule, a
subtask's follow-up, another session or an answered card waking the chat, it
is the same item and told once; asked after they wrote, it is new. A
credential request is a question too. A card parked while a told question
waits is news, named as new beside the question, and a new question is news
though a card was answered since (cards behind a question:
``keeper_asks_db_test``; an ask asked again after a skip or by a routine:
``keeper_repeats_db_test``)."""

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
ONE_NEW = "Your OK on 1 new action"
ANSWER_AND_ONE_NEW = "Your answer and your OK on 1 new action"
Q1 = "Question q1?"
# What the question card sends when the person answers on it.
CARD_ANSWER = "**Here are my answers:**\n\n> Question q1?\n\nIn May\n\nPlease proceed."
# User-role rows the person did not write, each waking the chat.
NOT_THE_PERSON = {
    "another session": user_row(
        3, "The venue list is ready.", from_session_id="other", from_expert_id=None
    ),
    "a redelegation": user_row(
        3,
        "Here is more context.",
        from_session_id="parent",
        from_expert_id="exp",
        from_expert_name="Otto",
    ),
    "a held wake": user_row(3, "Your answers came in.", held_calls_answered=["x"]),
}


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    return mocker.patch.object(keeper, "tasks_enabled", return_value=True)


async def _asked_q1(user_id: str) -> str:
    """A chat whose task waits on q1, which an email told."""
    chat_id = await new_chat(user_id)
    asked = await question(chat_id, 1, "q1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    assert await emailed(user_id) == [ANSWER]
    return chat_id


@pytest.mark.parametrize("answer", ["In May", CARD_ANSWER], ids=["typed", "card"])
async def test_a_question_answered_and_another_asked_in_one_turn_is_told(
    user_id, answer
):
    chat_id = await _asked_q1(user_id)

    asked = await question(chat_id, 4, "q2")
    await turn_ends(user_id, chat_id, 2, [user_row(3, answer), *asked])
    assert await emailed(user_id) == [ANSWER]

    await turn_ends(user_id, chat_id, 3, [assistant_row(6, "I will wait for you.")])
    assert await emailed(user_id) == []


async def test_answered_then_grant_requested_in_one_turn(user_id):
    """The person answers, and in the same turn the Expert asks them for a
    credential: a new ask, told once."""
    chat_id = await _asked_q1(user_id)

    requested = await grant_request(chat_id, 4, "g1")
    await turn_ends(user_id, chat_id, 2, [user_row(3, "In May"), *requested])

    assert await emailed(user_id) == [ANSWER]


async def test_a_grant_asked_again_is_told_again_only_once_the_person_wrote(
    user_id,
):
    chat_id = await _asked_q1(user_id)
    requested = await grant_request(chat_id, 4, "g1")
    await turn_ends(user_id, chat_id, 2, [user_row(3, "In May"), *requested])
    assert await emailed(user_id) == [ANSWER]

    again = await grant_request(chat_id, 7, "g2")
    check = assistant_row(6, "Check the calendar.")
    await turn_ends(user_id, chat_id, 3, [check, *again], scheduled=True)
    assert await emailed(user_id) == []

    again = await grant_request(chat_id, 10, "g3")
    await turn_ends(user_id, chat_id, 4, [user_row(9, "Granted"), *again])
    assert await emailed(user_id) == [ANSWER]


async def test_same_question_reasked_with_no_answer(user_id):
    """A schedule and a subtask's follow-up start turns in which the Expert
    asks the same question again; the person never answered, so the one
    email already told them all of it."""
    chat_id = await _asked_q1(user_id)

    prompt = assistant_row(3, "Check on the trip plan.")
    asked = await question(chat_id, 4, "q2", text=Q1)
    await turn_ends(user_id, chat_id, 2, [prompt, *asked], scheduled=True)
    assert await emailed(user_id) == []

    followup = user_row(6, "The subtask finished.", background_task_stage="followup")
    asked = await question(chat_id, 7, "q3", text=f"  {Q1.upper()} ")
    await turn_ends(user_id, chat_id, 3, [followup, *asked])
    assert await emailed(user_id) == []


@pytest.mark.parametrize("woken_by", list(NOT_THE_PERSON))
async def test_a_question_reasked_after_a_row_the_person_did_not_write(
    user_id, woken_by
):
    """A user-role row the person did not write wakes the chat (it clears the
    open question) and the Expert asks the same question again."""
    chat_id = await _asked_q1(user_id)

    asked = await question(chat_id, 4, "q2", text=Q1)
    await turn_ends(user_id, chat_id, 2, [NOT_THE_PERSON[woken_by], *asked])

    assert await emailed(user_id) == []


@pytest.mark.parametrize("beside", [None, "another session"])
async def test_the_same_question_asked_after_the_person_wrote_is_told(user_id, beside):
    chat_id = await _asked_q1(user_id)

    rows = [NOT_THE_PERSON[beside]] if beside else []
    typed = await reply(chat_id, 4, "Not sure yet")
    asked = await question(chat_id, 5, "q2", text=Q1)
    await turn_ends(user_id, chat_id, 2, [*rows, typed, *asked])

    assert await emailed(user_id) == [ANSWER]


@pytest.mark.parametrize("then", ["nothing", "its result", "its result and q1"])
async def test_a_told_question_an_approval_hid_for_a_while_is_not_told_again(
    user_id, then
):
    """A scheduled turn parks a card while the told question is open; the
    person approves the card, and the next scheduled turn brings nothing, the
    card's result, or the result and the same question asked again."""
    chat_id = await _asked_q1(user_id)

    parked = await card(user_id, chat_id, 4, "c2")
    prompt = assistant_row(3, "Check on the trip plan.")
    await turn_ends(user_id, chat_id, 2, [prompt, *parked], scheduled=True)
    await approve_in_table(chat_id, "c2")
    rows = [assistant_row(6, "Check on the trip plan again.")]
    if then != "nothing":
        rows = [await approve(chat_id, 6, "c2")]
    if then == "its result and q1":
        rows += await question(chat_id, 7, "q1b", text=Q1)
    await turn_ends(user_id, chat_id, 3, rows, scheduled=True)

    assert await emailed(user_id) == []


async def test_a_card_parked_while_a_told_question_waits_is_told(user_id):
    """The card is news, named as new after the question in the email's
    words; once it is approved, the question the email told is left."""
    chat_id = await _asked_q1(user_id)

    parked = await card(user_id, chat_id, 4, "c2")
    prompt = assistant_row(3, "Check on the trip plan.")
    await turn_ends(user_id, chat_id, 2, [prompt, *parked], scheduled=True)
    assert await emailed(user_id) == [ANSWER_AND_ONE_NEW]

    await approve_in_table(chat_id, "c2")
    await turn_ends(user_id, chat_id, 3, [assistant_row(6, "Again.")], scheduled=True)
    assert await emailed(user_id) == []


async def test_a_told_question_asked_again_beside_a_card_is_not_told_again(user_id):
    chat_id = await _asked_q1(user_id)

    prompt = assistant_row(3, "Check on the trip plan.")
    rows = [
        *await card(user_id, chat_id, 4, "c2"),
        *await question(chat_id, 6, "x", Q1),
    ]
    await turn_ends(user_id, chat_id, 2, [prompt, *rows], scheduled=True)
    await approve_in_table(chat_id, "c2")
    await turn_ends(user_id, chat_id, 3, [assistant_row(8, "Again.")], scheduled=True)

    assert await emailed(user_id) == []


@pytest.mark.parametrize("cards", [1, 2])
async def test_a_new_question_behind_cards_approved_since_is_told(user_id, cards):
    """The person answers q1; in that turn the Expert parks cards and asks a
    new question. The cards are approved in the review table before the
    email: the new question is news."""
    chat_id = await _asked_q1(user_id)

    answer = await reply(chat_id, 3, "In May")
    parked = [
        row
        for n in range(cards)
        for row in await card(user_id, chat_id, 4 + 2 * n, f"c{n}")
    ]
    asked = await question(chat_id, 9, "q2")
    await turn_ends(user_id, chat_id, 2, [answer, *parked, *asked])
    for n in range(cards):
        await approve_in_table(chat_id, f"c{n}")

    assert await emailed(user_id) == [ANSWER]


async def test_a_new_question_a_later_card_hid_is_told(user_id):
    """The person answers q1 and the Expert asks q2; a scheduled turn then
    parks a card, approved in the review table before the email."""
    chat_id = await _asked_q1(user_id)

    answer = await reply(chat_id, 3, "In May")
    await turn_ends(user_id, chat_id, 2, [answer, *await question(chat_id, 4, "q2")])
    parked = await card(user_id, chat_id, 7, "c2")
    prompt = assistant_row(6, "Check on the trip plan.")
    await turn_ends(user_id, chat_id, 3, [prompt, *parked], scheduled=True)
    await approve_in_table(chat_id, "c2")

    assert await emailed(user_id) == [ANSWER]


async def test_a_new_question_after_the_person_answered_is_told(user_id):
    """The person answers the told question and the Expert parks a card; once
    it is answered, the Expert asks something new in the turn that wakes."""
    chat_id = await _asked_q1(user_id)

    answer = await reply(chat_id, 3, "In May")
    await turn_ends(
        user_id, chat_id, 2, [answer, *await card(user_id, chat_id, 4, "c2")]
    )
    assert await emailed(user_id) == [ONE_NEW]

    asked = await question(chat_id, 7, "q2")
    await turn_ends(user_id, chat_id, 3, [await approve(chat_id, 6, "c2"), *asked])

    assert await emailed(user_id) == [ANSWER]
