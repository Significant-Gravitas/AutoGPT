"""What the keeper records of a task waiting on approval cards, as Otto's task
email reads it, turn by turn against the real Postgres. Each card is an item
of the task: a card no email told is told once, whatever was answered around
it, and named as new once an earlier email told the task; a card answered
before the email was due is no news; and the email counts only the cards that
still wait. A card waiting behind the chat's open question is an item too:
named beside the question, it is not told again once the question is
answered."""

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
    question,
    reply,
    turn_ends,
)
from backend.data.expert_task_fixtures import new_chat, task_user

pytestmark = pytest.mark.asyncio(loop_scope="session")

ANSWER = "Your answer"
ONE = "Your OK on 1 action"
TWO = "Your OK on 2 actions"
ONE_NEW = "Your OK on 1 new action"
TWO_ONE_NEW = "Your OK on 2 actions (1 new)"
ANSWER_AND_ONE = "Your answer and your OK on 1 action"


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    return mocker.patch.object(keeper, "tasks_enabled", return_value=True)


async def test_an_ask_that_only_shrinks_is_not_told_again(user_id):
    chat_id = await new_chat(user_id)
    first = await card(user_id, chat_id, 1, "c1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *first])
    assert await emailed(user_id) == [ONE]

    second = await card(user_id, chat_id, 4, "c2")
    await turn_ends(user_id, chat_id, 2, [user_row(3, "And the caterer"), *second])
    assert await emailed(user_id) == [TWO_ONE_NEW]

    await turn_ends(user_id, chat_id, 3, [await approve(chat_id, 6, "c2")])
    assert await emailed(user_id) == []


async def test_an_approval_answered_and_another_parked_in_one_turn_is_told(user_id):
    chat_id = await new_chat(user_id)
    first = await card(user_id, chat_id, 1, "c1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *first])
    assert await emailed(user_id) == [ONE]

    answer = await approve(chat_id, 3, "c1")
    await turn_ends(
        user_id, chat_id, 2, [answer, *await card(user_id, chat_id, 4, "c2")]
    )

    assert await emailed(user_id) == [ONE_NEW]


async def test_grow_then_shrink_inside_the_quiet_period(user_id):
    """A second card parked, then answered before the email was due: the task
    waits on the card the last email told about, so nothing new is told."""
    chat_id = await new_chat(user_id)
    first = await card(user_id, chat_id, 1, "c1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *first])
    assert await emailed(user_id) == [ONE]

    second = await card(user_id, chat_id, 4, "c2")
    await turn_ends(user_id, chat_id, 2, [user_row(3, "And the caterer"), *second])
    await turn_ends(user_id, chat_id, 3, [await approve(chat_id, 6, "c2")])

    assert await emailed(user_id) == []


async def test_an_untold_card_is_told_when_a_later_one_is_answered(user_id):
    """The first card answered and a second parked, then a third parked and
    answered, all before the email was due: the second is still untold."""
    chat_id = await new_chat(user_id)
    first = await card(user_id, chat_id, 1, "c1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *first])
    assert await emailed(user_id) == [ONE]

    answer = await approve(chat_id, 3, "c1")
    await turn_ends(
        user_id, chat_id, 2, [answer, *await card(user_id, chat_id, 4, "c2")]
    )
    third = await card(user_id, chat_id, 7, "c3")
    await turn_ends(user_id, chat_id, 3, [user_row(6, "And the florist"), *third])
    await turn_ends(user_id, chat_id, 4, [await approve(chat_id, 9, "c3")])

    assert await emailed(user_id) == [ONE_NEW]


async def test_a_told_card_left_after_a_grow_and_shrink_is_not_told_again(user_id):
    """Two cards told in one email, one answered. A third parked and answered
    before the email was due: the task waits on a card the email told."""
    chat_id = await new_chat(user_id)
    cards = [
        *await card(user_id, chat_id, 1, "c1"),
        *await card(user_id, chat_id, 3, "c2"),
    ]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *cards])
    assert await emailed(user_id) == [TWO]

    await turn_ends(user_id, chat_id, 2, [await approve(chat_id, 5, "c2")])
    third = await card(user_id, chat_id, 7, "c3")
    await turn_ends(user_id, chat_id, 3, [user_row(6, "And the florist"), *third])
    await turn_ends(user_id, chat_id, 4, [await approve(chat_id, 9, "c3")])

    assert await emailed(user_id) == []


async def test_a_grow_and_shrink_stays_told_when_the_ask_shrinks_again(user_id):
    """A third card parked and answered after the email that told two: not
    told, and still not told once one of the two is answered too."""
    chat_id = await new_chat(user_id)
    cards = [
        *await card(user_id, chat_id, 1, "c1"),
        *await card(user_id, chat_id, 3, "c2"),
    ]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *cards])
    assert await emailed(user_id) == [TWO]

    third = await card(user_id, chat_id, 6, "c3")
    await turn_ends(user_id, chat_id, 2, [user_row(5, "And the florist"), *third])
    await turn_ends(user_id, chat_id, 3, [await approve(chat_id, 8, "c3")])
    assert await emailed(user_id) == []

    await turn_ends(user_id, chat_id, 4, [await approve(chat_id, 9, "c1")])
    assert await emailed(user_id) == []


async def test_answering_one_of_two_told_cards_tells_nothing(user_id):
    chat_id = await new_chat(user_id)
    cards = [
        *await card(user_id, chat_id, 1, "c1"),
        *await card(user_id, chat_id, 3, "c2"),
    ]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *cards])
    assert await emailed(user_id) == [TWO]

    await turn_ends(user_id, chat_id, 2, [await approve(chat_id, 5, "c1")])

    assert await emailed(user_id) == []


async def test_a_new_card_while_a_told_one_waits_is_told(user_id):
    """The told card still waits, two more park and one of them is answered
    before the email: the other is news, and the email names both waiting."""
    chat_id = await new_chat(user_id)
    first = await card(user_id, chat_id, 1, "c1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *first])
    assert await emailed(user_id) == [ONE]

    second = await card(user_id, chat_id, 4, "c2")
    await turn_ends(user_id, chat_id, 2, [user_row(3, "And the caterer"), *second])
    third = await card(user_id, chat_id, 7, "c3")
    await turn_ends(user_id, chat_id, 3, [user_row(6, "And the florist"), *third])
    await turn_ends(user_id, chat_id, 4, [await approve(chat_id, 9, "c2")])

    assert await emailed(user_id) == [TWO_ONE_NEW]


async def test_cards_that_come_and_go_before_each_email_tell_nothing(user_id):
    """Two cards told; three rounds of a card parked and answered, then one
    of the told cards answered: nothing the email did not tell ever waits."""
    chat_id = await new_chat(user_id)
    cards = [
        *await card(user_id, chat_id, 1, "c1"),
        *await card(user_id, chat_id, 3, "c2"),
    ]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *cards])
    assert await emailed(user_id) == [TWO]

    third = await card(user_id, chat_id, 6, "c3")
    await turn_ends(user_id, chat_id, 2, [user_row(5, "And the florist"), *third])
    await turn_ends(user_id, chat_id, 3, [await approve(chat_id, 8, "c3")])
    fourth = await card(user_id, chat_id, 10, "c4")
    await turn_ends(user_id, chat_id, 4, [user_row(9, "And the band"), *fourth])
    await turn_ends(user_id, chat_id, 5, [await approve(chat_id, 12, "c4")])
    await turn_ends(user_id, chat_id, 6, [await approve(chat_id, 13, "c1")])

    assert await emailed(user_id) == []


async def test_the_email_counts_only_the_cards_that_still_wait(user_id):
    """The record says three cards wait, but one was answered in the review
    table before the email: it says two."""
    chat_id = await new_chat(user_id)
    cards = [
        *await card(user_id, chat_id, 1, "c1"),
        *await card(user_id, chat_id, 3, "c2"),
    ]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *cards])
    assert await emailed(user_id) == [TWO]
    third = await card(user_id, chat_id, 6, "c3")
    await turn_ends(user_id, chat_id, 2, [user_row(5, "And the florist"), *third])

    await approve_in_table(chat_id, "c1")

    assert await emailed(user_id) == [TWO_ONE_NEW]


async def test_a_card_parked_with_the_question_waits_behind_it(user_id):
    """The question and a card in one turn: the question comes first, and
    the email names the card beside it. The card's answer coming in asks
    nothing new: the person still owes the question they were told about."""
    chat_id = await new_chat(user_id)
    asked = [*await question(chat_id, 1, "q1"), *await card(user_id, chat_id, 3, "c1")]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    assert await emailed(user_id) == [ANSWER_AND_ONE]

    await turn_ends(user_id, chat_id, 2, [await approve(chat_id, 5, "c1")])

    assert await emailed(user_id) == []


async def test_a_card_told_with_the_question_is_not_told_again_once_it_shows(
    user_id,
):
    """The question and a card in one turn: the email tells both, the card
    after the question. Once the person answers the question the card shows,
    and the email told it."""
    chat_id = await new_chat(user_id)
    asked = [*await question(chat_id, 1, "q1"), *await card(user_id, chat_id, 3, "c1")]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    assert await emailed(user_id) == [ANSWER_AND_ONE]

    answer = await reply(chat_id, 5, "In May")
    await turn_ends(user_id, chat_id, 2, [answer, assistant_row(6, "Noted.")])

    assert await emailed(user_id) == []


async def test_a_card_told_behind_a_later_question_is_not_told_again(user_id):
    """A card parks, and before any email the Expert asks a question, which
    comes first: the email tells both, the card after the question. Once the
    person answers it the card shows, and the email told it."""
    chat_id = await new_chat(user_id)
    parked = await card(user_id, chat_id, 1, "c1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *parked])
    asked = await question(chat_id, 4, "q1")
    await turn_ends(user_id, chat_id, 2, [user_row(3, "Which dates?"), *asked])
    assert await emailed(user_id) == [ANSWER_AND_ONE]

    await turn_ends(user_id, chat_id, 3, [await reply(chat_id, 6, "In May")])

    assert await emailed(user_id) == []


async def test_a_told_card_a_question_hid_for_a_while_is_not_told_again(user_id):
    """A told card waits while the Expert asks a question, which comes first
    and is told, with the card named again beside it; once the person answers
    it the card shows again. The email told it before."""
    chat_id = await new_chat(user_id)
    parked = await card(user_id, chat_id, 1, "c1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *parked])
    assert await emailed(user_id) == [ONE]

    asked = await question(chat_id, 4, "q1")
    await turn_ends(user_id, chat_id, 2, [user_row(3, "Which dates?"), *asked])
    assert await emailed(user_id) == [ANSWER_AND_ONE]

    await turn_ends(user_id, chat_id, 3, [await reply(chat_id, 6, "In May")])

    assert await emailed(user_id) == []
