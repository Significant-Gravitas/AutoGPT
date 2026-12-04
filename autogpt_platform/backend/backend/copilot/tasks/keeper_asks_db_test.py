"""What the keeper records of a task waiting on approval cards, as Otto's task
email reads it, turn by turn against the real Postgres: each new card is told
once, a card answered and another parked in one turn is told, and an ask
that only shrinks, or grows and shrinks back before the email, is not told
again, however it shrinks after."""

from collections.abc import AsyncIterator

import pytest
import pytest_asyncio

from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import user_row
from backend.copilot.tasks.keeper_asks_fixtures import (
    approve,
    card,
    emailed,
    turn_ends,
)
from backend.data.expert_task_fixtures import new_chat, task_user

pytestmark = pytest.mark.asyncio(loop_scope="session")

ONE = "Your OK on 1 action"
TWO = "Your OK on 2 actions"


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
    assert await emailed(user_id) == [TWO]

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

    assert await emailed(user_id) == [ONE]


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

    assert await emailed(user_id) == [ONE]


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
