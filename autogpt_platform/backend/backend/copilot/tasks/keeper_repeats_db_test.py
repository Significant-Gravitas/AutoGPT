"""An ask that comes back unchanged, as Otto's task email reads it, turn by
turn against the real Postgres. A question, a sign-in or a result it cannot
confirm is known by its words and the person's last own message before it
first appeared, and dated from then: asked again before the person wrote, by
a schedule, another session or a held wake, it is the item an email or a
Home skip already told, though a card or a turn with nothing to ask came in
between, and asking it again does not restart the email's clock."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio

from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    setup_card,
    user_row,
)
from backend.copilot.tasks.keeper_asks_fixtures import (
    approve,
    card,
    due_at,
    emailed,
    may_have_run,
    question,
    reply,
    sign_in,
    skip,
    turn_ends,
)
from backend.data.expert_task_fixtures import new_chat, task_user

pytestmark = pytest.mark.asyncio(loop_scope="session")

ANSWER = "Your answer"
ONE = "Your OK on 1 action"
ONE_NEW = "Your OK on 1 new action"
UNSURE = "Can't confirm 1. Please check."
SIGN_IN = "A connected account"
Q1 = "Question q1?"
# What wakes the chat before the Expert asks again; none is the person.
WAKES = {
    "a schedule": assistant_row(3, "Check on the trip plan."),
    "another session": user_row(
        3, "The venue list is ready.", from_session_id="other", from_expert_id=None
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


@pytest.mark.parametrize("woken_by", list(WAKES))
async def test_a_question_there_at_the_skip_is_not_told_when_asked_again(
    user_id, woken_by
):
    """The person skips the task on Home while q1 waits; later the Expert
    asks q1 again, after the skip, and nobody has written."""
    chat_id = await new_chat(user_id)
    asked = await question(chat_id, 1, "q1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    await skip(user_id, chat_id)

    again = await question(chat_id, 4, "q1b", Q1, asked_at=datetime.now(UTC))
    scheduled = woken_by == "a schedule"
    await turn_ends(user_id, chat_id, 2, [WAKES[woken_by], *again], scheduled=scheduled)

    assert await emailed(user_id) == []


async def test_a_question_asked_after_the_skip_and_the_persons_message_is_told(
    user_id,
):
    chat_id = await new_chat(user_id)
    asked = await question(chat_id, 1, "q1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    await skip(user_id, chat_id)

    typed = await reply(chat_id, 3, "Not sure yet")
    again = await question(chat_id, 4, "q1b", Q1, asked_at=datetime.now(UTC))
    await turn_ends(user_id, chat_id, 2, [typed, *again])

    assert await emailed(user_id) == [ANSWER]


@pytest.mark.parametrize("every", [5, 9])
async def test_a_question_a_routine_keeps_asking_is_due_from_its_first_ask(
    user_id, every
):
    """A routine asks the same question again every few minutes and nobody
    writes: the email is due a quiet period after the first ask, not after
    the asks stop."""
    chat_id = await new_chat(user_id)
    first = datetime.now(UTC)
    asked = await question(chat_id, 1, "q0", Q1, asked_at=first)
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    for n in range(1, 4):
        again = await question(
            chat_id,
            3 * n + 1,
            f"q{n}",
            Q1,
            asked_at=first + timedelta(minutes=every * n),
        )
        prompt = assistant_row(3 * n, "Check on the trip plan.")
        await turn_ends(user_id, chat_id, n + 1, [prompt, *again], scheduled=True)

    assert await due_at(user_id, first + timedelta(minutes=9)) == []
    assert len(await due_at(user_id, first + timedelta(minutes=14))) == 1


async def test_a_result_it_cannot_confirm_is_told_once_though_a_card_hid_it(user_id):
    """The card's answer comes back with its outcome unknown and the email
    tells it; a scheduled turn parks another card, told too, and once that
    one is approved the same result waits to be checked again."""
    chat_id = await new_chat(user_id)
    first = await card(user_id, chat_id, 1, "c1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Email the venues"), *first])
    assert await emailed(user_id) == [ONE]
    await turn_ends(user_id, chat_id, 2, [await may_have_run(chat_id, 3, "c1")])
    assert await emailed(user_id) == [UNSURE]

    parked = await card(user_id, chat_id, 5, "c2")
    prompt = assistant_row(4, "Check on the venues.")
    await turn_ends(user_id, chat_id, 3, [prompt, *parked], scheduled=True)
    assert await emailed(user_id) == [ONE_NEW]
    await turn_ends(user_id, chat_id, 4, [await approve(chat_id, 7, "c2")])

    assert await emailed(user_id) == []


@pytest.mark.parametrize("between", ["nothing asked", "asked again"])
async def test_a_sign_in_asked_again_before_the_person_wrote_is_not_told_again(
    user_id, between
):
    """A scheduled turn between asks for nothing (the task works on) or asks
    for the sign-in again; the next one asks for it again."""
    chat_id = await new_chat(user_id)
    rows = [user_row(0, "Check my calendar"), *sign_in(1, "s1")]
    await turn_ends(user_id, chat_id, 1, rows)
    assert await emailed(user_id) == [SIGN_IN]

    middle = [assistant_row(3, "Still waiting.")]
    if between == "asked again":
        middle += sign_in(4, "s2")
    await turn_ends(user_id, chat_id, 2, middle, scheduled=True)
    again = [assistant_row(6, "Checking the calendar."), *sign_in(7, "s3")]
    await turn_ends(user_id, chat_id, 3, again, scheduled=True)

    assert await emailed(user_id) == []


async def test_a_sign_in_asked_again_after_the_person_wrote_is_told(user_id):
    chat_id = await new_chat(user_id)
    rows = [user_row(0, "Check my calendar"), *sign_in(1, "s1")]
    await turn_ends(user_id, chat_id, 1, rows)
    assert await emailed(user_id) == [SIGN_IN]

    rows = [user_row(3, "I connected it"), *sign_in(4, "s2")]
    await turn_ends(user_id, chat_id, 2, rows)

    assert await emailed(user_id) == [SIGN_IN]


async def test_the_same_app_asked_again_before_the_person_wrote_is_told_once_by_name(
    user_id,
):
    """A sign-in that names its app is told as that account, once: asked
    again by a scheduled turn before the person wrote, it is the same item."""
    github = ("github", "GitHub")
    chat_id = await new_chat(user_id)
    rows = [user_row(0, "Check the new issues"), *setup_card(1, "s1", github)]
    await turn_ends(user_id, chat_id, 1, rows)
    assert await emailed(user_id) == ["A connected GitHub account"]

    again = [assistant_row(3, "Checking the issues."), *setup_card(4, "s2", github)]
    await turn_ends(user_id, chat_id, 2, again, scheduled=True)

    assert await emailed(user_id) == []
