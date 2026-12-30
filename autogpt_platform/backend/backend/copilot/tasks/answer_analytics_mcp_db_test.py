"""An answer to an approval card that names no call (an MCP tool's), against
the real Postgres through the real keeper: the card is answered as Home
shows it, and its task event names the task Home shows it on, once, also
after its review id was answered and parked again."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from unittest.mock import Mock

import pytest
import pytest_asyncio

from backend.api.features.tasks.models import HomeTaskCard
from backend.api.features.tasks.sources import load_home_feed
from backend.copilot.tasks import keeper
from backend.copilot.tasks.answer_analytics import track_review_answers
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, user_row
from backend.copilot.tasks.keeper_asks_fixtures import turn_ends
from backend.copilot.tasks.mcp_card_fixtures import (
    approve_and_run,
    plan_left_open,
    propose,
)
from backend.data.expert_task_fixtures import new_chat, new_task, task_draft, task_user
from backend.util.task_analytics_fixtures import capture_events, sent, switch_tasks

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture
def capture(mocker, monkeypatch: pytest.MonkeyPatch) -> Mock:
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    switch_tasks(monkeypatch, on=True)
    return capture_events(monkeypatch)


async def _home_card(user_id: str) -> HomeTaskCard:
    feed = await load_home_feed(user_id, datetime.now(UTC))
    [card] = feed.cards
    return card


async def _answer_on_home(user_id: str, card: HomeTaskCard) -> None:
    """What the review service passes once Home's answer is stored."""
    [part] = card.approvals
    assert part.review is not None and part.review.payload["tool_call_id"] == ""
    review_id = part.review.node_exec_id
    await track_review_answers(
        user_id,
        surface="home",
        payloads={review_id: part.review.payload},
        approved={review_id: True},
        parked_at={review_id: part.review.created_at},
    )


async def test_an_mcp_card_answered_on_home_counts_for_its_task(user_id, capture):
    chat_id = await new_chat(user_id)
    rows = await propose(user_id, chat_id, 1, "call-1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Post the launch"), *rows])
    card = await _home_card(user_id)
    capture.reset_mock()

    await _answer_on_home(user_id, card)

    answered = sent(capture, "expert_task_answered")
    assert [(a["task_id"], a["surface"]) for a in answered] == [(card.task.id, "home")]


async def test_a_card_parked_again_counts_once_for_the_task_it_is_on(user_id, capture):
    """The same call proposed again after its answer parks a new card under
    the same review id, once a newer task is open in the chat. The earlier
    park's link is answered; the new card's answer counts once."""
    chat_id = await new_chat(user_id)
    first = [*plan_left_open(1), *await propose(user_id, chat_id, 3, "call-1")]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Post the launch"), *first])
    ran = await approve_and_run(user_id, chat_id, 5)
    await turn_ends(user_id, chat_id, 2, [ran, assistant_row(6, "Posted it.")])
    await new_task(task_draft(user_id, chat_id, origin_ref="todo-2"))
    again = await propose(user_id, chat_id, 8, "call-2")
    await turn_ends(user_id, chat_id, 3, [user_row(7, "Post it again"), *again])
    card = await _home_card(user_id)
    capture.reset_mock()

    await _answer_on_home(user_id, card)

    answered = sent(capture, "expert_task_answered")
    assert [a["task_id"] for a in answered] == [card.task.id]


async def test_two_parks_of_one_card_answered_alike_are_two_answers(user_id, capture):
    """The same call proposed again after its answer, while the task still
    has a step to do, parks a new card under the same review id, on the same
    task. Both answered the same way on the
    same day are two answers, each under its own key, so PostHog keeps both;
    a retry of either keeps its key."""
    chat_id = await new_chat(user_id)
    first = [*plan_left_open(1), *await propose(user_id, chat_id, 3, "call-1")]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Post the launch"), *first])
    first_card = await _home_card(user_id)
    capture.reset_mock()
    await _answer_on_home(user_id, first_card)
    await _answer_on_home(user_id, first_card)
    ran = await approve_and_run(user_id, chat_id, 5)
    await turn_ends(user_id, chat_id, 2, [ran, assistant_row(6, "Posted it.")])
    again = await propose(user_id, chat_id, 8, "call-2")
    await turn_ends(user_id, chat_id, 3, [user_row(7, "Post it again"), *again])
    second_card = await _home_card(user_id)
    await _answer_on_home(user_id, second_card)

    assert second_card.task.id == first_card.task.id
    keys = [
        call.kwargs["uuid"]
        for call in capture.call_args_list
        if call.kwargs["event"] == "expert_task_answered"
    ]
    assert len(keys) == 3
    assert keys[0] == keys[1] != keys[2]
