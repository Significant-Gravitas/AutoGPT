"""What the keeper records of a task that needs the person, as Otto's task
email reads it, turn by turn against the real Postgres: each new ask is told
once, the same words asked anew are told again, and an ask that only shrinks
is not told again."""

from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from prisma.models import ChatSession as PrismaChatSession

from backend.copilot.model import ChatMessage
from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    BASE_TIME,
    assistant_row,
    at,
    call_row,
    held_result,
    save_rows,
    tool_row,
    user_row,
)
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.copilot.tasks.signals import APPROVAL_TYPE, QUESTION_TYPE
from backend.data import expert_task_emails
from backend.data.expert_task_email_fixtures import QUIET, window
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


@pytest.fixture(autouse=True)
def waiting_cards(mocker) -> list[str]:
    """The chat's approval cards still waiting: none unless a test says."""
    cards: list[str] = []
    reviews = MagicMock()
    reviews.get_pending_reviews_for_chat_session = AsyncMock(
        side_effect=lambda *_: [MagicMock(node_exec_id=card) for card in cards]
    )
    mocker.patch.object(keeper, "review_db", return_value=reviews)
    return cards


def _card(sequence: int, call_id: str, review_id: str) -> list[ChatMessage]:
    """An approval card the gate parked for a call."""
    return [
        call_row(sequence, call_id, "send_email", {}),
        tool_row(
            sequence + 1,
            call_id,
            {"type": APPROVAL_TYPE, "tool_name": "send_email", "review_id": review_id},
        ),
    ]


async def _question(chat_id: str, sequence: int, call_id: str) -> list[ChatMessage]:
    """A question the Expert asked, left open on the chat."""
    await PrismaChatSession.prisma().update(
        where={"id": chat_id},
        data={
            "metadata": SafeJson(
                {
                    "pending_question": {
                        "text": f"Question {call_id}?",
                        "asked_at": at(sequence).isoformat(),
                    }
                }
            )
        },
    )
    return [
        call_row(sequence, call_id, "ask_question", {}),
        tool_row(sequence + 1, call_id, {"type": QUESTION_TYPE, "message": "?"}),
    ]


async def _turn_ends(
    user_id: str, chat_id: str, turn: int, rows: Sequence[ChatMessage]
) -> None:
    await save_rows(chat_id, rows)
    await keep_tasks_after_turn(
        TurnEnd(
            user_id=user_id,
            session_id=chat_id,
            turn_id=f"turn-{turn}",
            started_at=BASE_TIME,
            outcome="completed",
        )
    )


async def _emailed(user_id: str) -> list[str | None]:
    """What Otto's email tells once the newest ask has been quiet: what each
    task it names waits on."""
    now = datetime.now(UTC) + QUIET + timedelta(minutes=1)
    due = await expert_task_emails.list_due_task_emails(user_id, window(now))
    told = await expert_task_emails.record_task_emails_sent(
        user_id, [d.sent() for d in due], window(now)
    )
    return [task.waiting_on for task in told]


async def test_an_ask_that_only_shrinks_is_not_told_again(user_id, waiting_cards):
    chat_id = await new_chat(user_id)
    waiting_cards.append("review-1")
    await _turn_ends(
        user_id,
        chat_id,
        1,
        [user_row(0, "Email the venues"), *_card(1, "c1", "review-1")],
    )
    assert await _emailed(user_id) == ["Your OK on 1 action"]

    waiting_cards.append("review-2")
    await _turn_ends(
        user_id,
        chat_id,
        2,
        [user_row(3, "And the caterer"), *_card(4, "c2", "review-2")],
    )
    assert await _emailed(user_id) == ["Your OK on 2 actions"]

    waiting_cards.remove("review-2")
    answer = held_result(
        6, review_id="review-2", tool_call_id="c2", outcome="approved", succeeded=True
    )
    await _turn_ends(user_id, chat_id, 3, [answer])
    assert await _emailed(user_id) == []


async def test_an_approval_answered_and_another_parked_in_one_turn_is_told(
    user_id, waiting_cards
):
    chat_id = await new_chat(user_id)
    waiting_cards.append("review-1")
    await _turn_ends(
        user_id,
        chat_id,
        1,
        [user_row(0, "Email the venues"), *_card(1, "c1", "review-1")],
    )
    assert await _emailed(user_id) == ["Your OK on 1 action"]

    waiting_cards[:] = ["review-2"]
    answer = held_result(
        3, review_id="review-1", tool_call_id="c1", outcome="approved", succeeded=True
    )
    await _turn_ends(user_id, chat_id, 2, [answer, *_card(4, "c2", "review-2")])

    assert await _emailed(user_id) == ["Your OK on 1 action"]


async def test_a_question_answered_and_another_asked_in_one_turn_is_told(user_id):
    chat_id = await new_chat(user_id)
    asked = await _question(chat_id, 1, "q1")
    await _turn_ends(user_id, chat_id, 1, [user_row(0, "Plan the trip"), *asked])
    assert await _emailed(user_id) == ["Your answer"]

    asked = await _question(chat_id, 4, "q2")
    await _turn_ends(user_id, chat_id, 2, [user_row(3, "In May"), *asked])
    assert await _emailed(user_id) == ["Your answer"]

    await _turn_ends(user_id, chat_id, 3, [assistant_row(6, "I will wait for you.")])
    assert await _emailed(user_id) == []
