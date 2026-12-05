"""An approval card that names no call (an MCP tool's, which the gate parks
without one) proposed again unchanged while it waits, against the real
Postgres, through the real keeper, Otto's task email and Home. Each identical
proposal returns the same waiting card, and the keeper links each call to
the task on its own; the card is still one thing the person is asked: the
email tells it once, the task waits on one action, and Home shows it as one
card with one part. Parked again under the same id after its answer, it is a
new card, told again."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
import pytest_asyncio
from prisma.models import PendingHumanReview

from backend.api.features.tasks.sources import load_home_feed
from backend.copilot.gate.headline import Headline
from backend.copilot.gate.review import GateReviewPayload, Subject, review_id_for
from backend.copilot.model import ChatMessage
from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    call_row,
    held_result,
    tool_row,
    user_row,
)
from backend.copilot.tasks.keeper_asks_fixtures import emailed, skip, turn_ends
from backend.copilot.tasks.signals import APPROVAL_TYPE
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, task_user
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")

TOOL = "post_update"
ARGS = {"text": "We launch on Monday"}
ONE = "Your OK on 1 action"
ONE_NEW = "Your OK on 1 new action"


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)


async def propose(
    user_id: str, chat_id: str, sequence: int, call_id: str
) -> list[ChatMessage]:
    """The Expert proposes the MCP call: the gate parks a card naming no call
    the first time, and returns the same waiting card while it waits."""
    review_id = review_id_for(chat_id, user_id, TOOL, ARGS)
    if await PendingHumanReview.prisma().find_unique(where={"nodeExecId": review_id}):
        return _rows(chat_id, review_id, sequence, call_id)
    payload = GateReviewPayload(
        tool=TOOL,
        arguments=ARGS,
        tool_call_id="",
        subject=Subject(
            key=f"mcp:example.invalid/mcp::{TOOL}", name=TOOL, effect="send"
        ),
        headline=Headline(ask="Post an update", object="Launch"),
    )
    await PendingHumanReview.prisma().create(
        data={
            "nodeExecId": review_id,
            "userId": user_id,
            "chatSessionId": chat_id,
            "payload": SafeJson(payload.model_dump()),
        }
    )
    return _rows(chat_id, review_id, sequence, call_id)


async def approve_and_run(user_id: str, chat_id: str, sequence: int) -> ChatMessage:
    """The person approves the card; the call runs and spends it."""
    review_id = review_id_for(chat_id, user_id, TOOL, ARGS)
    await PendingHumanReview.prisma().delete(where={"nodeExecId": review_id})
    return held_result(
        sequence,
        review_id=review_id,
        tool_call_id="",
        outcome="approved",
        succeeded=True,
        tool_name=TOOL,
    )


async def asked_once(user_id: str, chat_id: str) -> None:
    """The task waits on one action, and Home shows one card of one part."""
    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.waiting_on == ONE
    feed = await load_home_feed(user_id, datetime.now(UTC))
    assert [(card.kind, len(card.approvals)) for card in feed.cards] == [
        ("approvals", 1)
    ]
    assert feed.cards[0].ask == "OK to post an update “Launch”?"
    assert feed.summary.needs_you == 1


async def test_proposed_again_in_later_turns_the_card_is_told_once(user_id):
    chat_id = await new_chat(user_id)
    first = await propose(user_id, chat_id, 1, "call-1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Post the launch"), *first])
    assert await emailed(user_id) == [ONE]

    again = await propose(user_id, chat_id, 4, "call-2")
    await turn_ends(user_id, chat_id, 2, [user_row(3, "Any news?"), *again])
    later = await propose(user_id, chat_id, 7, "call-3")
    checking = assistant_row(6, "Checking on the launch post.")
    await turn_ends(user_id, chat_id, 3, [checking, *later], scheduled=True)

    assert await emailed(user_id) == []
    await asked_once(user_id, chat_id)


async def test_proposed_twice_in_one_turn_the_card_is_one_action(user_id):
    chat_id = await new_chat(user_id)
    first = await propose(user_id, chat_id, 1, "call-1")
    again = await propose(user_id, chat_id, 3, "call-2")
    await turn_ends(
        user_id, chat_id, 1, [user_row(0, "Post the launch"), *first, *again]
    )

    assert await emailed(user_id) == [ONE]
    await asked_once(user_id, chat_id)


async def test_parked_again_after_its_answer_the_card_is_told_again(user_id):
    """The first card is told, then skipped on Home and answered; the same
    call proposed later opens a new card under the same id."""
    chat_id = await new_chat(user_id)
    first = await propose(user_id, chat_id, 1, "call-1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Post the launch"), *first])
    assert await emailed(user_id) == [ONE]
    await skip(user_id, chat_id)
    ran = await approve_and_run(user_id, chat_id, 3)
    await turn_ends(user_id, chat_id, 2, [ran, assistant_row(4, "Posted it.")])
    await emailed(user_id)

    again = await propose(user_id, chat_id, 6, "call-2")
    await turn_ends(user_id, chat_id, 3, [user_row(5, "Post it again"), *again])

    assert await emailed(user_id) == [ONE_NEW]
    await asked_once(user_id, chat_id)


def _rows(
    chat_id: str, review_id: str, sequence: int, call_id: str
) -> list[ChatMessage]:
    return [
        call_row(sequence, call_id, TOOL, ARGS),
        tool_row(
            sequence + 1,
            call_id,
            {
                "type": APPROVAL_TYPE,
                "tool_name": TOOL,
                "reason": "This posts in your name.",
                "message": "Waiting for your approval.",
                "session_id": chat_id,
                "review_id": review_id,
            },
        ),
    ]
