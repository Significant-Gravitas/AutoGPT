"""An approval card that names no call (an MCP tool's), against the real
Postgres, through the real keeper, Otto's task email, Home, the task view
and the chat's awaiting-review alert: answered and parked again beside
another card, proposed again once a newer task is open in its chat, and
told by the task email while the chat's alert waits on it. Each time it is
one card, held by one task, told once."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
import pytest_asyncio
from prisma.enums import AlertConditionStatus
from prisma.models import AlertCondition

from backend.api.features.tasks.sources import load_home_feed, load_views
from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, save_rows, user_row
from backend.copilot.tasks.keeper_asks_fixtures import emailed, turn_ends
from backend.copilot.tasks.mcp_card_fixtures import (
    TUESDAY,
    approve_and_run,
    plan_left_open,
    propose,
)
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_task, task_draft, task_user
from backend.notifications import review_alerts

pytestmark = pytest.mark.asyncio(loop_scope="session")

ONE = "Your OK on 1 action"
# The email names one waiting card by its headline, as Home asks it.
ONE_TOLD = "Your OK to post an update “We launch on Monday”"


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    mocker.patch.object(review_alerts, "tasks_enabled", return_value=True)


async def test_parked_again_beside_another_card_it_joins_that_card(user_id):
    """Answered, then proposed again in one turn with another card of the same
    kind: one grouped card of the two new parks, the one asked of the
    person, with the earlier, answered call no longer waiting."""
    chat_id = await new_chat(user_id)
    first = [*plan_left_open(1), *await propose(user_id, chat_id, 3, "call-1")]
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Post the launch"), *first])
    assert await emailed(user_id) == [ONE_TOLD]
    ran = await approve_and_run(user_id, chat_id, 5)
    await turn_ends(user_id, chat_id, 2, [ran, assistant_row(6, "Posted it.")])

    rows = [user_row(7, "Post it again, and the Tuesday one")]
    rows += await propose(user_id, chat_id, 8, "call-2")
    rows += await propose(user_id, chat_id, 10, "call-3", TUESDAY)
    await turn_ends(user_id, chat_id, 3, rows)

    assert await emailed(user_id) == ["Your OK on 2 new actions"]
    feed = await load_home_feed(user_id, datetime.now(UTC))
    assert [
        (card.ask, [part.tool_call_id for part in card.approvals])
        for card in feed.cards
    ] == [("OK to post an update, all 2?", ["call-2", "call-3"])]
    assert feed.summary.needs_you == 1
    tasks = await expert_tasks.list_chat_tasks(chat_id, user_id)
    [view] = await load_views(user_id, tasks)
    parts = {part.tool_call_id: (part.state, part.waiting) for part in view.approvals}
    assert parts == {
        "call-1": ("approved", False),
        "call-2": ("waiting", True),
        "call-3": ("waiting", True),
    }


async def test_proposed_again_once_a_newer_task_is_open_it_stays_one_card(user_id):
    chat_id = await new_chat(user_id)
    first = await propose(user_id, chat_id, 1, "call-1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Post the launch"), *first])
    assert await emailed(user_id) == [ONE_TOLD]
    await new_task(task_draft(user_id, chat_id, origin_ref="todo-2"))

    again = await propose(user_id, chat_id, 4, "call-2")
    await turn_ends(user_id, chat_id, 2, [user_row(3, "Any news?"), *again])

    assert await emailed(user_id) == []
    feed = await load_home_feed(user_id, datetime.now(UTC))
    assert [len(card.approvals) for card in feed.cards] == [1]
    assert feed.summary.needs_you == 1


async def _alert(user_id: str, chat_id: str) -> AlertConditionStatus | None:
    row = await AlertCondition.prisma().find_unique(
        where={
            "userId_causeKey": {
                "userId": user_id,
                "causeKey": f"awaiting_review:chat:{chat_id}",
            }
        }
    )
    return row.status if row else None


async def test_the_chat_alert_waits_for_the_task_and_leaves_the_card_to_it(user_id):
    """The alert raised at the park is held back until the keeper has had
    the card, then resolved: the task email tells the card, once."""
    chat_id = await new_chat(user_id)
    rows = [user_row(0, "Post the launch"), *await propose(user_id, chat_id, 1, "c1")]
    await save_rows(chat_id, rows)
    await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat_id)
    assert await _alert(user_id, chat_id) == AlertConditionStatus.PENDING
    assert await review_alerts.sync_chat_review_alert(user_id, chat_id) is True

    await turn_ends(user_id, chat_id, 1, [])
    assert await emailed(user_id) == [ONE_TOLD]
    await review_alerts.sync_awaiting_review(user_id, chat_session_id=chat_id)

    assert await _alert(user_id, chat_id) == AlertConditionStatus.RESOLVED
