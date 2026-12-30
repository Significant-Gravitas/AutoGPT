"""An approval card that names no call (an MCP tool's), answered and parked
again, kept by the real keeper over saved rows against the real Postgres
however the keeper's runs fall: the answer closes the call proposed before
it, never the one proposed after, and only the task whose card it answers
counts it. Home, the task view and the result line read the same."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
import pytest_asyncio

from backend.api.features.tasks.sources import load_home_feed, load_views
from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, user_row
from backend.copilot.tasks.keeper_asks_fixtures import emailed, turn_ends
from backend.copilot.tasks.mcp_card_fixtures import approve_and_run, propose
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_task, task_draft, task_user

pytestmark = pytest.mark.asyncio(loop_scope="session")

ONE = "Your OK on 1 action"
# The email names one waiting card by its headline, as Home asks it.
ONE_TOLD = "Your OK to post an update “We launch on Monday”"
# The task view of a card answered once and parked again: the call that ran
# is answered, the call proposed again is the one waiting.
ANSWERED_THEN_PARKED = [("call-1", "approved", False), ("call-2", "waiting", True)]


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)


async def _card_and_view(user_id: str, chat_id: str):
    feed = await load_home_feed(user_id, datetime.now(UTC))
    cards = [
        [part.tool_call_id for part in card.approvals]
        for card in feed.cards
        if card.task.session_id == chat_id
    ]
    tasks = await expert_tasks.list_chat_tasks(chat_id, user_id)
    [view] = await load_views(user_id, tasks)
    parts = [(part.tool_call_id, part.state, part.waiting) for part in view.approvals]
    return cards, parts, feed.summary.needs_you


async def test_answered_and_parked_again_in_one_keeper_run(user_id):
    """The keeper first reads the chat once the card was proposed, answered
    and proposed again: both calls are linked in that run."""
    chat_id = await new_chat(user_id)
    rows = [user_row(0, "Post the launch")]
    rows += await propose(user_id, chat_id, 1, "call-1")
    rows.append(await approve_and_run(user_id, chat_id, 3))
    rows.append(assistant_row(4, "Posted. Posting again as asked."))
    rows += await propose(user_id, chat_id, 5, "call-2")

    await turn_ends(user_id, chat_id, 1, rows)

    assert await emailed(user_id) == [ONE_TOLD]
    assert await _card_and_view(user_id, chat_id) == (
        [["call-2"]],
        ANSWERED_THEN_PARKED,
        1,
    )


async def test_the_keeper_keeps_the_first_turn_after_the_answer(user_id):
    """Turn 1 parks the card; before the keeper keeps turn 1, the person
    answers it and the wake turn proposes the same call again."""
    chat_id = await new_chat(user_id)
    first = [user_row(0, "Post the launch")]
    first += await propose(user_id, chat_id, 1, "call-1")
    second = [await approve_and_run(user_id, chat_id, 3)]
    second.append(assistant_row(4, "Posted. Posting again as asked."))
    second += await propose(user_id, chat_id, 5, "call-2")

    await turn_ends(user_id, chat_id, 1, first)
    await turn_ends(user_id, chat_id, 2, second)

    assert await emailed(user_id) == [ONE_TOLD]
    assert await _card_and_view(user_id, chat_id) == (
        [["call-2"]],
        ANSWERED_THEN_PARKED,
        1,
    )


async def test_the_answer_to_a_newer_task_s_card_is_not_the_older_task_s(user_id):
    """Task A's card was answered and ran; a newer task B holds the same call
    parked again, and the person answers B's card. One post each."""
    chat_id = await new_chat(user_id)
    first = await propose(user_id, chat_id, 1, "call-1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Post the launch"), *first])
    ran = await approve_and_run(user_id, chat_id, 3)
    await turn_ends(user_id, chat_id, 2, [ran, assistant_row(4, "Posted it.")])
    await new_task(task_draft(user_id, chat_id, origin_ref="todo-2", last_sequence=4))
    again = await propose(user_id, chat_id, 6, "call-2")
    await turn_ends(user_id, chat_id, 3, [user_row(5, "Post it again"), *again])

    ran = await approve_and_run(user_id, chat_id, 8)
    await turn_ends(user_id, chat_id, 4, [ran, assistant_row(9, "Posted again.")])

    tasks = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert [task.result.sent if task.result else 0 for task in tasks] == [1, 1]
