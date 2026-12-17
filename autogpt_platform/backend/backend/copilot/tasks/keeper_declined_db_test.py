"""Tasks that finish on their answers, through the real keeper against
Postgres.

The Expert plans five folders and asks for an OK on each; the person sends
three and declines two. Its next reply ticks what ran and leaves the two
declined parts open, one renamed to say so, as the Expert in the preview
did: its to-do list has no "not done" state. The task still ends Done with
"3 created, 2 not created", and Home stops saying the Expert works. A task
with no to-do list ends Done once the reply that took its answers ends with
nothing open.
"""

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus

from backend.api.features.tasks.sources import load_home_feed
from backend.copilot.tasks import keeper
from backend.copilot.tasks.approvals import result_line
from backend.copilot.tasks.chat_rows_fixtures import assistant_row, todo_call, user_row
from backend.copilot.tasks.keeper_asks_fixtures import approve, card, decline, turn_ends
from backend.copilot.tasks.mcp_card_fixtures import approve_and_run, propose
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user
from backend.notifications import review_alerts

pytestmark = pytest.mark.asyncio(loop_scope="session")
S = ExpertTaskStatus
TOOL = "create_folder"
FOLDERS = [f"Create folder Test {n}" for n in range(1, 6)]
DECLINED = {2, 4}


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    mocker.patch.object(review_alerts, "tasks_enabled", return_value=True)


async def _asks_for_five(user_id: str, chat_id: str) -> None:
    """The first reply: the plan as a to-do list and five cards."""
    rows = [
        user_row(0, "Plan it as a to-do list, then create folders Test 1 to 5"),
        *todo_call(
            1,
            "todo-1",
            ("Plan the folders", "in_progress"),
            *((name, "pending") for name in FOLDERS),
        ),
    ]
    for n in range(1, 6):
        rows += await card(user_id, chat_id, 1 + 2 * n, f"folder-{n}", tool=TOOL)
    rows.append(assistant_row(13, "I need your OK to make the five folders."))
    await turn_ends(user_id, chat_id, 1, rows)


async def _reply_after_the_answers(user_id: str, chat_id: str) -> None:
    """The wake turn: three made, two declined, and a to-do list that leaves
    Test 2 in progress under a new name and Test 4 to do."""
    rows = []
    for n in range(1, 6):
        answer = decline if n in DECLINED else approve
        rows.append(await answer(chat_id, 13 + n, f"folder-{n}", tool=TOOL))
    rows += todo_call(
        19,
        "todo-2",
        ("Plan the folders", "completed"),
        ("Create folder Test 1", "completed"),
        ("Create folder Test 2 (you declined, not created)", "in_progress"),
        ("Create folder Test 3", "completed"),
        ("Create folder Test 4", "pending"),
        ("Create folder Test 5", "completed"),
    )
    rows.append(
        assistant_row(21, "Made Test 1, 3 and 5. You declined Test 2 and Test 4.")
    )
    await turn_ends(user_id, chat_id, 2, rows)


async def test_a_task_with_declined_parts_ends_done(user_id):
    expert_id = await new_expert(user_id)
    chat_id = await new_chat(user_id, expert_id)
    await _asks_for_five(user_id, chat_id)
    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert (task.status, task.waiting_on) == (S.NEEDS_YOU, "Your OK on 5 actions")

    await _reply_after_the_answers(user_id, chat_id)

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.status == S.DONE and task.finished_at is not None
    assert (task.standing, task.waiting_on) == (None, None)
    assert task.result is not None
    assert (task.result.verb, task.result.sent, task.result.not_sent) == (
        "created",
        3,
        2,
    )
    assert result_line(task.result) == "3 created, 2 not created"
    assert [step.state for step in task.steps if step.state == "doing"] == []
    events = await expert_tasks.list_task_events(task.id, user_id)
    [decided] = [e for e in events if e.kind == "keeper_decision"][-1:]
    assert decided.data == {"status": "DONE", "reason": "declined_parts_closed"}


async def test_home_stops_saying_the_expert_works_once_the_parts_are_declined(
    user_id,
):
    expert_id = await new_expert(user_id)
    chat_id = await new_chat(user_id, expert_id)
    await _asks_for_five(user_id, chat_id)
    await _reply_after_the_answers(user_id, chat_id)

    feed = await load_home_feed(user_id, datetime.now(UTC))

    [row] = [r for r in feed.team if r.expert and r.expert.id == expert_id]
    assert row.state != "working"
    assert (row.working, row.working_tasks) == (0, [])
    assert feed.summary.working == 0
    [result] = [c for c in feed.cards if c.kind == "result"]
    assert result.task.status == S.DONE


async def test_a_task_with_no_to_do_list_ends_done_once_its_answers_are_in(user_id):
    chat_id = await new_chat(user_id)
    asked = await propose(user_id, chat_id, 1, "call-1")
    await turn_ends(user_id, chat_id, 1, [user_row(0, "Post the launch"), *asked])
    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert (task.status, task.steps) == (S.NEEDS_YOU, [])

    ran = await approve_and_run(user_id, chat_id, 3)
    await turn_ends(user_id, chat_id, 2, [ran, assistant_row(4, "Posted it.")])

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.status == S.DONE
    assert result_line(task.result) == "1 posted"
    feed = await load_home_feed(user_id, datetime.now(UTC))
    assert feed.summary.working == 0
    assert [row.state for row in feed.team] == ["new_result"]
