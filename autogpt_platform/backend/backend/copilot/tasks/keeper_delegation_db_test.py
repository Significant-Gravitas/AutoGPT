"""Work Otto gives a teammate with ``delegate_to_expert``, through the real
keepers against Postgres.

The task lives in the teammate's thread, handed out from Otto's chat, so
Otto's chat points to it and Home shows the teammate working. The thread
reports in its final message, so once the teammate's turn completes with
nothing open the task is Done, with the file it saved as its result: the
pointer in Otto's chat shows it, and so does Home. A delegation the teammate
finished within the wait is a task too.
"""

from collections.abc import AsyncIterator
from datetime import UTC, datetime

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ChatSession as PrismaChatSession

from backend.api.features.tasks import routes
from backend.api.features.tasks.sources import load_home_feed
from backend.copilot.model import ChatMessage
from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    call_row,
    tool_row,
    user_row,
)
from backend.copilot.tasks.keeper_asks_fixtures import turn_ends
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_expert, task_user
from backend.notifications import review_alerts
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")
S = ExpertTaskStatus


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    mocker.patch.object(review_alerts, "tasks_enabled", return_value=True)


async def _teammate_thread(user_id: str, expert_id: str, from_id: str) -> str:
    row = await PrismaChatSession.prisma().create(
        data={
            "userId": user_id,
            "expertId": expert_id,
            "metadata": SafeJson(
                {"delegated_by_session_id": from_id, "delegated_by_expert_id": None}
            ),
        }
    )
    return row.id


def _otto_delegates(thread: str, status: str) -> list[ChatMessage]:
    """Otto's turn: the ask, the delegation and its answer, the reply."""
    return [
        user_row(0, "Ask Scout for the weekly report"),
        call_row(
            1,
            "call-d",
            "delegate_to_expert",
            {"expert_id": "scout", "prompt": "Write the weekly report"},
        ),
        tool_row(
            2,
            "call-d",
            {"type": "mcp_tool_output", "status": status, "sub_session_id": thread},
        ),
        assistant_row(3, "Scout has the weekly report."),
    ]


def _teammate_reports(otto_chat: str) -> list[ChatMessage]:
    """The teammate's turn: the work Otto sent, a saved file, the report."""
    return [
        user_row(
            0,
            "[Delegated task from Otto, a teammate on this user's team — not "
            "the user.]\n\nWrite the weekly report",
            from_session_id=otto_chat,
            from_expert_id=None,
        ),
        call_row(
            1,
            "call-f",
            "write_workspace_file",
            {"filename": "report.md", "content": "# Weekly report"},
        ),
        tool_row(
            2,
            "call-f",
            {
                "type": "workspace_file_written",
                "file_id": "file-1",
                "name": "report.md",
                "message": "Saved report.md",
            },
        ),
        assistant_row(3, "The weekly report is in report.md."),
    ]


async def test_work_given_to_a_teammate_is_their_task_until_it_comes_back_done(
    user_id,
):
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)

    await turn_ends(user_id, otto_chat, 1, _otto_delegates(thread, "running"))

    assert await expert_tasks.list_chat_tasks(otto_chat, user_id) == []
    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert (task.origin, task.status, task.from_session_id, task.expert_id) == (
        ExpertTaskOrigin.HANDOFF,
        S.WORKING,
        otto_chat,
        expert_id,
    )
    feed = await load_home_feed(user_id, datetime.now(UTC))
    [row] = [r for r in feed.team if r.expert and r.expert.id == expert_id]
    assert (row.state, row.working) == ("working", 1)

    await turn_ends(user_id, thread, 2, _teammate_reports(otto_chat))

    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert task.status == S.DONE and task.finished_at is not None
    assert task.result is not None
    assert [file.name for file in task.result.files] == ["report.md"]
    events = await expert_tasks.list_task_events(task.id, user_id)
    [decided] = [e for e in events if e.kind == "keeper_decision"][-1:]
    assert decided.data == {"status": "DONE", "reason": "delegation_answered"}

    chat = await routes.list_chat_tasks(otto_chat, user_id=user_id)
    assert chat.tasks == []
    [pointer] = chat.pointers
    assert (pointer.id, pointer.status) == (task.id, S.DONE)
    assert pointer.result is not None
    assert [file.name for file in pointer.result.files] == ["report.md"]

    feed = await load_home_feed(user_id, datetime.now(UTC))
    [result] = [c for c in feed.cards if c.kind == "result"]
    assert result.task.id == task.id
    [row] = [r for r in feed.team if r.expert and r.expert.id == expert_id]
    assert row.state != "working"


async def test_a_delegation_finished_within_the_wait_is_a_task_too(user_id):
    """The teammate's turn ended before Otto's: its keeper started the work's
    task and finished it, and Otto's keeper finds that task, starting no
    other."""
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)

    await turn_ends(user_id, thread, 1, _teammate_reports(otto_chat))
    await turn_ends(user_id, otto_chat, 2, _otto_delegates(thread, "completed"))

    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert (task.status, task.from_session_id) == (S.DONE, otto_chat)
    assert task.title == "Write the weekly report"
    assert await expert_tasks.list_chat_tasks(otto_chat, user_id) == []
    assert [
        t.id for t in await expert_tasks.list_pointer_tasks(otto_chat, user_id)
    ] == [task.id]


async def test_a_teammate_waiting_on_the_person_keeps_the_task_open(user_id):
    expert_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    thread = await _teammate_thread(user_id, expert_id, otto_chat)
    await turn_ends(user_id, otto_chat, 1, _otto_delegates(thread, "running"))
    rows = [
        _teammate_reports(otto_chat)[0],
        call_row(1, "call-run", "run_agent", {}),
        tool_row(2, "call-run", {"type": "need_login", "message": "connect"}),
        assistant_row(3, "I need you to connect your sheet first."),
    ]

    await turn_ends(user_id, thread, 2, rows)

    [task] = await expert_tasks.list_chat_tasks(thread, user_id)
    assert (task.status, task.waiting_on) == (S.NEEDS_YOU, "You to connect an account")
