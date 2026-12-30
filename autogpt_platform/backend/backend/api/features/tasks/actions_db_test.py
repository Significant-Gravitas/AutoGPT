"""What a person does to a task, against the real database: a chat's tasks,
track, seen, stop tracking and skip."""

from datetime import UTC, datetime

import pytest
from prisma.enums import ExpertTaskStatus
from prisma.models import ExpertTask

from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import kickoff_row, onboarding_card
from backend.copilot.tasks.keeper_asks_fixtures import turn_ends
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    new_task,
    task_draft,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def _task(user_id: str, chat: str, status=ExpertTaskStatus.WORKING, **fields):
    return await new_task(task_draft(user_id, chat, **fields), status)


async def test_a_chat_lists_its_tasks_and_the_ones_it_handed_out(
    user_id, client_for, tasks_on
):
    expert = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    max_chat = await new_chat(user_id, expert)
    own = await _task(user_id, otto_chat)
    handed = await _task(user_id, max_chat, from_session_id=otto_chat, expert_id=expert)
    async with client_for(user_id) as client:
        response = await client.get(f"/api/tasks/chat/{otto_chat}")
    body = response.json()
    assert [view["id"] for view in body["tasks"]] == [own]
    assert [view["id"] for view in body["pointers"]] == [handed]
    assert body["pointers"][0]["expert"]["id"] == expert


async def test_track_seen_and_stop_tracking(user_id, client_for, tasks_on):
    chat = await new_chat(user_id)
    async with client_for(user_id) as client:
        tracked = await client.post("/api/tasks/track", json={"session_id": chat})
        again = await client.post("/api/tasks/track", json={"session_id": chat})
        task_id = tracked.json()["id"]
        seen = await client.post(f"/api/tasks/{task_id}/seen")
        stopped = await client.post(f"/api/tasks/{task_id}/stop-tracking")
        stopped_again = await client.post(f"/api/tasks/{task_id}/stop-tracking")

    assert tracked.status_code == 200 and tracked.json()["origin"] == "TRACKED"
    assert again.json()["id"] == task_id
    assert seen.status_code == 200 and seen.json()["seen"] is False
    assert stopped.json()["status"] == "CANCELLED"
    assert stopped_again.status_code == 200
    events = await expert_tasks.list_task_events(task_id, user_id)
    assert [event.kind for event in events] == ["created", "cancelled"]
    assert events[-1].data["reason"] == "untracked"


async def test_an_opening_question_stopped_keeps_its_card(
    user_id, client_for, tasks_on, mocker
):
    """Stopped tracking, an Expert's opening question keeps its card in the
    chat, which offers to track the chat again. Only one the keeper closed
    quietly (skipped, or nothing started) leaves the chat."""
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    expert_id = await new_expert(user_id)
    chat = await new_chat(user_id, expert_id)
    kickoff = [kickoff_row(0, expert_id), *onboarding_card(1, "card")]
    await turn_ends(user_id, chat, 1, kickoff)
    [task] = await expert_tasks.list_chat_tasks(chat, user_id)
    async with client_for(user_id) as client:
        stopped = await client.post(f"/api/tasks/{task.id}/stop-tracking")
        listed = (await client.get(f"/api/tasks/chat/{chat}")).json()

    assert stopped.json()["status"] == "CANCELLED"
    [view] = listed["tasks"]
    assert (view["id"], view["title"]) == (task.id, "Getting started")
    assert view["cancel_reason"] == "untracked"


async def test_a_result_seen_before_it_came_is_still_new(user_id, client_for, tasks_on):
    """Only a finished task's result can be seen: marking an open task seen
    leaves its result new on Home when it finishes. Seen once it came, it
    stays on Home for the day, no longer new."""
    task_id = await _task(user_id, await new_chat(user_id))
    async with client_for(user_id) as client:
        early = await client.post(f"/api/tasks/{task_id}/seen")
        await ExpertTask.prisma().update(
            where={"id": task_id},
            data={"status": ExpertTaskStatus.DONE, "finishedAt": datetime.now(UTC)},
        )
        feed = (await client.get("/api/tasks/home")).json()
        seen = await client.post(f"/api/tasks/{task_id}/seen")
        after = (await client.get("/api/tasks/home")).json()

    assert early.json()["seen"] is False
    assert [(c["kind"], c["task"]["id"]) for c in feed["cards"]] == [
        ("result", task_id)
    ]
    assert seen.json()["seen"] is True
    assert [
        (c["kind"], c["task"]["id"], c["task"]["seen"]) for c in after["cards"]
    ] == [("result", task_id, True)]
    assert after["summary"]["new_results"] == 0


async def test_skip_refuses_a_closed_task(user_id, client_for, tasks_on):
    task_id = await _task(user_id, await new_chat(user_id), ExpertTaskStatus.DONE)
    async with client_for(user_id) as client:
        response = await client.post(f"/api/tasks/{task_id}/skip")
    assert response.status_code == 409
