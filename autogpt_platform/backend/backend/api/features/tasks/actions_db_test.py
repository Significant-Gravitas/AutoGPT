"""What a person does to a task, against the real database: a chat's tasks,
track, seen, stop tracking, give it to someone else, and the next step."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatSession, ExpertTask

from backend.copilot import db as chat_db
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_expert, task_draft
from backend.data.expert_task_models import (
    ExpertTaskChanges,
    ExpertTaskLinkDraft,
    ExpertTaskNextStep,
)
from backend.util.json import SafeJson

from . import next_step, reassign

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def _task(user_id: str, chat: str, status=ExpertTaskStatus.WORKING, **fields):
    task = await expert_tasks.create_expert_task(task_draft(user_id, chat, **fields))
    await ExpertTask.prisma().update(where={"id": task.id}, data={"status": status})
    return task.id


async def _offer(user_id: str, task_id: str, cron: str | None = None) -> None:
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    step = ExpertTaskNextStep(
        ask="Want this every weekday?",
        button="Yes, every weekday",
        title="Morning digest",
        prompt="Send me the digest",
        cron=cron,
    )
    written = await expert_tasks.update_expert_task(
        task_id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges(next_step=step),
        events=[],
    )
    assert written is not None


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
    assert seen.json()["seen"] is True
    assert stopped.json()["status"] == "CANCELLED"
    assert stopped_again.status_code == 200
    events = await expert_tasks.list_task_events(task_id, user_id)
    assert [event.kind for event in events] == ["created", "seen", "cancelled"]
    assert events[-1].data["reason"] == "untracked"


async def test_skip_refuses_a_closed_task(user_id, client_for, tasks_on):
    task_id = await _task(user_id, await new_chat(user_id), ExpertTaskStatus.DONE)
    async with client_for(user_id) as client:
        response = await client.post(f"/api/tasks/{task_id}/skip")
    assert response.status_code == 409


async def test_yes_without_a_cadence_sends_the_step_once(
    user_id, client_for, tasks_on, mocker
):
    expert = await new_expert(user_id)
    chat = await new_chat(user_id, expert)
    task_id = await _task(user_id, chat, ExpertTaskStatus.DONE, expert_id=expert)
    await _offer(user_id, task_id)
    send = mocker.patch.object(next_step, "send_to_chat", new=AsyncMock())

    async with client_for(user_id) as client:
        first = await client.post(
            f"/api/tasks/{task_id}/next-step", json={"accept": True}
        )
        second = await client.post(
            f"/api/tasks/{task_id}/next-step", json={"accept": True}
        )

    assert first.status_code == 200, first.text
    body = first.json()
    assert body["turn_started"] is True
    assert body["task"]["next_step"]["state"] == "accepted"
    started = body["next_task"]
    assert started["origin"] == "STARTER" and started["title"] == "Morning digest"
    assert started["session_id"] == chat and started["expert"]["id"] == expert
    assert started["start_message_id"] == send.await_args.kwargs["message_id"]
    assert send.await_count == 1
    assert send.await_args.kwargs["message"] == "Send me the digest"
    assert second.json()["next_task"]["id"] == started["id"]


async def test_a_failed_send_offers_the_step_again(
    user_id, client_for, tasks_on, mocker
):
    task_id = await _task(user_id, await new_chat(user_id), ExpertTaskStatus.DONE)
    await _offer(user_id, task_id)
    mocker.patch.object(
        next_step,
        "send_to_chat",
        new=AsyncMock(side_effect=HTTPException(status_code=429, detail="limit")),
    )
    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/next-step", json={"accept": True}
        )
    assert response.status_code == 429
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None and task.next_step is not None
    assert task.next_step.state == "offered"


async def test_yes_with_a_cadence_schedules_a_routine_and_a_task(
    user_id, client_for, tasks_on, mocker
):
    expert = await new_expert(user_id)
    chat = await new_chat(user_id, expert)
    task_id = await _task(user_id, chat, ExpertTaskStatus.DONE, expert_id=expert)
    await _offer(user_id, task_id, cron="0 9 * * 1-5")
    routine = SimpleNamespace(id="routine-1")
    create = mocker.patch.object(
        next_step.experts_db, "create_routine", new=AsyncMock(return_value=routine)
    )
    enable = mocker.patch.object(
        next_step.experts_db, "enable_routine", new=AsyncMock(return_value=routine)
    )

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/next-step", json={"accept": True}
        )

    body = response.json()
    assert body["routine_id"] == "routine-1"
    assert body["next_task"]["status"] == "SCHEDULED"
    assert body["next_task"]["origin"] == "SCHEDULE"
    assert create.await_args.kwargs["crons"] == ["0 9 * * 1-5"]
    assert create.await_args.kwargs["session_id"] == chat
    assert enable.await_args.kwargs["pinned_session_id"] == chat
    links = await expert_tasks.list_task_links(body["next_task"]["id"], user_id)
    assert [(link.kind, link.ref_id) for link in links] == [("routine", "routine-1")]


async def test_no_records_the_answer(user_id, client_for, tasks_on):
    task_id = await _task(user_id, await new_chat(user_id), ExpertTaskStatus.DONE)
    await _offer(user_id, task_id)
    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/next-step", json={"accept": False}
        )
        flipped = await client.post(
            f"/api/tasks/{task_id}/next-step", json={"accept": True}
        )
    assert response.json()["task"]["next_step"]["state"] == "declined"
    assert response.json()["next_task"] is None
    assert flipped.status_code == 409


async def test_give_it_to_someone_else_moves_the_task(
    user_id, client_for, tasks_on, mocker
):
    max_id = await new_expert(user_id)
    remy_id = await new_expert(user_id)
    otto_chat = await new_chat(user_id)
    max_chat = await new_chat(user_id, max_id)
    task_id = await _task(
        user_id,
        max_chat,
        ExpertTaskStatus.STUCK,
        expert_id=max_id,
        from_session_id=otto_chat,
    )
    send = mocker.patch.object(reassign, "send_to_chat", new=AsyncMock())

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/reassign", json={"expert_id": remy_id}
        )
        pointers = (await client.get(f"/api/tasks/chat/{otto_chat}")).json()

    moved = response.json()
    assert response.status_code == 200, response.text
    assert moved["expert"]["id"] == remy_id and moved["origin"] == "HANDOFF"
    assert moved["session_id"] not in (max_chat, otto_chat)
    assert moved["from_session_id"] == otto_chat
    assert send.await_args.kwargs["session_id"] == moved["session_id"]
    old = await expert_tasks.get_expert_task(task_id, user_id)
    assert old is not None and old.status == ExpertTaskStatus.CANCELLED
    assert {view["id"] for view in pointers["pointers"]} == {task_id, moved["id"]}
    open_pointers = [v for v in pointers["pointers"] if v["status"] != "CANCELLED"]
    assert [v["id"] for v in open_pointers] == [moved["id"]]


async def test_a_moved_task_keeps_its_chats_approval_mode(
    user_id, client_for, tasks_on, mocker
):
    """An Ask-first chat cannot hand its work to a chat that runs it unasked."""
    max_id = await new_expert(user_id)
    remy_id = await new_expert(user_id)
    max_chat = await new_chat(user_id, max_id)
    await ChatSession.prisma().update(
        where={"id": max_chat},
        data={"metadata": SafeJson({"autopilot_mode": "ask_first"})},
    )
    task_id = await _task(user_id, max_chat, ExpertTaskStatus.STUCK, expert_id=max_id)
    mocker.patch.object(reassign, "send_to_chat", new=AsyncMock())

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/reassign", json={"expert_id": remy_id}
        )

    assert response.status_code == 200, response.text
    moved_chat = await chat_db.get_chat_session_metadata(response.json()["session_id"])
    assert moved_chat is not None
    assert moved_chat.metadata.autopilot_mode == "ask_first"


async def _refused_move(user_id: str, client_for, mocker, *, running=False, link=None):
    max_id = await new_expert(user_id)
    remy_id = await new_expert(user_id)
    max_chat = await new_chat(user_id, max_id)
    status = ExpertTaskStatus.SCHEDULED if link else ExpertTaskStatus.NEEDS_YOU
    task_id = await _task(user_id, max_chat, status, expert_id=max_id)
    if running:
        await ChatSession.prisma().update(
            where={"id": max_chat}, data={"chatStatus": "running"}
        )
    if link:
        await expert_tasks.link_task(
            task_id, user_id, ExpertTaskLinkDraft(kind=link, ref_id=f"{link}-1")
        )
    send = mocker.patch.object(reassign, "send_to_chat", new=AsyncMock())
    chats_before = await ChatSession.prisma().count(where={"userId": user_id})
    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/reassign", json={"expert_id": remy_id}
        )
    assert response.status_code == 409, response.text
    send.assert_not_awaited()
    assert await ChatSession.prisma().count(where={"userId": user_id}) == chats_before
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None and task.status == status
    return response.json()["detail"]


async def test_a_task_mid_step_does_not_move(user_id, client_for, tasks_on, mocker):
    detail = await _refused_move(user_id, client_for, mocker, running=True)
    assert "current step" in detail


@pytest.mark.parametrize("kind", ["routine", "followup"])
async def test_a_repeating_task_does_not_move(
    user_id, client_for, tasks_on, mocker, kind
):
    detail = await _refused_move(user_id, client_for, mocker, link=kind)
    assert "repeat" in detail
