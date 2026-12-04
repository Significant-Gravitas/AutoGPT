"""The answer to a finished task's next step, against the real database: yes
now, yes on a cadence, no, and what a failure leaves behind."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import HTTPException
from prisma.enums import ExpertTaskStatus

from backend.data import expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    new_task,
    task_draft,
)
from backend.data.expert_task_models import ExpertTaskChanges, ExpertTaskNextStep

from . import next_step

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def _task(user_id: str, chat: str, status=ExpertTaskStatus.WORKING, **fields):
    return await new_task(task_draft(user_id, chat, **fields), status)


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


async def test_a_repeat_that_is_on_is_set_up_once_even_if_its_task_fails(
    user_id, client_for, tasks_on, mocker
):
    """The routine is on: the yes took effect, so a second click does not set
    up a second routine (which would run the step twice on every fire)."""
    task_id = await _task(user_id, await new_chat(user_id), ExpertTaskStatus.DONE)
    await _offer(user_id, task_id, cron="0 9 * * 1-5")
    routine = SimpleNamespace(id="routine-1")
    create = mocker.patch.object(
        next_step.experts_db, "create_routine", new=AsyncMock(return_value=routine)
    )
    mocker.patch.object(
        next_step.experts_db, "enable_routine", new=AsyncMock(return_value=routine)
    )
    mocker.patch.object(
        next_step.expert_tasks,
        "create_expert_task",
        new=AsyncMock(side_effect=RuntimeError("database went away")),
    )

    async with client_for(user_id) as client:
        first = await client.post(
            f"/api/tasks/{task_id}/next-step", json={"accept": True}
        )
        second = await client.post(
            f"/api/tasks/{task_id}/next-step", json={"accept": True}
        )

    assert first.status_code == 200, first.text
    assert first.json()["routine_id"] == "routine-1"
    assert second.status_code == 200, second.text
    assert create.await_count == 1
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None and task.next_step is not None
    assert task.next_step.state == "accepted"


async def test_a_repeat_that_could_not_be_switched_on_is_switched_off(
    user_id, client_for, tasks_on, mocker
):
    task_id = await _task(user_id, await new_chat(user_id), ExpertTaskStatus.DONE)
    await _offer(user_id, task_id, cron="0 9 * * 1-5")
    routine = SimpleNamespace(id="routine-1")
    mocker.patch.object(
        next_step.experts_db, "create_routine", new=AsyncMock(return_value=routine)
    )
    mocker.patch.object(
        next_step.experts_db,
        "enable_routine",
        new=AsyncMock(side_effect=ValueError("That schedule is too frequent.")),
    )
    disable = mocker.patch.object(
        next_step.experts_db, "disable_routine", new=AsyncMock()
    )

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/next-step", json={"accept": True}
        )

    assert response.status_code == 422
    assert disable.await_args.args[2] == "routine-1"
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None and task.next_step is not None
    assert task.next_step.state == "offered"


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
