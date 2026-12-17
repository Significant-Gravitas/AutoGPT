"""The answer to a finished task's next step, against the real database: yes
now, yes on a cadence, no, and what a failure leaves behind."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException
from prisma.enums import ExpertTaskStatus
from prisma.models import ChatSession

from backend.copilot.rate_limit import UserPaywalledError
from backend.copilot.session_permissions import BUILDER_BLOCKED_TOOLS
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import (
    new_chat,
    new_expert,
    new_task,
    task_draft,
)
from backend.data.expert_task_models import ExpertTaskChanges, ExpertTaskNextStep
from backend.util.json import SafeJson

from . import next_step

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def _task(user_id: str, chat: str, status=ExpertTaskStatus.WORKING, **fields):
    return await new_task(task_draft(user_id, chat, **fields), status)


async def _offer(
    user_id: str,
    task_id: str,
    cron: str | None = None,
    button: str = "Yes, every weekday",
) -> None:
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    step = ExpertTaskNextStep(
        ask="Want this every weekday?",
        button=button,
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
    await _offer(user_id, task_id, button="Yes, send it now")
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
    # The person's message is the button they clicked, never the prompt the
    # model wrote behind it, which they did not see.
    assert send.await_args.kwargs["message"] == "Yes, send it now"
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
    # The model worded the step: the routine reaches no connected account
    # until its owner grants it, and runs under the chat's own filter.
    assert create.await_args.kwargs["grants_credentials"] is False
    assert enable.await_args.kwargs["pinned_session_id"] == chat
    assert enable.await_args.kwargs["permissions"] is None
    links = await expert_tasks.list_task_links(body["next_task"]["id"], user_id)
    assert [(link.kind, link.ref_id) for link in links] == [("routine", "routine-1")]


async def test_a_repeat_from_a_builder_chat_keeps_the_builders_filter(
    user_id, client_for, tasks_on, mocker
):
    chat = (
        await ChatSession.prisma().create(
            data={
                "userId": user_id,
                "metadata": SafeJson({"builder_graph_id": "graph-1"}),
            }
        )
    ).id
    task_id = await _task(user_id, chat, ExpertTaskStatus.DONE)
    await _offer(user_id, task_id, cron="0 9 * * 1-5")
    routine = SimpleNamespace(id="routine-1")
    mocker.patch.object(
        next_step.experts_db, "create_routine", new=AsyncMock(return_value=routine)
    )
    enable = mocker.patch.object(
        next_step.experts_db, "enable_routine", new=AsyncMock(return_value=routine)
    )

    async with client_for(user_id) as client:
        response = await client.post(
            f"/api/tasks/{task_id}/next-step", json={"accept": True}
        )

    assert response.status_code == 200, response.text
    permissions = enable.await_args.kwargs["permissions"]
    assert permissions.tools_exclude is True
    assert set(permissions.tools) == set(BUILDER_BLOCKED_TOOLS)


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


async def test_a_repeat_needs_a_plan(user_id, tasks_on, paywalled_user, mocker):
    """Setting up a repeat is paid work, as a schedule is: an account without a
    plan is refused before any routine exists, and the step is offered again
    for when it has one."""
    task_id = await _task(user_id, await new_chat(user_id), ExpertTaskStatus.DONE)
    await _offer(user_id, task_id, cron="0 9 * * 1-5")
    routine = SimpleNamespace(id="routine-1")
    create = mocker.patch.object(
        next_step.experts_db, "create_routine", new=AsyncMock(return_value=routine)
    )
    mocker.patch.object(
        next_step.experts_db, "enable_routine", new=AsyncMock(return_value=routine)
    )
    ctx = RequestContext(
        user_id=user_id,
        org_id="org-test",
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )

    with pytest.raises(UserPaywalledError):
        await next_step.answer_next_step(user_id, task_id, accept=True, ctx=ctx)

    create.assert_not_awaited()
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
