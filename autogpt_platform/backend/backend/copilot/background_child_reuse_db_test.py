"""A finished background child can take another background task."""

import pytest

from backend.copilot import background_delivery, background_task_db
from backend.copilot.background_subtasks_db_test import World, world
from backend.copilot.background_task import BackgroundTask
from backend.copilot.context import set_current_turn_id, set_execution_context
from backend.copilot.executor import utils
from backend.copilot.model import get_chat_session

pytestmark = pytest.mark.asyncio(loop_scope="session")

# Imported so pytest registers the shared database fixture.
_ = world


async def test_a_finished_child_can_run_a_second_background_task(world: World):
    first = await world.launch()
    await world.finish_parent()
    await world.finish_child(first)

    turn_id = await utils.schedule_chat_turn(
        session_id=world.parent.session_id,
        user_id=world.user_id,
        message="Ask again",
        organization_id=world.organization_id,
        team_id=world.team_id,
    )
    assert turn_id
    parent = await get_chat_session(world.parent.session_id, world.user_id)
    assert parent
    set_execution_context(world.user_id, parent)
    set_current_turn_id(turn_id)

    second = BackgroundTask(
        id="second-background-task",
        user_id=world.user_id,
        parent_session_id=world.parent.session_id,
        child_session_id=first.child_session_id,
        launch_turn_id=turn_id,
        child_turn_id="second-child-turn",
        deadline=first.deadline,
        context=first.context,
    )
    await background_task_db.create_background_task(second, "Find the answer again", {})

    stored = await background_task_db.get_background_task(second.id, world.user_id)
    assert stored and stored.child_session_id == first.child_session_id
    recorded = await background_task_db.background_child_result(
        first.child_session_id, world.user_id
    )
    assert recorded is not None
    assert recorded.outcome is None
    assert recorded.parent_session_id == world.parent.session_id


async def test_background_delegation_wakes_only_the_launching_chat(world: World):
    from prisma.models import Expert

    from backend.copilot.model import get_chat_session
    from backend.copilot.tool_call_context import tool_call_context
    from backend.copilot.tools.delegate_to_expert import DelegateToExpertTool
    from backend.copilot.tools.get_sub_session_result import GetSubSessionResultTool

    teammate = await Expert.prisma().create(
        data={
            "ownerUserId": world.user_id,
            "name": "Bea",
            "role": "Research",
            "identity": "Looks things up.",
            "organizationId": world.organization_id,
            "teamId": world.team_id,
        }
    )
    set_execution_context(world.user_id, world.parent, envelope=world.envelope)
    set_current_turn_id(world.envelope.tree_id)
    with tool_call_context("delegate-launch"):
        launched = await DelegateToExpertTool()._execute(
            user_id=world.user_id,
            session=world.parent,
            expert_id=teammate.id,
            prompt="Find the answer",
            background=True,
        )
    assert launched.background_task_id
    child = await get_chat_session(launched.sub_session_id, world.user_id)
    assert child and child.expert_id == teammate.id

    task = await background_task_db.get_background_task(
        launched.background_task_id, world.user_id
    )
    assert task and task.context.child_scope
    assert task.context.child_scope.expert_id == teammate.id
    await world.finish_parent()
    await world.finish_child(task)
    await background_delivery.reconcile_background_subtasks()
    await background_delivery.reconcile_background_subtasks()

    wakes = [
        call.kwargs
        for call in world.published.await_args_list
        if call.kwargs.get("session_id") == world.parent.session_id
    ]
    assert len(wakes) == 1
    assert wakes[0]["turn_id"] == task.wake_id
    assert f'background_task_id="{task.id}"' in wakes[0]["message"]
    other_wakes = [
        call.kwargs
        for call in world.published.await_args_list
        if call.kwargs.get("session_id")
        not in (
            world.parent.session_id,
            task.child_session_id,
        )
    ]
    assert other_wakes == []

    result = await GetSubSessionResultTool()._execute(
        world.user_id,
        world.parent,
        sub_session_id=task.child_session_id,
        wait_if_running=0,
        background_task_id=task.id,
    )
    assert result.status == "completed"
    assert "The answer is 42." in (result.response or result.message or "")


async def test_a_plain_later_message_keeps_the_background_answer(world: World):
    from backend.copilot.model import ChatMessage, append_and_save_message

    task = await world.launch()
    await world.finish_parent()
    await world.finish_child(task)
    await append_and_save_message(
        task.child_session_id,
        ChatMessage(
            role="user",
            content="Thanks, one more question.",
            metadata={"from_session_id": world.parent.session_id},
        ),
    )
    kept = await background_task_db.background_child_result(
        task.child_session_id, world.user_id
    )
    assert kept is not None and kept.outcome == "completed"
    assert kept.response_text == "The answer is 42."

    await append_and_save_message(
        task.child_session_id,
        ChatMessage(
            role="user",
            content="Do the next task.",
            metadata={
                "from_session_id": world.parent.session_id,
                "tool_call_id": f"delegate:{world.parent.session_id}",
            },
        ),
    )
    hidden = await background_task_db.background_child_result(
        task.child_session_id, world.user_id
    )
    assert hidden is None


async def test_a_foreground_subtask_message_hides_the_background_answer(
    world: World,
):
    from backend.copilot.model import ChatMessage, append_and_save_message

    task = await world.launch()
    await world.finish_parent()
    await world.finish_child(task)
    kept = await background_task_db.background_child_result(
        task.child_session_id, world.user_id
    )
    assert kept is not None and kept.outcome == "completed"

    await append_and_save_message(
        task.child_session_id,
        ChatMessage(
            role="user",
            content="Continue the subtask.",
            metadata={"tool_call_id": f"sub:{world.parent.session_id}"},
        ),
    )
    assert (
        await background_task_db.background_child_result(
            task.child_session_id, world.user_id
        )
        is None
    )
