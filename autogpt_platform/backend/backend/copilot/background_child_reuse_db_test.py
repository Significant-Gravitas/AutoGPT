"""A finished background child can take another background task."""

import pytest

from backend.copilot import background_task_db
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
