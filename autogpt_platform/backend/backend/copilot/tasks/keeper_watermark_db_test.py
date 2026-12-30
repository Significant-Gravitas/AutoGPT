"""Where each keeper run starts reading a chat with more than one task,
against the real Postgres: a task whose keeping failed reads its rows again
on the next run, and no other task counts its rows."""

from collections.abc import AsyncIterator
from unittest.mock import patch

import pytest
import pytest_asyncio

from backend.copilot.tasks import keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    assistant_row,
    at,
    held_result,
    save_rows,
    user_row,
)
from backend.copilot.tasks.keeper import keep_tasks_after_turn
from backend.copilot.tasks.keeper_db_test import _turn
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, task_draft, task_user
from backend.data.expert_task_models import ExpertTask, ExpertTaskLinkDraft

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)


async def _reread(task: ExpertTask) -> ExpertTask:
    fresh = await expert_tasks.get_expert_task(task.id, task.user_id)
    assert fresh is not None
    return fresh


async def _answered(task: ExpertTask) -> int:
    events = await expert_tasks.list_task_events(task.id, task.user_id)
    return sum(event.kind == "answered" for event in events)


async def test_a_task_whose_keeping_failed_reads_its_rows_on_the_next_run(user_id):
    chat_id = await new_chat(user_id)
    failed, kept = [
        await expert_tasks.create_expert_task(
            task_draft(user_id, chat_id, origin_ref=ref)
        )
        for ref in ("todo-failed", "todo-kept")
    ]
    assert await expert_tasks.link_task(
        failed.id,
        user_id,
        ExpertTaskLinkDraft(kind="approval", ref_id="review-1", tool_call_id="call-1"),
    )
    await save_rows(
        chat_id,
        [
            user_row(0, "Send the invoice"),
            held_result(
                1,
                review_id="review-1",
                tool_call_id="call-1",
                outcome="approved",
                succeeded=True,
            ),
        ],
    )
    real_facts = keeper.gather_facts

    async def fail_one(read, task, **kwargs):
        if task.id == failed.id:
            raise RuntimeError("level 1 failed for this task")
        return await real_facts(read, task, **kwargs)

    with patch.object(keeper, "gather_facts", side_effect=fail_one):
        await keep_tasks_after_turn(_turn(user_id, chat_id))
    assert (await _reread(failed)).last_sequence == 0
    assert (await _reread(kept)).last_sequence == 1

    await save_rows(chat_id, [user_row(2, "Thanks"), assistant_row(3, "On it.")])
    await keep_tasks_after_turn(
        _turn(user_id, chat_id, turn_id="turn-2", started_at=at(2))
    )

    failed, kept = await _reread(failed), await _reread(kept)
    assert (failed.last_sequence, kept.last_sequence) == (3, 3)
    assert failed.result is not None and failed.result.sent == 1
    assert await _answered(failed) == 1
    # The answer is the failed task's card's: the other task never counts it.
    assert kept.result is None and await _answered(kept) == 0
