"""A chat with two open tasks, against the real Postgres: each task counts
only what is its own. An answer goes to the task its card is linked to; what
no link ties to a task (the latest to-do list, an answer no card of a task
holds) goes to the task the run's signals tie to, the newest; and a card
waits only for the task it is linked to, by its parked call."""

import asyncio
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import PendingHumanReview

from backend.copilot.tasks import facts, keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    call_row,
    held_result,
    todo_call,
    tool_row,
    user_row,
)
from backend.copilot.tasks.keeper_asks_fixtures import card, emailed, turn_ends
from backend.copilot.tasks.signals import APPROVAL_TYPE
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_task, task_draft, task_user
from backend.data.expert_task_models import ExpertTask, ExpertTaskLinkDraft
from backend.data.tenancy import tenancy_for_new_row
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


async def _reread(task_id: str, user_id: str) -> ExpertTask:
    task = await expert_tasks.get_expert_task(task_id, user_id)
    assert task is not None
    return task


async def _link(user_id: str, task_id: str, review: str, call: str, state: str):
    assert await expert_tasks.link_task(
        task_id,
        user_id,
        ExpertTaskLinkDraft(
            kind="approval", ref_id=review, tool_call_id=call, state=state
        ),
    )


async def _two_tasks(user_id: str, chat: str) -> tuple[str, str]:
    """Task A waits on the card review-1/call-1; task B, newer, is a
    starter working on its own report."""
    waiting = await new_task(
        task_draft(user_id, chat, origin_ref="call-1", origin=ExpertTaskOrigin.WAITING),
        S.NEEDS_YOU,
    )
    await _link(user_id, waiting, "review-1", "call-1", "waiting")
    starter = await new_task(
        task_draft(
            user_id,
            chat,
            origin_ref="starter",
            origin=ExpertTaskOrigin.STARTER,
            steps=("Write the weekly report",),
        )
    )
    return waiting, starter


async def test_a_result_that_may_have_run_is_told_once_on_its_own_task(user_id):
    chat = await new_chat(user_id)
    waiting, starter = await _two_tasks(user_id, chat)

    lost = held_result(
        1, review_id="review-1", tool_call_id="call-1", outcome="unknown"
    )
    await turn_ends(user_id, chat, 1, [lost])

    a, b = await _reread(waiting, user_id), await _reread(starter, user_id)
    assert a.status == S.NEEDS_YOU
    assert a.waiting_on == "Can't confirm 1. Please check."
    assert a.result is not None and a.result.unconfirmed == 1
    assert (b.status, b.result, b.waiting_on) == (S.WORKING, None, None)
    assert len(await emailed(user_id)) == 1


async def test_an_action_that_failed_leaves_the_other_task_working(user_id):
    chat = await new_chat(user_id)
    waiting, starter = await _two_tasks(user_id, chat)

    failed = held_result(
        1,
        review_id="review-1",
        tool_call_id="call-1",
        outcome="approved",
        succeeded=False,
    )
    await turn_ends(user_id, chat, 1, [failed])

    a, b = await _reread(waiting, user_id), await _reread(starter, user_id)
    assert a.status == S.STUCK and a.result is not None and a.result.failed == 1
    assert (b.status, b.result) == (S.WORKING, None)


async def test_the_latest_to_do_list_and_an_unlinked_answer_go_to_the_newest_task(
    user_id,
):
    chat = await new_chat(user_id)
    waiting, starter = await _two_tasks(user_id, chat)

    await turn_ends(
        user_id,
        chat,
        1,
        [
            user_row(1, "Write the report"),
            *todo_call(
                2, "todo-1", ("Draft it", "in_progress"), ("Send it", "pending")
            ),
            held_result(
                4, review_id="review-9", tool_call_id="call-9", outcome="approved"
            ),
        ],
    )

    a, b = await _reread(waiting, user_id), await _reread(starter, user_id)
    assert [step.name for step in a.steps] == ["Find flights", "Book the hotel"]
    assert a.result is None
    assert [step.name for step in b.steps] == ["Draft it", "Send it"]
    assert b.result is not None and b.result.sent == 1


async def test_a_card_waits_only_for_the_task_it_is_linked_to(user_id):
    """The same call proposed again parks a card under the same review id;
    the older task's link to that review was answered, so only the newer task
    waits on the card."""
    chat = await new_chat(user_id)
    review = f"{chat}:review-X"
    older = await new_task(task_draft(user_id, chat, origin_ref="todo-old"))
    await _link(user_id, older, review, "call-old", "approved")
    newer = await new_task(task_draft(user_id, chat, origin_ref="todo-new"))
    organization_id, team_id = await tenancy_for_new_row(user_id, None)
    await PendingHumanReview.prisma().create(
        data={
            "organizationId": organization_id,
            "teamId": team_id,
            "nodeExecId": review,
            "userId": user_id,
            "chatSessionId": chat,
            "payload": SafeJson({"tool": "send_email", "tool_call_id": "call-X"}),
        }
    )

    await turn_ends(
        user_id,
        chat,
        1,
        [
            user_row(1, "Post it again"),
            call_row(2, "call-X", "send_email", {}),
            tool_row(
                3,
                "call-X",
                {"type": APPROVAL_TYPE, "tool_name": "send_email", "review_id": review},
            ),
        ],
    )

    assert (await _reread(older, user_id)).status == S.WORKING
    new = await _reread(newer, user_id)
    assert (new.status, new.waiting_on) == (S.NEEDS_YOU, "Your OK on 1 action")
    assert await emailed(user_id) == ["Your OK on 1 action"]


async def _hang(*_args, **_kwargs):
    await asyncio.Event().wait()


@pytest.fixture
def short_run(mocker):
    """A run of a few seconds, most of it kept for level 1, and a short wait
    on the scheduler."""
    mocker.patch.object(keeper.config, "task_keeper_timeout_s", 3.0)
    mocker.patch.object(keeper.config, "task_keeper_level1_reserve_s", 1.9)
    mocker.patch.object(facts, "SCHEDULE_READ_S", 0.2)


async def test_a_scheduler_that_never_answers_costs_no_task_its_write(
    user_id, short_run, mocker
):
    """The older task waits on a follow-up the scheduler is asked about; it
    never answers. The task stays scheduled, unsure, and the newer task still
    asks for the card the turn parked."""
    chat = await new_chat(user_id)
    scheduled = await new_task(
        task_draft(user_id, chat, origin_ref="sched", origin=ExpertTaskOrigin.SCHEDULE),
        S.SCHEDULED,
    )
    assert await expert_tasks.link_task(
        scheduled, user_id, ExpertTaskLinkDraft(kind="followup", ref_id="sched-1")
    )
    newer = await new_task(task_draft(user_id, chat, origin_ref="todo-new"))
    scheduler = MagicMock(get_execution_schedules=AsyncMock(side_effect=_hang))
    mocker.patch.object(facts, "get_scheduler_client", return_value=scheduler)

    card_rows = await card(user_id, chat, 2, "call-2")
    await turn_ends(user_id, chat, 1, [user_row(1, "Check in"), *card_rows])

    old, new = await _reread(scheduled, user_id), await _reread(newer, user_id)
    assert (old.status, old.last_sequence) == (S.SCHEDULED, 3)
    assert (new.status, new.waiting_on) == (S.NEEDS_YOU, "Your OK on 1 action")


async def test_a_task_whose_facts_never_come_costs_the_others_nothing(
    user_id, short_run, mocker
):
    chat = await new_chat(user_id)
    stalled = await new_task(task_draft(user_id, chat, origin_ref="todo-old"))
    newer = await new_task(task_draft(user_id, chat, origin_ref="todo-new"))
    real = keeper.gather_facts

    async def stall_one(read, task, **kwargs):
        if task.id == stalled:
            await _hang()
        return await real(read, task, **kwargs)

    mocker.patch.object(keeper, "gather_facts", side_effect=stall_one)

    card_rows = await card(user_id, chat, 2, "call-2")
    await turn_ends(user_id, chat, 1, [user_row(1, "Check in"), *card_rows])

    assert (await _reread(stalled, user_id)).last_sequence == 0
    new = await _reread(newer, user_id)
    assert (new.status, new.last_sequence) == (S.NEEDS_YOU, 3)
