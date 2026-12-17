"""A scheduled run that delivers logs one ``delivered`` event on the task it
ran for, the task tied to its routine or follow-up, wherever the run lands:
in its own thread (a routine's default), in the task's own chat, or in a
fresh chat. Against the real Postgres, levels 2 and 3 off."""

from collections.abc import AsyncIterator
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks import facts, keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    BASE_TIME,
    assistant_row,
    call_row,
    save_rows,
    tool_row,
    user_row,
)
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, new_task, task_draft, task_user
from backend.data.expert_task_models import ExpertTask, ExpertTaskLinkDraft

pytestmark = pytest.mark.asyncio(loop_scope="session")
S = ExpertTaskStatus
LATER = datetime(2027, 1, 1, tzinfo=UTC)
ROUTINE = "routine-1"


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    return mocker.patch.object(keeper, "tasks_enabled", return_value=True)


@pytest.fixture(autouse=True)
def waiting_cards(mocker):
    """The chat's approval cards still waiting: none unless a test says."""
    cards: list[str] = []
    reviews = MagicMock()
    reviews.get_pending_reviews_for_chat_session = AsyncMock(
        side_effect=lambda *_: [
            MagicMock(node_exec_id=card, payload={}, created_at=None) for card in cards
        ]
    )
    mocker.patch.object(keeper, "review_db", return_value=reviews)
    return cards


@pytest.fixture(autouse=True)
def routine_on(mocker):
    """The routine is switched on, so its task stays scheduled."""
    experts = MagicMock()
    experts.list_routines = AsyncMock(
        return_value=[MagicMock(id=ROUTINE, enabled=True)]
    )
    mocker.patch.object(facts, "experts_db", return_value=experts)


def _turn(user_id: str, chat_id: str, **changes) -> TurnEnd:
    return TurnEnd.model_validate(
        {
            "user_id": user_id,
            "session_id": chat_id,
            "turn_id": "run-1",
            "started_at": BASE_TIME,
            "ended_at": LATER,
            "outcome": "completed",
            "scheduled": True,
            "routine_id": ROUTINE,
        }
        | changes
    )


async def _weekly_task(user_id: str) -> ExpertTask:
    """A chat where the Expert set up a weekly routine: its task repeats."""
    chat_id = await new_chat(user_id)
    await save_rows(
        chat_id,
        [
            user_row(0, "Send me the sales digest every Monday"),
            call_row(1, "routine-call", "schedule_routine", {}),
            tool_row(
                2,
                "routine-call",
                {"type": "routine", "routine": {"id": ROUTINE, "enabled": True}},
            ),
        ],
    )
    await keep_tasks_after_turn(
        _turn(user_id, chat_id, turn_id="setup", scheduled=False)
    )
    task = await expert_tasks.find_task_by_link(user_id, "routine", ROUTINE)
    assert task is not None and task.status == S.SCHEDULED
    return task


async def _delivered(user_id: str, task_id: str) -> list[str | None]:
    events = await expert_tasks.list_task_events(task_id, user_id)
    return [event.turn_id for event in events if event.kind == "delivered"]


async def _run_in_its_thread(user_id: str, **turn) -> None:
    """The routine fires into its own thread, as a routine does by default."""
    thread = await new_chat(user_id)
    await save_rows(
        thread,
        [user_row(0, "Send the sales digest"), assistant_row(1, "Here it is.")],
    )
    await keep_tasks_after_turn(_turn(user_id, thread, **turn))


async def test_a_run_in_the_routine_s_own_thread_logs_one_delivery(user_id):
    task = await _weekly_task(user_id)

    await _run_in_its_thread(user_id)

    assert await _delivered(user_id, task.id) == ["run-1"]
    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.status == S.SCHEDULED


async def test_a_run_kept_twice_logs_one_delivery(user_id):
    task = await _weekly_task(user_id)
    thread = await new_chat(user_id)
    await save_rows(thread, [user_row(0, "Send the sales digest")])

    await keep_tasks_after_turn(_turn(user_id, thread))
    await keep_tasks_after_turn(_turn(user_id, thread))

    assert await _delivered(user_id, task.id) == ["run-1"]


async def test_a_run_in_the_task_s_own_chat_logs_its_delivery(user_id):
    """A routine pinned to the chat, as a next step's repeat is."""
    task = await _weekly_task(user_id)
    await save_rows(task.session_id, [assistant_row(3, "This week's digest.")])

    await keep_tasks_after_turn(_turn(user_id, task.session_id))

    assert await _delivered(user_id, task.id) == ["run-1"]


async def test_a_follow_up_run_logs_its_delivery_on_its_task(user_id, mocker):
    chat_id = await new_chat(user_id)
    task_id = await new_task(task_draft(user_id, chat_id), S.SCHEDULED)
    await expert_tasks.link_task(
        task_id, user_id, ExpertTaskLinkDraft(kind="followup", ref_id="cop-1")
    )

    await _run_in_its_thread(user_id, routine_id=None, schedule_id="cop-1")

    assert await _delivered(user_id, task_id) == ["run-1"]


@pytest.mark.parametrize(
    "turn",
    [
        pytest.param({"outcome": "failed"}, id="a failed run"),
        pytest.param({"outcome": "cancelled"}, id="a stopped run"),
        pytest.param(
            {"scheduled": False, "routine_id": None}, id="a turn no schedule fired"
        ),
        pytest.param(
            {"routine_id": None, "schedule_id": None},
            id="a turn put off to a budget reset",
        ),
        pytest.param({"routine_id": "another-routine"}, id="another routine's run"),
    ],
)
async def test_no_delivery_for_a_run_that_did_not_deliver_this_task(user_id, turn):
    task = await _weekly_task(user_id)

    await _run_in_its_thread(user_id, **turn)

    assert await _delivered(user_id, task.id) == []


async def test_a_run_that_now_waits_on_the_person_has_not_delivered(
    user_id, waiting_cards
):
    """The run parked an approval in the task's own chat: the task waits on
    the person, and nothing was delivered yet."""
    task = await _weekly_task(user_id)
    await save_rows(
        task.session_id,
        [
            call_row(3, "post-1", "post_to_slack", {}),
            tool_row(
                4,
                "post-1",
                {
                    "type": "approval_required",
                    "tool_name": "post_to_slack",
                    "reason": "asks first",
                    "review_id": "review-1",
                },
            ),
        ],
    )
    waiting_cards.append("review-1")

    await keep_tasks_after_turn(_turn(user_id, task.session_id))

    stored = await expert_tasks.get_expert_task(task.id, user_id)
    assert stored is not None and stored.status == S.NEEDS_YOU
    assert await _delivered(user_id, task.id) == []


async def test_with_tasks_off_no_delivery_is_logged(user_id, tasks_on):
    task = await _weekly_task(user_id)
    tasks_on.return_value = False

    await _run_in_its_thread(user_id)

    assert await _delivered(user_id, task.id) == []
