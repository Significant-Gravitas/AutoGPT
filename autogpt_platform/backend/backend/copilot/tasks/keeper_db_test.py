"""The task keeper after a turn, against the real Postgres (levels 2 and 3
off: those seams change nothing yet)."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ChatMessage as PrismaChatMessage
from prisma.models import ChatSession as PrismaChatSession

from backend.copilot.model import ChatMessage
from backend.copilot.tasks import facts, keeper
from backend.copilot.tasks.chat_rows_fixtures import (
    BASE_TIME,
    assistant_row,
    call_row,
    held_result,
    todo_call,
    tool_row,
    user_row,
)
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.copilot.tasks.keeper_fixtures import levels_run
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, task_user
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")
S = ExpertTaskStatus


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
        side_effect=lambda *_: [MagicMock(node_exec_id=card) for card in cards]
    )
    mocker.patch.object(keeper, "review_db", return_value=reviews)
    return cards


@pytest.fixture(autouse=True)
def routines_on(mocker):
    """Routine ids that are switched on: none unless a test says."""
    enabled: set[str] = set()
    experts = MagicMock()
    experts.get_routine = AsyncMock(
        side_effect=lambda rid: MagicMock(enabled=rid in enabled)
    )
    mocker.patch.object(facts, "experts_db", return_value=experts)
    return enabled


async def _save(session_id: str, rows: Sequence[ChatMessage]) -> None:
    for row in rows:
        await PrismaChatMessage.prisma().create(
            data={
                "id": f"{session_id}:{row.id}",
                "sessionId": session_id,
                "role": row.role,
                "content": row.content,
                "toolCallId": row.tool_call_id,
                "sequence": row.sequence or 0,
                "createdAt": row.created_at or BASE_TIME,
                **({"toolCalls": SafeJson(row.tool_calls)} if row.tool_calls else {}),
                **({"metadata": SafeJson(row.metadata)} if row.metadata else {}),
            }
        )


def _turn(user_id: str, chat_id: str, **changes) -> TurnEnd:
    return TurnEnd.model_validate(
        {
            "user_id": user_id,
            "session_id": chat_id,
            "turn_id": "turn-1",
            "started_at": BASE_TIME,
            "outcome": "completed",
        }
        | changes
    )


async def _task(chat_id: str, user_id: str):
    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    return task


async def test_a_task_moves_through_its_states_turn_by_turn(
    user_id, waiting_cards, routines_on
):
    chat_id = await new_chat(user_id)
    await _save(
        chat_id,
        [
            user_row(0, "Email the three venues"),
            *todo_call(1, "todo-1", ("Draft", "in_progress"), ("Send", "pending")),
            assistant_row(3, "Drafting now."),
        ],
    )
    await keep_tasks_after_turn(_turn(user_id, chat_id))
    task = await _task(chat_id, user_id)
    assert (task.status, task.origin, task.title) == (
        S.WORKING,
        ExpertTaskOrigin.TODO_LIST,
        "Draft",
    )

    await _save(
        chat_id,
        [
            call_row(4, "send-1", "send_email", {}),
            tool_row(
                5,
                "send-1",
                {
                    "type": "approval_required",
                    "tool_name": "send_email",
                    "reason": "asks first",
                    "review_id": "review-1",
                },
            ),
        ],
    )
    waiting_cards.append("review-1")
    await keep_tasks_after_turn(_turn(user_id, chat_id, turn_id="turn-2"))
    task = await _task(chat_id, user_id)
    assert (task.status, task.waiting_on) == (S.NEEDS_YOU, "Your OK on 1 action")

    waiting_cards.clear()
    await _save(
        chat_id,
        [
            held_result(
                6,
                review_id="review-1",
                tool_call_id="send-1",
                outcome="approved",
                succeeded=False,
            )
        ],
    )
    await keep_tasks_after_turn(_turn(user_id, chat_id, turn_id="turn-3"))
    task = await _task(chat_id, user_id)
    assert (task.status, task.waiting_on) == (S.STUCK, None)
    assert task.result is not None and task.result.failed == 1
    assert [s.state for s in task.steps] == ["failed", "todo"]
    [link] = await expert_tasks.list_task_links(task.id, user_id)
    assert link.state == "failed"

    routines_on.add("routine-1")
    await _save(
        chat_id,
        [
            user_row(7, "Just do it every Monday instead"),
            call_row(8, "routine-1-call", "schedule_routine", {}),
            tool_row(
                9,
                "routine-1-call",
                {"type": "routine", "routine": {"id": "routine-1", "enabled": True}},
            ),
        ],
    )
    await keep_tasks_after_turn(_turn(user_id, chat_id, turn_id="turn-4"))
    task = await _task(chat_id, user_id)
    assert task.status == S.SCHEDULED

    await PrismaChatSession.prisma().update(
        where={"id": chat_id}, data={"archivedAt": datetime.now(UTC)}
    )
    await keep_tasks_after_turn(_turn(user_id, chat_id, turn_id="turn-5"))
    task = await _task(chat_id, user_id)
    assert task.status == S.CANCELLED and task.finished_at is not None
    events = await expert_tasks.list_task_events(task.id, user_id)
    kinds = [e.kind for e in events]
    assert kinds[0] == "created"
    assert {"needs_you", "answered", "stuck", "cancelled"} <= set(kinds)
    assert {e.level for e in events if e.kind == "keeper_decision"} == {1}


async def test_every_step_done_finishes_the_task(user_id):
    chat_id = await new_chat(user_id)
    await _save(
        chat_id,
        [
            user_row(0, "Plan it"),
            *todo_call(1, "a", ("One", "in_progress"), ("Two", "pending")),
            *todo_call(3, "b", ("One", "completed"), ("Two", "completed")),
            assistant_row(5, "Done."),
        ],
    )

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    task = await _task(chat_id, user_id)
    assert (task.status, task.last_sequence) == (S.DONE, 5)
    assert task.finished_at is not None


async def test_running_twice_for_one_turn_gives_the_same_record(user_id):
    chat_id = await new_chat(user_id)
    await _save(
        chat_id,
        [
            user_row(0, "Plan it"),
            *todo_call(1, "a", ("One", "completed"), ("Two", "in_progress")),
            held_result(3, review_id="r", tool_call_id="c", outcome="approved"),
        ],
    )

    await keep_tasks_after_turn(_turn(user_id, chat_id))
    first = await _task(chat_id, user_id)
    first_events = await expert_tasks.list_task_events(first.id, user_id)
    await keep_tasks_after_turn(_turn(user_id, chat_id))
    second = await _task(chat_id, user_id)

    assert second == first
    assert second.result is not None and second.result.sent == 1
    assert await expert_tasks.list_task_events(second.id, user_id) == first_events


async def test_a_late_run_never_overwrites_a_newer_state(user_id, waiting_cards):
    """Two turns' runs land out of order: the older run's write loses the
    version check, sees the newer reading point and gives up."""
    chat_id = await new_chat(user_id)
    await _save(
        chat_id,
        [user_row(0, "Plan it"), *todo_call(1, "a", ("One", "in_progress"))],
    )
    await keep_tasks_after_turn(_turn(user_id, chat_id))
    stale = await _task(chat_id, user_id)
    await _save(chat_id, [assistant_row(3, "Sending now.")])
    older_read = await keeper.read_chat(
        _turn(user_id, chat_id, turn_id="turn-2"),
        watermark=stale.last_sequence,
        has_task=True,
    )
    assert older_read is not None and older_read.last_sequence == 3
    await _save(
        chat_id,
        [
            call_row(4, "send-1", "send_email", {}),
            tool_row(
                5,
                "send-1",
                {
                    "type": "approval_required",
                    "tool_name": "send_email",
                    "reason": "asks first",
                    "review_id": "review-9",
                },
            ),
        ],
    )
    waiting_cards.append("review-9")
    await keep_tasks_after_turn(_turn(user_id, chat_id, turn_id="turn-3"))
    newer = await _task(chat_id, user_id)
    assert newer.status == S.NEEDS_YOU

    await keeper.keep_task(
        _turn(user_id, chat_id, turn_id="turn-2", outcome="failed"),
        stale,
        waiting_review_ids=set(),
        run=levels_run(turn_id="turn-2", read=older_read),
    )

    assert await _task(chat_id, user_id) == newer


async def test_a_plain_chat_gets_no_task(user_id):
    chat_id = await new_chat(user_id)
    await _save(chat_id, [user_row(0, "Hi"), assistant_row(1, "Hello!")])

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    assert await expert_tasks.list_chat_tasks(chat_id, user_id) == []


async def test_work_before_tasks_were_on_starts_nothing(user_id):
    """A chat with no task only reads rows written since the turn started."""
    chat_id = await new_chat(user_id)
    await _save(
        chat_id,
        [user_row(0, "Plan it"), *todo_call(1, "a", ("Old", "pending"))],
    )

    await keep_tasks_after_turn(
        _turn(user_id, chat_id, started_at=datetime(2026, 12, 5, tzinfo=UTC))
    )

    assert await expert_tasks.list_chat_tasks(chat_id, user_id) == []


async def test_with_tasks_off_the_keeper_reads_and_writes_nothing(
    user_id, tasks_on, mocker
):
    tasks_on.return_value = False
    store = mocker.patch.object(keeper, "expert_tasks_db")
    chats = mocker.patch.object(keeper, "chat_db")

    await keep_tasks_after_turn(_turn(user_id, "any-chat"))

    store.assert_not_called()
    chats.assert_not_called()


async def test_a_keeper_that_fails_inside_never_raises(user_id, mocker, caplog):
    broken = MagicMock()
    broken.list_chat_tasks = AsyncMock(side_effect=RuntimeError("db down"))
    mocker.patch.object(keeper, "expert_tasks_db", return_value=broken)

    await keep_tasks_after_turn(_turn(user_id, "any-chat"))

    broken.list_chat_tasks.assert_awaited_once()
    assert "Task keeper failed" in caplog.text


async def test_a_keeper_that_hangs_gives_up_at_its_time_limit(user_id, mocker, caplog):
    hung = asyncio.Event()

    async def hang(*_args, **_kwargs):
        await hung.wait()

    stuck = MagicMock()
    stuck.list_chat_tasks = AsyncMock(side_effect=hang)
    mocker.patch.object(keeper, "expert_tasks_db", return_value=stuck)
    mocker.patch.object(keeper.config, "task_keeper_timeout_s", 0.05)

    async with asyncio.timeout(10):
        await keep_tasks_after_turn(_turn(user_id, "any-chat"))

    stuck.list_chat_tasks.assert_awaited_once()
    assert "Task keeper gave up" in caplog.text
