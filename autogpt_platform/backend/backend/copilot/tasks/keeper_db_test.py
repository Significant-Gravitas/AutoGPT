"""The task keeper after a turn, against the real Postgres (levels 2 and 3
off: those seams change nothing yet)."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime, timedelta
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
    at,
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
# A turn end after every row the tests save.
LATER = datetime(2027, 1, 1, tzinfo=UTC)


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
    """The user's routine ids that are switched on: none unless a test says."""
    enabled: set[str] = set()
    experts = MagicMock()
    experts.list_routines = AsyncMock(
        side_effect=lambda *_: [MagicMock(id=rid, enabled=True) for rid in enabled]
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
            "ended_at": LATER,
            "outcome": "completed",
        }
        | changes
    )


def _ended(sequence: int) -> datetime:
    """Just after the row at *sequence* was saved."""
    return at(sequence) + timedelta(milliseconds=500)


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


async def test_each_run_reads_only_up_to_its_own_turns_end(user_id):
    """The next turn saves its rows before this turn's run gets to them (a
    held call's wake, a quick follow-up): this run must not take them as its
    own, so the newer turn's outcome stands whichever run lands first."""
    chat_id = await new_chat(user_id)
    await _save(
        chat_id,
        [
            user_row(0, "Plan it"),
            *todo_call(1, "a", ("One", "in_progress"), ("Two", "pending")),
        ],
    )
    await keep_tasks_after_turn(_turn(user_id, chat_id, ended_at=_ended(2)))
    await _save(
        chat_id,
        [
            user_row(3, "Go on"),
            assistant_row(4, "Trying."),
            user_row(5, "Try again"),
            *todo_call(6, "b", ("One", "completed"), ("Two", "in_progress")),
            assistant_row(8, "On the second one now."),
        ],
    )

    await keep_tasks_after_turn(
        _turn(user_id, chat_id, turn_id="t2", outcome="failed", ended_at=_ended(4))
    )
    stuck = await _task(chat_id, user_id)
    await keep_tasks_after_turn(
        _turn(user_id, chat_id, turn_id="t3", ended_at=_ended(8))
    )

    assert (stuck.status, stuck.last_sequence) == (S.STUCK, 4)
    task = await _task(chat_id, user_id)
    assert (task.status, task.last_sequence) == (S.WORKING, 8)
    assert [(s.name, s.state) for s in task.steps] == [
        ("One", "done"),
        ("Two", "doing"),
    ]


async def test_a_chat_with_no_task_reads_only_back_to_the_turns_start(user_id, mocker):
    """Most chats have no task: a run reads a short tail and pages back only
    while the rows are still this turn's, never the chat's whole end."""
    chat_id = await new_chat(user_id)
    await _save(
        chat_id,
        [
            *[assistant_row(n, f"Old {n}") for n in range(60)],
            user_row(60, "Plan the offsite"),
            *todo_call(61, "a", ("Book a room", "in_progress")),
            *[assistant_row(n, f"Working {n}") for n in range(63, 110)],
        ],
    )
    reads = mocker.spy(keeper.chat_db(), "get_chat_messages_paginated")

    await keep_tasks_after_turn(_turn(user_id, chat_id, started_at=at(60)))

    task = await _task(chat_id, user_id)
    assert (task.title, task.start_sequence) == ("Book a room", 60)
    assert task.last_sequence == 109
    limits = [call.kwargs["limit"] for call in reads.call_args_list]
    assert limits and max(limits) <= keeper._TAIL_ROWS
    assert sum(limits) < 110


async def test_a_later_to_do_list_renames_the_open_tasks_steps(user_id):
    chat_id = await new_chat(user_id)
    await _save(
        chat_id,
        [
            user_row(0, "Plan it"),
            *todo_call(1, "a", ("A", "in_progress"), ("B", "pending")),
        ],
    )
    await keep_tasks_after_turn(_turn(user_id, chat_id))
    await _save(
        chat_id,
        [
            user_row(3, "Drop B, do C instead"),
            *todo_call(4, "b", ("A", "completed"), ("C", "pending")),
        ],
    )

    await keep_tasks_after_turn(_turn(user_id, chat_id, turn_id="turn-2"))

    task = await _task(chat_id, user_id)
    assert [(s.name, s.state) for s in task.steps] == [("A", "done"), ("C", "todo")]
    events = await expert_tasks.list_task_events(task.id, user_id)
    [changed] = [e for e in events if e.kind == "step_changed"]
    assert changed.data == {"done": 1, "total": 2}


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
