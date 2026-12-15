"""Levels 2 and 3 never cost level 1's write, against the real Postgres (Jev
and the small model stubbed): not when they are slow, not when their words
break the write, not when one task fails, and a lost write asks no model
again."""

import asyncio
from collections.abc import AsyncIterator, Sequence
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ChatMessage as PrismaChatMessage

from backend.copilot.model import ChatMessage
from backend.copilot.tasks import facts, keeper, level3, levels
from backend.copilot.tasks.chat_rows_fixtures import (
    BASE_TIME,
    TURN_ENDED,
    assistant_row,
    call_row,
    held_result,
    todo_call,
    tool_row,
    user_row,
)
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.copilot.tasks.keeper_fixtures import (
    DONE_CLAIMS,
    choice,
    jev_result,
    words_reply,
)
from backend.copilot.tasks.words import fallback_standing
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, task_draft, task_user
from backend.data.expert_task_models import ExpertTaskChanges, ExpertTaskStep
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")
S = ExpertTaskStatus


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture
def waiting_cards(mocker) -> list[str]:
    """The chat's approval cards still waiting; the keeper reads this list."""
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
def tasks_on(mocker, waiting_cards):
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    experts = MagicMock(get_routine=AsyncMock(return_value=None))
    mocker.patch.object(facts, "experts_db", return_value=experts)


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


def _turn(user_id: str, chat_id: str, **changes: Any) -> TurnEnd:
    base = {
        "user_id": user_id,
        "session_id": chat_id,
        "turn_id": "turn-1",
        "started_at": BASE_TIME,
        "ended_at": TURN_ENDED,
        "outcome": "completed",
    }
    return TurnEnd.model_validate(base | changes)


async def _three_open_tasks(user_id: str) -> tuple[str, list[str]]:
    """Three open tasks in one chat, each with its one step ticked (the
    newest by this turn's to-do list, the others before it); a completed
    turn closes them all."""
    chat_id = await new_chat(user_id)
    ids = []
    for n, title in enumerate(["Plan the trip", "Book dinner", "Email venues"]):
        task = await expert_tasks.create_expert_task(
            task_draft(
                user_id,
                chat_id,
                origin_ref=f"tracked:{n}",
                origin=ExpertTaskOrigin.TRACKED,
                title=title,
                steps=("Start",),
            )
        )
        ticked = [ExpertTaskStep(name="Start", state="done")] if n < 2 else None
        await expert_tasks.update_expert_task(
            task.id,
            user_id,
            expected_version=task.version,
            changes=ExpertTaskChanges(steps=ticked),
            events=[],
        )
        ids.append(task.id)
    await _save(
        chat_id,
        [
            user_row(1, "Keep going"),
            *todo_call(2, "t", ("Start", "completed")),
            assistant_row(4, "Done."),
        ],
    )
    return chat_id, ids


async def _by_id(chat_id: str, user_id: str) -> dict[str, Any]:
    return {t.id: t for t in await expert_tasks.list_chat_tasks(chat_id, user_id)}


async def _hang(*_args, **_kwargs):
    await asyncio.Event().wait()


async def test_a_hanging_small_model_never_costs_level_1_its_writes(
    user_id, small_model, mocker
):
    # Three waits of a second are longer than the run; the levels get only
    # the first 1.1 s of it.
    mocker.patch.object(keeper.config, "task_keeper_timeout_s", 3.0)
    mocker.patch.object(keeper.config, "task_keeper_level1_reserve_s", 1.9)
    mocker.patch.object(levels.config, "task_keeper_llm_timeout_s", 0.01)
    mocker.patch.object(level3.config, "task_keeper_llm_timeout_s", 0.01)
    small_model.side_effect = _hang
    chat_id, ids = await _three_open_tasks(user_id)

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    tasks = await _by_id(chat_id, user_id)
    assert [tasks[i].status for i in ids] == [S.DONE] * 3
    assert [tasks[i].last_sequence for i in ids] == [4] * 3
    assert [tasks[i].standing for i in ids] == [None] * 3
    assert 1 <= small_model.await_count < 3


async def test_words_that_break_the_write_are_dropped_not_level_1(
    user_id, small_model, mocker
):
    broken = level3.Level3Outcome
    mocker.patch.object(
        level3,
        "apply",
        side_effect=lambda task, facts, decision, *_a, **_k: broken(
            decision=decision, title="Trip\x00plan"
        ),
    )
    small_model.return_value = words_reply(title="Trip plan")
    chat_id, ids = await _three_open_tasks(user_id)

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    tasks = await _by_id(chat_id, user_id)
    assert small_model.await_count == 3
    assert [tasks[i].status for i in ids] == [S.DONE] * 3
    assert [tasks[i].title for i in ids] == [
        "Plan the trip",
        "Book dinner",
        "Email venues",
    ]


async def test_one_task_failing_never_skips_the_others(user_id, mocker):
    chat_id, ids = await _three_open_tasks(user_id)
    gather = keeper.gather_facts

    async def flaky(read, task, **kwargs):
        if task.id == ids[0]:
            raise RuntimeError("a bug")
        return await gather(read, task, **kwargs)

    mocker.patch.object(keeper, "gather_facts", side_effect=flaky)

    await keep_tasks_after_turn(_turn(user_id, chat_id, outcome="failed"))

    tasks = await _by_id(chat_id, user_id)
    assert [tasks[i].status for i in ids] == [S.WORKING, S.STUCK, S.STUCK]


def _plan_rows() -> list[ChatMessage]:
    return [
        user_row(0, "Plan it"),
        *todo_call(1, "a", ("Find flights", "in_progress"), ("Book hotel", "pending")),
    ]


async def _bump(chat_id: str, user_id: str, **changes: Any) -> None:
    """Another writer lands on the chat's task, as Home marking it seen."""
    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    await expert_tasks.update_expert_task(
        task.id,
        user_id,
        expected_version=task.version,
        changes=ExpertTaskChanges.model_validate(changes),
        events=[],
    )


@pytest.mark.parametrize(
    "other, kept",
    [
        ({"seen_at": datetime.now(UTC)}, (S.DONE, "Plan it")),
        ({"title": "My own name"}, (S.WORKING, "My own name")),
    ],
)
async def test_a_lost_write_asks_no_model_again(user_id, jev, small_model, other, kept):
    """Jev unsure, the model settles "finished"; another writer lands first.
    The second try keeps that answer when the levels read the same task,
    else writes level 1 alone, and asks neither again."""
    jev.return_value = jev_result({"turn": choice("finished", 0.5)})
    chat_id = await new_chat(user_id)
    await _save(chat_id, _plan_rows())

    async def reply(*_args, **_kwargs):
        if small_model.await_count == 1:
            await _bump(chat_id, user_id, **other)
        return words_reply(finished="yes")

    small_model.side_effect = reply

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    assert (jev.await_count, small_model.await_count) == (1, 1)
    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert (task.status, task.title) == kept
    assert task.last_sequence == 2


async def test_a_tick_landing_first_keeps_the_levels_answer(user_id, jev, small_model):
    """A tick still on its way from the reply (``early.py``) lands while the
    keeper asks the model: it moved only the steps and their standing line,
    to what level 1 merges again from the same list. The second try keeps
    the levels' answer and asks neither model again."""
    jev.return_value = jev_result({"turn": choice("finished", 0.5)})
    chat_id = await new_chat(user_id)
    await expert_tasks.create_expert_task(
        task_draft(user_id, chat_id, steps=("Find flights", "Book hotel"))
    )
    await _save(
        chat_id,
        [
            user_row(0, "Plan it"),
            *todo_call(
                1, "a", ("Find flights", "completed"), ("Book hotel", "in_progress")
            ),
        ],
    )
    ticked = [
        ExpertTaskStep(name="Find flights", state="done"),
        ExpertTaskStep(name="Book hotel", state="doing"),
    ]

    async def reply(*_args, **_kwargs):
        if small_model.await_count == 1:
            await _bump(chat_id, user_id, steps=ticked, standing="Book hotel")
        return words_reply(finished="yes")

    small_model.side_effect = reply

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    assert (jev.await_count, small_model.await_count) == (1, 1)
    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert (task.status, task.steps, task.last_sequence) == (S.DONE, ticked, 2)


async def test_a_new_open_task_has_the_plain_standing_line_after_its_first_turn(
    user_id, small_model
):
    small_model.return_value = words_reply(title="Trip plan")
    chat_id = await new_chat(user_id)
    await _save(chat_id, _plan_rows())

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert task.status == S.WORKING
    assert task.standing == fallback_standing(task.steps, task.status, None)
    assert task.standing == "Find flights"


@pytest.mark.parametrize("claim", DONE_CLAIMS)
async def test_an_open_task_s_record_never_carries_the_model_s_words_on_it(
    user_id, small_model, claim
):
    # The chat's title named its first task, so no title is asked either
    # (a task still on its plain title is named once: keeper_titles_db_test).
    chat_id = await new_chat(user_id, title="Plan it")
    await _save(chat_id, [*_plan_rows(), assistant_row(3, claim)])
    small_model.return_value = words_reply(title=claim, standing=claim, result=claim)
    await keep_tasks_after_turn(_turn(user_id, chat_id))
    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert (task.title, task.standing) == ("Plan it", "Find flights")
    moved = todo_call(
        4, "b", ("Find flights", "completed"), ("Book hotel", "in_progress")
    )

    await _save(chat_id, [*moved, assistant_row(6, claim)])
    await keep_tasks_after_turn(_turn(user_id, chat_id, turn_id="turn-2"))

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    events = await expert_tasks.list_task_events(task.id, user_id)
    assert (task.title, task.standing) == ("Plan it", "Book hotel")
    assert task.standing == fallback_standing(task.steps, task.status, None)
    assert claim not in str([task.model_dump(), [e.data for e in events]])
    small_model.assert_not_called()


async def test_an_answered_approval_takes_the_waiting_line_off_the_card(
    user_id, small_model, waiting_cards
):
    chat_id = await new_chat(user_id)
    await _save(
        chat_id,
        [
            user_row(0, "Email the venues"),
            *todo_call(1, "t", ("Draft", "completed"), ("Send", "in_progress")),
            call_row(3, "send-1", "send_email", {}),
            tool_row(
                4,
                "send-1",
                {
                    "type": "approval_required",
                    "tool_name": "send_email",
                    "review_id": "review-1",
                },
            ),
        ],
    )
    waiting_cards.append("review-1")
    small_model.return_value = words_reply(title="Venue emails")
    await keep_tasks_after_turn(_turn(user_id, chat_id))
    waiting_cards.clear()
    small_model.side_effect = TimeoutError()

    await _save(
        chat_id,
        [
            held_result(
                5, review_id="review-1", tool_call_id="send-1", outcome="approved"
            ),
            *todo_call(
                6,
                "t2",
                ("Draft", "completed"),
                ("Send", "completed"),
                ("Log", "in_progress"),
            ),
        ],
    )
    await keep_tasks_after_turn(_turn(user_id, chat_id, turn_id="turn-2"))

    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    assert (task.status, task.waiting_on, task.standing) == (S.WORKING, None, "Log")
