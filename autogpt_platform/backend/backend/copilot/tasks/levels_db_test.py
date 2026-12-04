"""The keeper with its optional levels, against the real Postgres (Jev and
the small model stubbed)."""

from collections.abc import AsyncIterator, Sequence
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ChatMessage as PrismaChatMessage

from backend.copilot import usage_activation_fixtures
from backend.copilot.inference.complete import StructuredCompletion
from backend.copilot.inference.context import InferenceUsage, RouteDecision
from backend.copilot.model import ChatMessage
from backend.copilot.tasks import facts, keeper, level2, level3
from backend.copilot.tasks.chat_rows_fixtures import (
    BASE_TIME,
    assistant_row,
    call_row,
    todo_call,
    tool_row,
    user_row,
)
from backend.copilot.tasks.keeper import TurnEnd, keep_tasks_after_turn
from backend.copilot.tasks.level2_test import choice, jev_result
from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, task_draft, task_user
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")
S = ExpertTaskStatus
usage_snapshot = usage_activation_fixtures.usage_snapshot
ROUTE = RouteDecision(
    engine="provider_sync",
    auth_provider="platform",
    provider="open_router",
    model="aux-model",
    payer="platform_allowance",
    execution_path="sync_baseline",
    cost_log_provider="open_router",
    reason="test",
)


def _words(**words: str) -> StructuredCompletion[level3.KeeperWords]:
    usage = InferenceUsage(
        model="aux-model", input_tokens=9, payer="platform_allowance"
    )
    return StructuredCompletion[level3.KeeperWords](
        value=level3.KeeperWords(**words), usage=usage
    )


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    async with task_user() as created:
        yield created


@pytest.fixture(autouse=True)
def tasks_on(mocker):
    mocker.patch.object(keeper, "tasks_enabled", return_value=True)
    reviews = MagicMock(get_pending_reviews_for_chat_session=AsyncMock(return_value=[]))
    mocker.patch.object(keeper, "review_db", return_value=reviews)
    experts = MagicMock(get_routine=AsyncMock(return_value=None))
    mocker.patch.object(facts, "experts_db", return_value=experts)


@pytest.fixture
def jev(mocker):
    """Jev with a key: answers ``jev.picks`` to the which-task question and
    ``jev.checks`` to the task's own questions."""
    mocker.patch.object(level2, "_api_key", "test-key")
    mocker.patch.object(level2.config, "task_keeper_jev_enabled", True)
    answers: dict[str, dict[str, Any]] = {"pick": {}, "check": {}}

    async def answer(_key, _state, questions, **_):
        return jev_result(answers["pick" if "task" in questions else "check"])

    call = mocker.patch.object(level2, "call_jev", side_effect=answer)
    call.answers = answers
    return call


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


def _turn(user_id: str, chat_id: str) -> TurnEnd:
    return TurnEnd(
        user_id=user_id,
        session_id=chat_id,
        turn_id="turn-1",
        started_at=BASE_TIME,
        outcome="completed",
    )


def _emails_sent() -> list[ChatMessage]:
    return [
        user_row(0, "Email the three venues"),
        *todo_call(1, "todo-1", ("Draft", "completed"), ("Send", "in_progress")),
        call_row(3, "send-1", "send_email", {"to": "venues"}),
        tool_row(4, "send-1", {"type": "email_sent", "message": "Sent 3 emails"}),
        assistant_row(5, "All three are sent."),
    ]


async def _only_task(chat_id: str, user_id: str):
    [task] = await expert_tasks.list_chat_tasks(chat_id, user_id)
    return task, await expert_tasks.list_task_events(task.id, user_id)


async def test_jev_sure_the_turn_finished_closes_the_task(user_id, jev):
    jev.answers["check"] = {
        "turn": choice("finished", 0.92),
        "step_2": choice("done", 0.9),
    }
    chat_id = await new_chat(user_id)
    await _save(chat_id, _emails_sent())

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    task, events = await _only_task(chat_id, user_id)
    assert task.status == S.DONE and task.finished_at is not None
    assert [s.state for s in task.steps] == ["done", "done"]
    [state] = [e.args[1] for e in jev.await_args_list]
    assert "called send_email -> ok: Sent 3 emails" in state["task"]
    decisions = [e for e in events if e.kind == "keeper_decision"]
    assert {e.level for e in decisions} == {2}
    turn = next(e for e in decisions if e.data.get("question") == "turn")
    assert (turn.data["answer"], turn.data["probability"]) == ("finished", 0.92)
    changed = next(e for e in events if e.kind == "status_changed")
    assert changed.data["reason"] == "jev_finished"


async def _kept(user_id: str, rows: Sequence[ChatMessage]) -> tuple[Any, ...]:
    """What the keeper writes for a chat of *rows*: the record's fields
    and its events, without ids or times."""
    chat_id = await new_chat(user_id)
    await _save(chat_id, rows)
    await keep_tasks_after_turn(_turn(user_id, chat_id))
    task, events = await _only_task(chat_id, user_id)
    record = (task.title, task.status, task.steps, task.standing, task.result)
    return record, [(e.kind, e.level, e.data) for e in events]


async def test_with_jev_failing_the_keeper_is_level_1_alone(user_id, jev, mocker):
    mocker.patch.object(level2.config, "task_keeper_jev_enabled", False)
    alone = await _kept(user_id, _emails_sent())
    mocker.patch.object(level2.config, "task_keeper_jev_enabled", True)
    jev.side_effect = RuntimeError("Jev is down")

    failing = await _kept(user_id, _emails_sent())

    assert jev.await_count == 1
    assert failing == alone
    (_, status, steps, standing, _), _ = alone
    assert (status, [s.state for s in steps], standing) == (
        S.WORKING,
        ["done", "doing"],
        None,
    )


async def test_with_both_levels_switched_off_neither_runs(user_id, jev, mocker):
    mocker.patch.object(level2.config, "task_keeper_jev_enabled", False)
    mocker.patch.object(level3.config, "task_keeper_llm_enabled", False)
    model = mocker.patch.object(level3, "structured_complete")
    refusal = mocker.patch.object(level3, "platform_spend_refusal")

    (_, _, _, standing, _), events = await _kept(user_id, _emails_sent())

    jev.assert_not_called()
    model.assert_not_called()
    refusal.assert_not_called()
    assert standing is None
    assert {level for _, level, _ in events} <= {None, 1}


async def test_with_both_levels_on_a_task_is_named_kept_and_finished(
    user_id, jev, mocker
):
    mocker.patch.object(level3.config, "task_keeper_llm_enabled", True)
    mocker.patch.object(level3, "resolve_route", return_value=ROUTE)
    mocker.patch.object(level3, "platform_spend_refusal", AsyncMock(return_value=None))
    mocker.patch(
        "backend.copilot.inference.record.persist_and_record_usage", AsyncMock()
    )
    model = mocker.patch.object(level3, "structured_complete")
    model.return_value = _words(title="Venue emails", standing="Drafts ready")
    chat_id = await new_chat(user_id)
    await _save(chat_id, _emails_sent()[:3])
    await keep_tasks_after_turn(_turn(user_id, chat_id))
    task, _ = await _only_task(chat_id, user_id)
    assert (task.title, task.standing) == ("Venue emails", "Drafts ready")

    jev.answers["check"] = {
        "turn": choice("finished", 0.9),
        "step_2": choice("done", 0.9),
    }
    model.return_value = _words(standing="x", result="Emailed all three venues")
    await _save(chat_id, _emails_sent()[3:])
    await keep_tasks_after_turn(_turn(user_id, chat_id))

    task, events = await _only_task(chat_id, user_id)
    assert task.status == S.DONE
    assert task.result is not None
    assert task.result.summary == "Emailed all three venues"
    assert task.title == "Venue emails"
    assert {e.level for e in events if e.kind == "keeper_decision"} == {2}


async def test_jev_judges_only_the_task_the_turn_was_about(user_id, jev):
    chat_id = await new_chat(user_id)
    trip = await expert_tasks.create_expert_task(
        task_draft(user_id, chat_id, origin_ref="call-1", title="Plan the trip")
    )
    dinner = await expert_tasks.create_expert_task(
        task_draft(
            user_id,
            chat_id,
            origin_ref="tracked:0",
            origin=ExpertTaskOrigin.TRACKED,
            title="Book dinner",
            steps=(),
        )
    )
    await _save(
        chat_id,
        [
            user_row(1, "Book dinner for Friday"),
            call_row(2, "book-1", "book_table", {}),
            tool_row(3, "book-1", {"type": "booked", "message": "Table for 2"}),
            assistant_row(4, "Booked for Friday at 7."),
        ],
    )
    jev.answers["pick"] = {"task": choice("task_2", 0.9)}
    jev.answers["check"] = {"turn": choice("finished", 0.9)}

    await keep_tasks_after_turn(_turn(user_id, chat_id))

    asked = [set(call.args[2]) for call in jev.await_args_list]
    assert asked == [{"task"}, {"turn"}]
    by_id = {t.id: t for t in await expert_tasks.list_chat_tasks(chat_id, user_id)}
    assert (by_id[trip.id].status, by_id[dinner.id].status) == (S.WORKING, S.DONE)
