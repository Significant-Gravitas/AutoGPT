"""The processor hands every finished turn to the task keeper, after the turn
is marked done, deferred until the turn has left the executor, and a keeper
that fails never fails the turn."""

import asyncio
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot import after_turn
from backend.copilot.executor.processor import CoPilotProcessor
from backend.copilot.executor.utils import (
    CoPilotExecutionEntry,
    CoPilotLogMetadata,
    ScheduledTurnOrigin,
)
from backend.copilot.model import ChatSession
from backend.copilot.response_model import StreamError, StreamTurnPaused
from backend.copilot.tasks.keeper import TurnEnd
from backend.copilot.turn_pause import TurnPause

_PROC = "backend.copilot.executor.processor"


@pytest.fixture(autouse=True)
def turn_admitted(mocker):
    """Admission and trial reads have their own tests (processor_test)."""
    store = MagicMock()
    store.get_usage_activation_state = AsyncMock(
        side_effect=lambda user_id: SimpleNamespace(
            user_id=user_id, generation=None, trial_id=None, ready=True
        )
    )
    mocker.patch(
        "backend.copilot.usage_activation.pro_activation_db", return_value=store
    )
    mocker.patch(f"{_PROC}.refusal_for", AsyncMock(return_value=None))
    mocker.patch(
        "backend.copilot.background_execution.background_task_db",
        return_value=MagicMock(cancel_background_tasks=AsyncMock(return_value=[])),
    )


class _Stream:
    def __init__(self, events: list) -> None:
        self._events = list(events)

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._events:
            raise StopAsyncIteration
        return self._events.pop(0)

    async def aclose(self) -> None:
        return None


def _entry(**changes) -> CoPilotExecutionEntry:
    return CoPilotExecutionEntry.model_validate(
        {
            "session_id": "sess-1",
            "turn_id": "turn-1",
            "user_id": "user-1",
            "message": "hi",
            "request_arrival_at": 0.0,
        }
        | changes
    )


@contextmanager
def _turn_runs(events: list, keeper: AsyncMock, order: list[str]) -> Iterator[None]:
    async def mark(*_args, **_kwargs):
        order.append("marked")
        return True

    async def keep(turn_end: TurnEnd):
        order.append("kept")
        return await keeper(turn_end)

    with (
        patch(f"{_PROC}.ChatConfig", return_value=MagicMock(test_mode=True)),
        patch(f"{_PROC}.stream_chat_completion_dummy", return_value=MagicMock()),
        patch(
            f"{_PROC}.stream_registry.stream_and_publish",
            return_value=_Stream(events),
        ),
        patch(f"{_PROC}.stream_registry.mark_session_completed", new=mark),
        patch(f"{_PROC}.keep_tasks_after_turn", new=keep),
        patch(
            "backend.copilot.model.get_chat_session",
            new=AsyncMock(return_value=ChatSession.new("user-1", dry_run=False)),
        ),
    ):
        yield


async def _run(entry: CoPilotExecutionEntry) -> None:
    await asyncio.create_task(
        CoPilotProcessor()._execute_async(
            entry,
            threading.Event(),
            MagicMock(),
            CoPilotLogMetadata(logger=logging.getLogger("test-keeper")),
        )
    )


@pytest.mark.asyncio
async def test_the_keeper_gets_the_turns_end_after_it_is_marked_done():
    keeper = AsyncMock()
    order: list[str] = []

    with _turn_runs([], keeper, order):
        await _run(_entry())

    assert order == ["marked", "kept"]
    [turn_end] = keeper.await_args.args
    assert (
        turn_end.user_id,
        turn_end.session_id,
        turn_end.turn_id,
        turn_end.outcome,
        turn_end.paused,
        turn_end.scheduled,
    ) == ("user-1", "sess-1", "turn-1", "completed", False, False)
    # Marked done first, so every row of the turn is saved by its end.
    assert turn_end.started_at <= turn_end.ended_at


@pytest.mark.asyncio
async def test_a_failed_paused_or_scheduled_turn_says_so():
    keeper = AsyncMock()
    pause = TurnPause(reason="daily").as_part()
    events = [
        StreamTurnPaused(pause=pause),
        StreamError(errorText="provider down", code="provider_unavailable"),
    ]
    entry = _entry(scheduled=ScheduledTurnOrigin(schedule_id="job-1"))

    with _turn_runs(events, keeper, []):
        await _run(entry)

    [turn_end] = keeper.await_args.args
    assert (
        turn_end.outcome,
        turn_end.error_message,
        turn_end.error_code,
        turn_end.paused,
        turn_end.scheduled,
    ) == ("failed", "provider down", "provider_unavailable", True, True)


@pytest.mark.parametrize(
    "origin, refs",
    [
        (
            ScheduledTurnOrigin(schedule_id="job-1", routine_id="routine-1"),
            ("routine-1", "job-1"),
        ),
        (ScheduledTurnOrigin(schedule_id="cop-1"), (None, "cop-1")),
        # A turn put off to a budget reset is the chat's own, not a run.
        (ScheduledTurnOrigin(schedule_id="reset-1", purpose="resume"), (None, None)),
        (ScheduledTurnOrigin(schedule_id="reset-2", purpose="send"), (None, None)),
        (None, (None, None)),
    ],
)
@pytest.mark.asyncio
async def test_a_run_names_the_routine_or_schedule_that_fired_it(origin, refs, mocker):
    """The keeper logs a delivered run on the task tied to them."""
    keeper = AsyncMock()
    # A run's outcome counts toward its failure streak; not under test here.
    mocker.patch(
        "backend.copilot.executor.scheduled_turn_alert.get_database_manager_async_client",
        return_value=MagicMock(record_scheduled_run=AsyncMock()),
    )

    with _turn_runs([], keeper, []):
        await _run(_entry(scheduled=origin))

    [turn_end] = keeper.await_args.args
    assert (turn_end.routine_id, turn_end.schedule_id) == refs


@pytest.mark.asyncio
async def test_a_keeper_that_raises_leaves_the_turn_finished():
    keeper = AsyncMock(side_effect=RuntimeError("keeper broke"))
    order: list[str] = []

    with _turn_runs([], keeper, order):
        await _run(_entry())

    assert order == ["marked", "kept"]


@pytest.mark.asyncio
async def test_an_anonymous_turn_has_no_tasks_to_keep():
    keeper = AsyncMock()

    with _turn_runs([], keeper, []):
        await _run(_entry(user_id=None))

    keeper.assert_not_awaited()


@pytest.mark.asyncio
async def test_in_the_executor_the_keeper_waits_until_the_turn_has_left():
    keeper = AsyncMock()
    order: list[str] = []
    after_turn.turn_started("turn-1")
    try:
        with _turn_runs([], keeper, order):
            await _run(_entry())
            assert order == ["marked"]
            deferred = after_turn.turn_finished("turn-1")
            for work in deferred:
                await work()
    finally:
        after_turn.turn_finished("turn-1")

    assert order == ["marked", "kept"]
    keeper.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_turn_refused_at_the_allowance_is_paused():
    """The turn never ran: it ends on the pause marker, so the keeper must
    hear it paused, or the task reads as working with nothing asking the
    person."""
    keeper = AsyncMock()
    pause = TurnPause(reason="weekly", started=False)

    with (
        _turn_runs([], keeper, []),
        patch(f"{_PROC}.refusal_for", AsyncMock(return_value=pause)),
        patch(f"{_PROC}.bill_to_credits", AsyncMock(return_value=None)),
        patch(f"{_PROC}.record_refusal", AsyncMock()),
        patch(f"{_PROC}.stream_registry.publish_chunk", AsyncMock()),
    ):
        await _run(_entry(llm_auth_provider="platform"))

    [turn_end] = keeper.await_args.args
    assert (turn_end.outcome, turn_end.paused) == ("completed", True)
