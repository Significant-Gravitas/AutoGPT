"""The processor hands every finished turn to the task keeper, after the turn
is marked done, deferred until the turn has left the executor, and a keeper
that fails never fails the turn."""

import asyncio
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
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
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.response_model import StreamError, StreamTurnPaused
from backend.copilot.tasks.keeper import TurnEnd
from backend.copilot.turn_pause import TurnPause
from backend.util.background import _background_tasks

_PROC = "backend.copilot.executor.processor"
# Only stops a hung test: each wait it caps is expected to finish at once.
_HANG_SECONDS = 10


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
def _turn_runs(
    events: list,
    keeper: AsyncMock,
    order: list[str],
    *,
    session: ChatSession | None = None,
    marking: AsyncMock | None = None,
) -> Iterator[None]:
    async def mark(*_args, **_kwargs):
        order.append("marked")
        if marking is not None:
            await marking()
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
            new=AsyncMock(
                return_value=session or ChatSession.new("user-1", dry_run=False)
            ),
        ),
    ):
        yield


async def _run(entry: CoPilotExecutionEntry, *, then_the_keeper: bool = True) -> None:
    """Run *entry*'s turn to its end; then, unless told not to, the keeper,
    which a turn no executor registered runs on its own."""
    await asyncio.create_task(
        CoPilotProcessor()._execute_async(
            entry,
            threading.Event(),
            MagicMock(),
            CoPilotLogMetadata(logger=logging.getLogger("test-keeper")),
        )
    )
    if then_the_keeper:
        await _keeper_runs_out()


async def _keeper_runs_out() -> None:
    while started := list(_background_tasks):
        await asyncio.gather(*started, return_exceptions=True)
        await asyncio.sleep(0)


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


@pytest.mark.asyncio
async def test_once_the_executor_let_the_turn_go_the_keeper_runs_on_its_own():
    """After a Stop whose cleanup outlives the worker's grace, the executor
    has already let the turn go (its after-turn registration is gone). The
    keeper then runs detached: it holds none of the turn's cleanup, and the
    turn's end is when the cleanup began, so the rows the chat's next turn
    saves meanwhile are past it."""
    release = asyncio.Event()
    order: list[str] = []
    next_turn_saved: list[datetime] = []

    async def keep_slowly(_turn_end: TurnEnd) -> None:
        # Bounded, so a keeper the cleanup waits on fails the test, not hangs it.
        await asyncio.wait_for(release.wait(), timeout=_HANG_SECONDS)
        order.append("keeper done")

    async def slow_cleanup() -> None:
        await asyncio.sleep(0.01)
        next_turn_saved.append(datetime.now(UTC))

    keeper = AsyncMock(side_effect=keep_slowly)
    with _turn_runs([], keeper, order, marking=AsyncMock(side_effect=slow_cleanup)):
        await asyncio.wait_for(
            _run(_entry(), then_the_keeper=False), timeout=_HANG_SECONDS
        )
        assert "keeper done" not in order
        release.set()
        await _keeper_runs_out()

    assert order == ["marked", "kept", "keeper done"]
    [turn_end] = keeper.await_args.args
    assert turn_end.ended_at < next_turn_saved[0]


@pytest.mark.asyncio
async def test_the_turn_names_its_own_row_already_saved():
    """A turn that waited in the queue, or a held call's wake, runs on a row
    saved with no author before the turn began. The keeper is told which row
    that is, so it counts as the creator's."""
    keeper = AsyncMock()
    session = ChatSession.new("user-1", dry_run=False)
    session.messages = [
        ChatMessage(id="row-1", role="user", content="Plan the offsite"),
        ChatMessage(id="row-2", role="assistant", content="On it."),
        ChatMessage(id="row-3", role="user", content="hi"),
    ]

    with _turn_runs([], keeper, [], session=session):
        await _run(_entry())

    [turn_end] = keeper.await_args.args
    assert turn_end.own_row_id == "row-3"


@pytest.mark.asyncio
async def test_a_row_another_participant_sent_is_not_the_turns_own():
    """In a chat others take part in, a participant's row can hold the same
    words as the creator's queued one. It is theirs, so the turn names the
    creator's row, saved with no author or naming them."""
    keeper = AsyncMock()
    session = ChatSession.new("user-1", dry_run=False)
    session.messages = [
        ChatMessage(id="row-1", role="assistant", content="Done."),
        ChatMessage(id="row-2", role="user", content="hi"),
        ChatMessage(id="row-3", role="user", content="hi", author_user_id="guest-1"),
    ]

    with _turn_runs([], keeper, [], session=session):
        await _run(_entry())

    [turn_end] = keeper.await_args.args
    assert turn_end.own_row_id == "row-2"


@pytest.mark.asyncio
async def test_a_participants_queued_row_is_not_the_turns_own():
    """A participant's turn that waited in the queue is saved with no author,
    under their usage. Holding the same words as the creator's row, it is
    still theirs, so the turn names the creator's row."""
    keeper = AsyncMock()
    session = ChatSession.new("user-1", dry_run=False)
    session.messages = [
        ChatMessage(id="row-1", role="assistant", content="Done."),
        ChatMessage(id="row-2", role="user", content="hi"),
        ChatMessage(
            id="row-3",
            role="user",
            content="hi",
            metadata={"cost_context": {"user_id": "guest-1", "trial_id": None}},
        ),
    ]

    with _turn_runs([], keeper, [], session=session):
        await _run(_entry())

    [turn_end] = keeper.await_args.args
    assert turn_end.own_row_id == "row-2"


@pytest.mark.asyncio
async def test_a_turn_whose_row_is_not_saved_names_none():
    keeper = AsyncMock()
    session = ChatSession.new("user-1", dry_run=False)
    session.messages = [ChatMessage(id="row-1", role="user", content="earlier")]

    with _turn_runs([], keeper, [], session=session):
        await _run(_entry())

    [turn_end] = keeper.await_args.args
    assert turn_end.own_row_id is None
