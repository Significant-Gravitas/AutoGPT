"""The processor shows every chunk of a turn to the early task start, and
nothing the start does reaches the turn: a watch that breaks, or a start that
never ends, leaves the turn's chunks and outcome as they were."""

import asyncio
import json
import logging
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pytest_mock import MockerFixture

from backend.copilot.executor.processor import CoPilotProcessor
from backend.copilot.executor.utils import CoPilotExecutionEntry, CoPilotLogMetadata
from backend.copilot.model import ChatSession
from backend.copilot.response_model import (
    StreamTextDelta,
    StreamToolInputAvailable,
    StreamToolOutputAvailable,
)
from backend.copilot.tasks import early
from backend.copilot.tasks.early import EarlyTaskStart

_PROC = "backend.copilot.executor.processor"

_EVENTS = [
    StreamToolInputAvailable(
        toolCallId="call-todo",
        toolName="TodoWrite",
        input={"todos": [{"content": "Find flights", "status": "in_progress"}]},
    ),
    StreamToolOutputAvailable(
        toolCallId="call-todo", toolName="TodoWrite", output="Todos updated."
    ),
    StreamToolOutputAvailable(
        toolCallId="call-send",
        toolName="send_email",
        output=json.dumps({"type": "approval_required", "review_id": "review-1"}),
    ),
    StreamTextDelta(id="text-1", delta="Planned."),
]


@pytest.fixture(autouse=True)
def turn_admitted(mocker: MockerFixture) -> None:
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
    mocker.patch(f"{_PROC}.keep_tasks_after_turn", AsyncMock())


@pytest.fixture(autouse=True)
def tasks_on(mocker: MockerFixture) -> None:
    mocker.patch.object(early, "tasks_may_be_on", return_value=True)
    mocker.patch.object(early, "tasks_enabled", AsyncMock(return_value=True))


class _Stream:
    """The turn's published stream, recording each chunk the loop takes."""

    def __init__(self, events: list) -> None:
        self._events = list(events)
        self.taken: list[Any] = []

    def __aiter__(self):
        return self

    async def __anext__(self):
        # A real stream waits between chunks, so background work runs.
        await asyncio.sleep(0)
        if not self._events:
            raise StopAsyncIteration
        event = self._events.pop(0)
        self.taken.append(event)
        return event

    async def aclose(self) -> None:
        return None


def _entry(**changes: Any) -> CoPilotExecutionEntry:
    return CoPilotExecutionEntry.model_validate(
        {
            "session_id": "sess-1",
            "turn_id": "turn-1",
            "user_id": "user-1",
            "message": "Plan my trip",
            "request_arrival_at": 0.0,
        }
        | changes
    )


@contextmanager
def _turn_runs(stream: _Stream, marked: list[dict]) -> Iterator[None]:
    async def mark(*_args: Any, **kwargs: Any) -> bool:
        marked.append(kwargs)
        return True

    with (
        patch(f"{_PROC}.ChatConfig", return_value=MagicMock(test_mode=True)),
        patch(f"{_PROC}.stream_chat_completion_dummy", return_value=MagicMock()),
        patch(f"{_PROC}.stream_registry.stream_and_publish", return_value=stream),
        patch(f"{_PROC}.stream_registry.mark_session_completed", new=mark),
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
            CoPilotLogMetadata(logger=logging.getLogger("test-early")),
        )
    )


@pytest.mark.asyncio
async def test_every_chunk_of_the_turn_reaches_the_watch(mocker: MockerFixture):
    seen: list[Any] = []
    mocker.patch.object(
        EarlyTaskStart,
        "observe",
        autospec=True,
        side_effect=lambda _, c: seen.append(c),
    )
    stream = _Stream(_EVENTS)

    with _turn_runs(stream, []):
        await _run(_entry())

    assert seen == _EVENTS


@pytest.mark.asyncio
async def test_a_watch_that_breaks_leaves_the_turn_as_it_was(mocker: MockerFixture):
    mocker.patch.object(
        EarlyTaskStart, "_observe", side_effect=RuntimeError("watch broke")
    )
    start = mocker.patch.object(early, "start_for_signal", AsyncMock())
    stream = _Stream(_EVENTS)
    marked: list[dict] = []

    with _turn_runs(stream, marked):
        await _run(_entry())

    assert stream.taken == _EVENTS
    [completed] = marked
    assert (completed["error_message"], completed["error_code"]) == (None, None)
    start.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_anonymous_turn_builds_no_watch(mocker: MockerFixture):
    built = mocker.spy(EarlyTaskStart, "for_turn")
    spawn = mocker.patch.object(early, "spawn_background_task")
    stream = _Stream(_EVENTS)

    with _turn_runs(stream, []):
        await _run(_entry(user_id=None))

    assert built.spy_return is None
    spawn.assert_not_called()
    assert stream.taken == _EVENTS


@pytest.mark.asyncio
async def test_a_start_that_never_ends_never_holds_the_turn(mocker: MockerFixture):
    never = asyncio.Event()
    starting = asyncio.Event()

    async def stuck(*_args: Any, **_kwargs: Any) -> None:
        starting.set()
        await never.wait()

    mocker.patch.object(early, "start_for_signal", side_effect=stuck)
    mocker.patch.object(early.config, "task_early_start_timeout_s", 3600.0)
    spawned: list[asyncio.Task] = []
    real_spawn = early.spawn_background_task

    def spawn(coro: Any, *, name: str) -> asyncio.Task:
        task = real_spawn(coro, name=name)
        spawned.append(task)
        return task

    mocker.patch.object(early, "spawn_background_task", side_effect=spawn)
    stream = _Stream(_EVENTS)
    marked: list[dict] = []

    try:
        with _turn_runs(stream, marked):
            await _run(_entry())
            # The turn ended, marked done, while the start still waits.
            assert stream.taken == _EVENTS
            assert [m["error_message"] for m in marked] == [None]
            await starting.wait()
            assert not all(task.done() for task in spawned)
    finally:
        for task in spawned:
            task.cancel()
        await asyncio.gather(*spawned, return_exceptions=True)
