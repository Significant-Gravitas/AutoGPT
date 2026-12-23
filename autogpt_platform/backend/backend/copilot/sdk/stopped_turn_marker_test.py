"""A turn the user stops is saved as stopped, wherever the Stop lands.

The executor reads the engine through a guard that runs each event as a step of
its own (``_guard_stream_with_live_access``). A Stop during a step reaches the
engine as a ``CancelledError``; one between two steps closes it instead, as a
``GeneratorExit``. The reloaded chat draws its "Task stopped" card from the row
the engine saves, so both must save it.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from claude_agent_sdk import (
    AssistantMessage,
    ResultMessage,
    TextBlock,
    ToolUseBlock,
)

from backend.copilot.constants import (
    COPILOT_ERROR_PREFIX,
    COPILOT_RETRYABLE_ERROR_PREFIX,
)
from backend.copilot.executor import processor
from backend.copilot.executor.processor import _guard_stream_with_live_access
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamError,
    StreamTextDelta,
    StreamToolInputStart,
    StreamUsage,
)
from backend.copilot.sdk import service as sdk_service
from backend.copilot.stream_heartbeat import wrap_stream_with_heartbeat
from backend.copilot.stream_registry import CANCELLED_MESSAGE
from backend.data.db_accessors import LiveResourceAccessGuard
from backend.util.testing import cancel_left_running

from .turn_cost_incomplete_test import _patched_turn, _resumed_cli_session
from .turn_cost_test import _SESSION_ID, _SVC

_MODEL = "claude-sonnet-4-6"
_ANY_ERROR = (COPILOT_ERROR_PREFIX, COPILOT_RETRYABLE_ERROR_PREFIX)


@pytest.mark.asyncio
@pytest.mark.parametrize("stop_lands", ["during an event", "between two events"])
async def test_a_stopped_turn_is_saved_as_stopped(stop_lands, tmp_path, monkeypatch):
    _resumed_cli_session(tmp_path, monkeypatch)
    ready_to_stop = asyncio.Event()
    monkeypatch.setattr(
        processor,
        "credit_db",
        lambda: MagicMock(has_live_resource_access=AsyncMock(return_value=True)),
    )
    if stop_lands == "between two events":
        _hold_the_guard_after_the_reply_starts(monkeypatch, ready_to_stop)

    async def read_like_the_executor(engine) -> None:
        events = wrap_stream_with_heartbeat(
            _guard_stream_with_live_access(engine, "test-user", None, None)
        )
        try:
            async for event in events:
                if isinstance(event, StreamTextDelta):
                    ready_to_stop.set()
        finally:
            await events.aclose()

    saved: list[list[str | None]] = []

    async def save(session: ChatSession, *_: object, **__: object) -> ChatSession:
        saved.append([message.content for message in session.messages])
        return session

    with _patched_turn(_MODEL, _a_reply_that_never_ends) as (_, run_turn):
        with patch(f"{_SVC}.upsert_chat_session", new=save):
            turn = asyncio.create_task(read_like_the_executor(run_turn()))
            try:
                await asyncio.wait_for(ready_to_stop.wait(), timeout=10)
                turn.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait_for(turn, timeout=10)
            finally:
                await cancel_left_running(turn)

    assert saved[-1][-2:] == [
        "partial",
        f"{COPILOT_ERROR_PREFIX} {CANCELLED_MESSAGE}",
    ]


@pytest.mark.asyncio
async def test_a_turn_closed_on_its_own_error_keeps_only_that_error(
    tmp_path, monkeypatch
):
    """The executor stops reading at the first ``StreamError``, here a tool call
    that timed out. Saving the turn as stopped too would answer that call in a
    row after the error, and add a second marker."""
    _resumed_cli_session(tmp_path, monkeypatch)
    monkeypatch.setattr(sdk_service, "_HEARTBEAT_INTERVAL", 0.01)
    monkeypatch.setattr(sdk_service, "_idle_timeout_threshold", lambda _adapter: 0)
    saved: list[list[str | None]] = []

    async def save(session: ChatSession, *_: object, **__: object) -> ChatSession:
        saved.append([message.content for message in session.messages])
        return session

    with _patched_turn(_MODEL, _a_tool_call_that_hangs) as (_, run_turn):
        with patch(f"{_SVC}.upsert_chat_session", new=save):
            engine = run_turn()
            async for event in engine:
                if isinstance(event, StreamError):
                    break
            await engine.aclose()

    markers = [row for row in saved[-1] if row and row.startswith(_ANY_ERROR)]
    assert len(markers) == 1
    assert CANCELLED_MESSAGE not in markers[0]


@pytest.mark.asyncio
async def test_a_stop_after_the_answer_is_complete_does_not_mark_it_stopped(
    tmp_path, monkeypatch
):
    _resumed_cli_session(tmp_path, monkeypatch)

    rows = await _rows_saved_when_closed_at(StreamUsage, _a_complete_reply)

    assert [(row.role, row.content) for row in rows[-1:]] == [("assistant", "done")]


@pytest.mark.asyncio
async def test_a_stop_before_a_tool_call_is_recorded_saves_no_result_for_it(
    tmp_path, monkeypatch
):
    """A result whose call the chat doesn't hold makes the next model request
    invalid."""
    _resumed_cli_session(tmp_path, monkeypatch)

    rows = await _rows_saved_when_closed_at(
        StreamToolInputStart, _a_tool_call_that_hangs
    )

    assert [row for row in rows if row.role == "tool"] == []
    assert rows[-1].content == f"{COPILOT_ERROR_PREFIX} {CANCELLED_MESSAGE}"


async def _rows_saved_when_closed_at(
    event_type: type[StreamBaseResponse], reply: Callable[..., AsyncMock]
) -> list[ChatMessage]:
    saved: list[list[ChatMessage]] = []

    async def save(session: ChatSession, *_: object, **__: object) -> ChatSession:
        saved.append([message.model_copy(deep=True) for message in session.messages])
        return session

    with _patched_turn(_MODEL, reply) as (_, run_turn):
        with patch(f"{_SVC}.upsert_chat_session", new=save):
            engine = run_turn()
            async for event in engine:
                if isinstance(event, event_type):
                    break
            else:
                pytest.fail(f"the turn sent no {event_type.__name__}")
            await engine.aclose()
    return saved[-1]


def _a_complete_reply(*_: object, **__: object) -> AsyncMock:
    async def receive():
        yield AssistantMessage(content=[TextBlock(text="done")], model=_MODEL)
        yield ResultMessage(
            subtype="success",
            duration_ms=100,
            duration_api_ms=100,
            is_error=False,
            num_turns=1,
            session_id=_SESSION_ID,
            usage={"input_tokens": 1, "output_tokens": 1},
            result="done",
        )

    return _client(receive)


def _a_tool_call_that_hangs(*_: object, **__: object) -> AsyncMock:
    async def receive():
        yield AssistantMessage(
            content=[ToolUseBlock(id="call-1", name="Read", input={"file_path": "a"})],
            model=_MODEL,
        )
        await asyncio.Event().wait()

    return _client(receive)


def _hold_the_guard_after_the_reply_starts(monkeypatch, held: asyncio.Event) -> None:
    """Keep the guard between the reply's first text and the next event, where
    a runner that is slow to switch tasks can leave it."""
    run_step = LiveResourceAccessGuard.run_step

    async def run_step_then_wait(self, action, *, context=None):
        event = await run_step(self, action, context=context)
        if isinstance(event, StreamTextDelta):
            held.set()
            await asyncio.Event().wait()
        return event

    monkeypatch.setattr(LiveResourceAccessGuard, "run_step", run_step_then_wait)


def _a_reply_that_never_ends(*_: object, **__: object) -> AsyncMock:
    async def receive():
        yield AssistantMessage(content=[TextBlock(text="partial")], model=_MODEL)
        await asyncio.Event().wait()

    return _client(receive)


def _client(receive: Callable[[], AsyncIterator[object]]) -> AsyncMock:
    client = MagicMock()
    client.query = AsyncMock()
    client.receive_response = receive
    context = AsyncMock()
    context.__aenter__.return_value = client
    context.__aexit__.return_value = None
    return context
