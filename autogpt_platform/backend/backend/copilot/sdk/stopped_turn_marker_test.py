"""A turn the user stops is saved the same way wherever the Stop lands.

The executor reads the engine through a guard that runs each event as a step of
its own (``_guard_stream_with_live_access``). A Stop during a step cancels the
engine at the wait it is in. One between two steps finds the engine paused on
the event it just gave, and must still be saved as a Stop: the reloaded chat
draws its "Task stopped" card from the marker, and an open tool call without a
result makes the next model request invalid.
"""

import asyncio
import contextlib
from collections.abc import AsyncIterator, Callable
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from claude_agent_sdk import AssistantMessage, TextBlock, ToolUseBlock

from backend.copilot.executor import processor
from backend.copilot.executor.processor import _guard_stream_with_live_access
from backend.copilot.markers import is_error_marker
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamError,
    StreamTextDelta,
    StreamToolInputStart,
)
from backend.copilot.sdk import service as sdk_service
from backend.copilot.stream_heartbeat import wrap_stream_with_heartbeat
from backend.copilot.stream_registry import CANCELLED_MESSAGE
from backend.data.db_accessors import LiveResourceAccessGuard
from backend.util.testing import cancel_left_running

from .turn_cost_incomplete_test import _patched_turn, _resumed_cli_session
from .turn_cost_test import _SVC

_MODEL = "claude-sonnet-4-6"


@pytest.fixture(autouse=True)
def _live_access(monkeypatch, tmp_path) -> None:
    _resumed_cli_session(tmp_path, monkeypatch)
    monkeypatch.setattr(
        processor,
        "credit_db",
        lambda: MagicMock(has_live_resource_access=AsyncMock(return_value=True)),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("between_events", [False, True])
async def test_a_stopped_reply_is_saved_with_its_marker(between_events, monkeypatch):
    rows = await _rows_of_a_turn_ended_at(
        StreamTextDelta,
        monkeypatch,
        AssistantMessage(content=[TextBlock(text="partial")], model=_MODEL),
        between_events=between_events,
    )

    assert rows[-2].content == "partial"
    assert is_error_marker(rows[-1])
    assert CANCELLED_MESSAGE in (rows[-1].content or "")


@pytest.mark.asyncio
@pytest.mark.parametrize("between_events", [False, True])
async def test_every_tool_call_of_a_stopped_turn_has_its_result(
    between_events, monkeypatch
):
    """The first of two calls is announced before either has its row."""
    calls = [
        ToolUseBlock(id=call_id, name="Read", input={"file_path": call_id})
        for call_id in ("call-1", "call-2")
    ]
    rows = await _rows_of_a_turn_ended_at(
        StreamToolInputStart,
        monkeypatch,
        AssistantMessage(content=calls, model=_MODEL),
        between_events=between_events,
    )

    called = [call["id"] for row in rows for call in row.tool_calls or []]
    answered = [row.tool_call_id for row in rows if row.role == "tool"]
    assert called == answered == ["call-1", "call-2"]
    assert is_error_marker(rows[-1])


@pytest.mark.asyncio
async def test_a_turn_that_ends_on_its_own_error_is_not_saved_as_stopped(monkeypatch):
    """The executor stops reading at the first ``StreamError``, here a reply
    that went silent, and closes the stream as it does for a Stop."""
    monkeypatch.setattr(sdk_service, "_HEARTBEAT_INTERVAL", 0.01)
    monkeypatch.setattr(sdk_service, "_idle_timeout_threshold", lambda _adapter: 0)
    rows = await _rows_of_a_turn_ended_at(
        StreamError,
        monkeypatch,
        AssistantMessage(content=[TextBlock(text="partial")], model=_MODEL),
        between_events=True,
    )

    markers = [row for row in rows if is_error_marker(row)]
    assert len(markers) == 1
    assert CANCELLED_MESSAGE not in (markers[0].content or "")


async def _rows_of_a_turn_ended_at(
    event_type: type[StreamBaseResponse],
    monkeypatch: pytest.MonkeyPatch,
    message: AssistantMessage,
    *,
    between_events: bool,
) -> list[ChatMessage]:
    """The rows last saved by a turn cancelled once it gave an *event_type*:
    before the guard asks for the next event, or while the engine waits."""
    ended = asyncio.Event()
    if between_events:
        _hold_the_guard_after(event_type, monkeypatch, ended)
    saved: list[list[ChatMessage]] = []

    async def save(session: ChatSession, *_: object, **__: object) -> ChatSession:
        saved.append([row.model_copy(deep=True) for row in session.messages])
        return session

    async def read_like_the_executor(engine) -> None:
        events = wrap_stream_with_heartbeat(
            _guard_stream_with_live_access(engine, "test-user", None, None)
        )
        try:
            async for event in events:
                if isinstance(event, event_type) and not between_events:
                    ended.set()
        finally:
            await events.aclose()

    with _patched_turn(_MODEL, _a_reply_that_hangs_after(message)) as (_, run_turn):
        with patch(f"{_SVC}.upsert_chat_session", new=save):
            turn = asyncio.create_task(read_like_the_executor(run_turn()))
            try:
                await asyncio.wait_for(ended.wait(), timeout=10)
                turn.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await asyncio.wait_for(turn, timeout=10)
            finally:
                await cancel_left_running(turn)
    return saved[-1]


def _hold_the_guard_after(
    event_type: type[StreamBaseResponse],
    monkeypatch: pytest.MonkeyPatch,
    held: asyncio.Event,
) -> None:
    """Keep the guard where a busy runner can leave it: past one event, with
    the step for the next not started."""
    run_step = LiveResourceAccessGuard.run_step
    given: list[object] = []

    async def hold_then_run_step(self, action, *, context=None):
        if given and isinstance(given[-1], event_type):
            held.set()
            await asyncio.Event().wait()
        given.append(await run_step(self, action, context=context))
        return given[-1]

    monkeypatch.setattr(LiveResourceAccessGuard, "run_step", hold_then_run_step)


def _a_reply_that_hangs_after(message: AssistantMessage) -> Callable[..., AsyncMock]:
    async def receive() -> AsyncIterator[AssistantMessage]:
        yield message
        await asyncio.Event().wait()

    client = MagicMock()
    client.query = AsyncMock()
    client.receive_response = receive
    context = AsyncMock()
    context.__aenter__.return_value = client
    context.__aexit__.return_value = None
    return lambda *_, **__: context
