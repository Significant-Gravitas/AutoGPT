"""A reply stopped on the baseline engine is saved as stopped, with the text
the user had already seen.

Runs the executor's whole turn on the real engine, against a provider that
stays in the middle of its answer until the Stop.
"""

import asyncio
import contextlib
import json
import threading
import uuid
from collections.abc import AsyncGenerator
from typing import Any, Literal
from unittest.mock import MagicMock

import pytest
from aiohttp import web

from backend.copilot import stream_registry
from backend.copilot.baseline import service as baseline
from backend.copilot.executor.utils import CoPilotExecutionEntry, CoPilotLogMetadata
from backend.copilot.markers import is_error_marker
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.response_model import StreamBaseResponse, StreamTextDelta
from backend.copilot.session_cleanup import INTERRUPTED_TOOL_RESULT
from backend.copilot.tree import root_envelope
from backend.util.testing import cancel_left_running

from .executor_turns import BaselineTurnsViaExecutor, Executor, logger
from .invoice import Route
from .ledger import PlatformLedger
from .provider import FakeProvider
from .replies import GREETING
from .scenarios import SCENARIOS
from .stop_mid_reply_test import _paying_user
from .thread_billing_test import _config, _session
from .wire import TOOL_NAME

StoppedAt = Literal["before any text", "in its text", "in a tool"]
_TEXT = "Looking at your calendar"

paying_user = _paying_user


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize("stopped_at", ["before any text", "in its text", "in a tool"])
async def test_a_stopped_reply_keeps_its_text_and_says_it_was_stopped(
    stopped_at: StoppedAt, ledger: PlatformLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _HangingProvider(stopped_at) as provider:
        chat = _Chat(provider, monkeypatch)
        await chat.send("plan my week", stop_once=provider.hangs)
        await ledger.settle()

    *reply, marker = chat.session.messages[1:]
    assert is_error_marker(marker)
    assert stream_registry.CANCELLED_MESSAGE in (marker.content or "")
    assert chat.shown.strip() == ("" if stopped_at == "before any text" else _TEXT)
    assert "".join(row.content or "" for row in reply) == chat.shown
    # The tool's call is kept, without a result it never gave.
    calls = [call["id"] for row in reply for call in row.tool_calls or []]
    assert calls == (["call-1"] if stopped_at == "in a tool" else [])
    assert [row.role for row in reply] == (["assistant"] if chat.shown else [])


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize("stopped_at", ["before any text", "in its text", "in a tool"])
async def test_the_next_message_is_answered_without_the_marker_in_its_history(
    stopped_at: StoppedAt, ledger: PlatformLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _HangingProvider(stopped_at) as provider:
        chat = _Chat(provider, monkeypatch)
        await chat.send("plan my week", stop_once=provider.hangs)
        await chat.send("just Monday")
        await ledger.settle()

    sent = [message for message in provider.requests[1]["messages"][1:]]
    assert "COPILOT" not in json.dumps(sent)
    said = [m["content"] for m in sent if m["role"] == "assistant"]
    assert said == ([] if stopped_at == "before any text" else [f"{_TEXT} "])
    results = [m["content"] for m in sent if m["role"] == "tool"]
    assert results == ([INTERRUPTED_TOOL_RESULT] if stopped_at == "in a tool" else [])
    assert chat.session.messages[-1].content == GREETING


@pytest.mark.asyncio(loop_scope="function")
async def test_a_reply_that_finished_is_not_marked(
    ledger: PlatformLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with FakeProvider() as provider:
        chat = _Chat(provider, monkeypatch)
        await chat.send("hello")
        await ledger.settle()

    assert [row.content for row in chat.session.messages] == ["hello", GREETING]


class _HangingProvider(FakeProvider):
    """Stops answering its first request at *hangs_at*, for good; the tool it
    calls never returns either. Later requests get the usual greeting."""

    def __init__(self, hangs_at: StoppedAt) -> None:
        super().__init__()
        self.hangs = asyncio.Event()
        self.requests: list[dict[str, Any]] = []
        self._hangs_at = hangs_at

    async def _chat(self, request: web.Request, route: Route) -> web.StreamResponse:
        self.requests.append(await request.json())
        if len(self.requests) > 1:
            return await super()._chat(request, route)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        if self._hangs_at != "before any text":
            for word in _TEXT.split(" "):
                await response.write(_chunk({"content": f"{word} "}))
        if self._hangs_at == "in a tool":
            function = {"name": TOOL_NAME, "arguments": "{}"}
            call = {"index": 0, "id": "call-1", "type": "function"}
            await response.write(
                _chunk({"tool_calls": [{**call, "function": function}]})
            )
            await response.write(_chunk({}, finish_reason="tool_calls"))
            await response.write(b"data: [DONE]\n\n")
            return response
        self.hangs.set()
        with contextlib.suppress(ConnectionResetError):
            while True:
                await response.write(b": waiting\n\n")
                await asyncio.sleep(0.05)
        return response

    async def hanging_tool(self, **_: Any) -> None:
        self.hangs.set()
        await asyncio.Event().wait()


class _Chat:
    """One chat on the baseline engine, through the executor's turns."""

    def __init__(self, provider: FakeProvider, monkeypatch: pytest.MonkeyPatch) -> None:
        [scenario] = [s for s in SCENARIOS if s.id == "baseline-openrouter"]
        config = _config(baseline.config, scenario, provider)
        self.session: ChatSession = _session(scenario)
        self.shown = ""
        self._executor = Executor(monkeypatch, config, self.session, use_sdk=False)
        BaselineTurnsViaExecutor(
            monkeypatch,
            config,
            self._executor,
            provider,
            path=scenario.client_path,
            model=scenario.model,
        )
        if isinstance(provider, _HangingProvider):
            monkeypatch.setattr(baseline, "execute_tool", provider.hanging_tool)
        monkeypatch.setattr(stream_registry, "stream_and_publish", self._published)

    async def send(self, text: str, *, stop_once: asyncio.Event | None = None) -> None:
        self.session.messages.append(ChatMessage(role="user", content=text))
        entry = CoPilotExecutionEntry(
            session_id=self.session.session_id,
            turn_id=str(uuid.uuid4()),
            user_id=self.session.user_id,
            message=text,
            envelope=root_envelope(
                str(uuid.uuid4()), session_id=self.session.session_id
            ),
        )
        cancel = threading.Event()
        turn = asyncio.create_task(
            self._executor._processor._execute_async(
                entry, cancel, MagicMock(), CoPilotLogMetadata(logger=logger)
            )
        )
        try:
            if stop_once is not None:
                await asyncio.wait_for(stop_once.wait(), timeout=20)
                # What was sent before the Stop reaches the page first.
                await asyncio.sleep(0.2)
                cancel.set()
                turn.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait_for(turn, timeout=20)
        finally:
            await cancel_left_running(turn)

    async def _published(
        self, *, stream: AsyncGenerator[StreamBaseResponse, None], **_: Any
    ) -> AsyncGenerator[StreamBaseResponse, None]:
        try:
            async for event in stream:
                if isinstance(event, StreamTextDelta):
                    self.shown += event.delta
                yield event
        finally:
            await stream.aclose()


def _chunk(delta: dict[str, Any], finish_reason: str | None = None) -> bytes:
    choice = {"index": 0, "delta": delta, "finish_reason": finish_reason}
    body = {
        "id": "chatcmpl-stop",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "stop",
        "choices": [choice],
    }
    return f"data: {json.dumps(body)}\n\n".encode()
