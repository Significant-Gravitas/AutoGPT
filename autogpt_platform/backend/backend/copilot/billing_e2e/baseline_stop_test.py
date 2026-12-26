"""A reply stopped on the baseline engine is saved as stopped, with the text
the user had already seen.

Runs the executor's whole turn on the real engine, against a provider that
stays in the middle of its answer until the Stop.
"""

import asyncio
import contextlib
import json
import threading
from collections.abc import AsyncGenerator
from typing import Any, Literal

import pytest
from aiohttp import web

from backend.copilot import stream_registry
from backend.copilot.baseline import service as baseline
from backend.copilot.markers import is_stopped_marker
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.response_model import (
    StreamBaseResponse,
    StreamTextDelta,
    StreamToolOutputAvailable,
)
from backend.copilot.session_cleanup import INTERRUPTED_TOOL_RESULT
from backend.copilot.tools.delegated_answer import answer_in
from backend.copilot.tools.expert_delegation import DELEGATED_TASK_KEY
from backend.copilot.tools.models import (
    ApprovalRequiredResponse,
    ClarificationNeededResponse,
)
from backend.copilot.turn_ending import has_no_answer, how_it_ended
from backend.util.testing import cancel_left_running

from .executor_turns import BaselineTurnsViaExecutor, Executor
from .invoice import Route
from .ledger import PlatformLedger
from .provider import FakeProvider
from .replies import AFTER_TOOL, GREETING, TOOL_MARKER
from .scenarios import SCENARIOS
from .stop_mid_reply_test import _paying_user
from .thread_billing_test import _config, _session
from .wire import TOOL_NAME

StoppedAt = Literal["before any text", "in its text", "in a tool", "between two words"]
_TEXT = "Looking at your calendar"
_WAITS = {
    "an approval": ApprovalRequiredResponse(
        message="Held.", tool_name="send_email", reason="It asks.", review_id="r1"
    ),
    "an answer": ClarificationNeededResponse(message="Which week?", questions=[]),
}

paying_user = _paying_user


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize("stopped_at", ["before any text", "in its text", "in a tool"])
async def test_a_stopped_reply_keeps_its_text_and_says_it_was_stopped(
    stopped_at: StoppedAt, ledger: PlatformLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _HangingProvider(stopped_at) as provider:
        chat = _Chat(provider, monkeypatch)
        await chat.send("plan my week", stop_at=stopped_at)
        await ledger.settle()

    *reply, marker = chat.session.messages[1:]
    assert is_stopped_marker(marker)
    assert chat.shown.strip() == ("" if stopped_at == "before any text" else _TEXT)
    assert "".join(row.content or "" for row in reply) == chat.shown
    # The tool's call is kept, without a result it never gave.
    calls = [call["id"] for row in reply for call in row.tool_calls or []]
    assert calls == (["call-1"] if stopped_at == "in a tool" else [])
    assert [row.role for row in reply] == (["assistant"] if chat.shown else [])
    # Also without the marker, which can't follow once the next turn began.
    assert not reply or has_no_answer(how_it_ended(reply))


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize("stopped_at", ["before any text", "in its text", "in a tool"])
async def test_the_next_message_is_answered_without_the_marker_in_its_history(
    stopped_at: StoppedAt, ledger: PlatformLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with _HangingProvider(stopped_at) as provider:
        chat = _Chat(provider, monkeypatch)
        await chat.send("plan my week", stop_at=stopped_at)
        await chat.send("just Monday")
        await ledger.settle()

    _system, *sent = provider.requests[1]["messages"]
    assert "COPILOT" not in json.dumps(sent)
    said = [m["content"] for m in sent if m["role"] == "assistant"]
    assert said == ([] if stopped_at == "before any text" else [f"{_TEXT} "])
    results = [m["content"] for m in sent if m["role"] == "tool"]
    assert results == ([INTERRUPTED_TOOL_RESULT] if stopped_at == "in a tool" else [])
    assert chat.session.messages[-1].content == GREETING


@pytest.mark.asyncio(loop_scope="function")
async def test_a_stop_between_two_words_keeps_what_was_shown(
    ledger: PlatformLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing is cancelled here: the executor finds the Stop at the next event
    and closes the engine, which saves its text before the marker."""
    async with _HangingProvider("between two words") as provider:
        chat = _Chat(provider, monkeypatch)
        await chat.send("plan my week", stop_at="between two words")
        await ledger.settle()

    _asked, reply, marker = chat.session.messages
    assert chat.shown.startswith(_TEXT)
    assert reply.content == chat.shown
    assert is_stopped_marker(marker)


@pytest.mark.asyncio(loop_scope="function")
async def test_a_reply_that_finished_is_not_marked(
    ledger: PlatformLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    async with FakeProvider() as provider:
        chat = _Chat(provider, monkeypatch)
        await chat.send("hello")
        await ledger.settle()

    assert [row.content for row in chat.session.messages] == ["hello", GREETING]
    assert not has_no_answer(how_it_ended(chat.session.messages))


@pytest.mark.asyncio(loop_scope="function")
async def test_what_was_written_before_a_failure_is_no_answer(
    ledger: PlatformLedger, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever the order in which the error and the text are saved."""
    async with _DroppingProvider() as provider:
        chat = _Chat(provider, monkeypatch)
        await chat.send("plan my week")
        await ledger.settle()

    _asked, *reply = chat.session.messages
    assert _TEXT in "".join(row.content or "" for row in reply)
    assert has_no_answer(how_it_ended(reply))


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize("failed", [True, False])
@pytest.mark.parametrize("waits_for", list(_WAITS))
async def test_a_card_is_the_end_of_a_task_only_when_its_turn_ended_there(
    waits_for: str,
    failed: bool,
    ledger: PlatformLedger,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The provider hangs up after the tool gave its card, or goes on. The task is read
    from the rows in the order the engine left them in."""
    async with (
        _DroppingProvider(after_the_tool=True) if failed else FakeProvider()
    ) as provider:
        chat = _Chat(provider, monkeypatch)

        async def card(*, tool_call_id: str, **_: Any) -> StreamToolOutputAvailable:
            return StreamToolOutputAvailable(
                toolCallId=tool_call_id,
                toolName=TOOL_NAME,
                output=_WAITS[waits_for].model_dump_json(),
            )

        monkeypatch.setattr(baseline, "execute_tool", card)
        await chat.send(f"plan my week {TOOL_MARKER}")
        await ledger.settle()

    task, *reply = chat.session.messages
    task.metadata = {"from_session_id": "delegator", DELEGATED_TASK_KEY: "t-1"}
    # The error is saved first, and the rows of the round after it.
    assert [row.role for row in reply] == (
        ["assistant", "assistant", "tool"]
        if failed
        else ["assistant", "tool", "assistant"]
    )
    for name in (None, "t-1"):
        told = answer_in(chat.session, "delegator", "Bea", name)
        assert (told.outcome, told.result.response_text) == (
            ("failed", "") if failed else ("completed", AFTER_TOOL)
        )


class _DroppingProvider(FakeProvider):
    """Hangs up in the middle of its answer, or *after_the_tool* it called gave its
    result."""

    def __init__(self, *, after_the_tool: bool = False) -> None:
        super().__init__()
        self._after_the_tool = after_the_tool
        self._asked = 0

    async def _chat(self, request: web.Request, route: Route) -> web.StreamResponse:
        self._asked += 1
        if self._after_the_tool and self._asked == 1:
            return await super()._chat(request, route)
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        if not self._after_the_tool:
            await response.write(_chunk({"content": _TEXT}))
        assert request.transport is not None
        request.transport.close()
        return response


class _HangingProvider(FakeProvider):
    """Stops answering its first request at *hangs_at*, for good; the tool it
    calls never returns either. "between two words" it never stops: more words
    keep coming. Later requests get the usual greeting."""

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
        writes_on = self._hangs_at == "between two words"
        more = _chunk({"content": "more "}) if writes_on else b": waiting\n\n"
        with contextlib.suppress(ConnectionResetError):
            while True:
                await response.write(more)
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
        self._shows_the_text = asyncio.Event()
        self._provider = provider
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

    async def send(self, text: str, *, stop_at: StoppedAt | None = None) -> None:
        self.session.messages.append(ChatMessage(role="user", content=text))
        entry = self._executor.register(self.session, text)
        cancel = threading.Event()
        turn = asyncio.create_task(self._executor.execute(entry, cancel))
        try:
            if stop_at is not None:
                await asyncio.wait_for(self._reaches(stop_at), timeout=20)
                cancel.set()
                if stop_at != "between two words":
                    turn.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.wait_for(turn, timeout=20)
        finally:
            await cancel_left_running(turn)

    async def _reaches(self, stop_at: StoppedAt) -> None:
        """The provider is there, and the page has the text sent before it."""
        assert isinstance(self._provider, _HangingProvider)
        await self._provider.hangs.wait()
        if stop_at != "before any text":
            await self._shows_the_text.wait()

    async def _published(
        self, *, stream: AsyncGenerator[StreamBaseResponse, None], **_: Any
    ) -> AsyncGenerator[StreamBaseResponse, None]:
        try:
            async for event in stream:
                if isinstance(event, StreamTextDelta):
                    self.shown += event.delta
                    if self.shown.strip() == _TEXT:
                        self._shows_the_text.set()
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
