"""A chat whose saved history has a tool call without its result still gets
an answer, on the engines' own request building.

The provider refuses such a request, as the real ones do. The saved history
goes out again with every message, so a refusal would lock the chat for good.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.sdk.cli_openrouter_compat_test import _resolve_cli_path
from backend.copilot.session_cleanup import INTERRUPTED_TOOL_RESULT

from .invoice import Route
from .ledger import PlatformLedger
from .provider import FakeProvider
from .replies import GREETING
from .scenarios import SCENARIOS
from .thread_billing_test import _session, _turn_runner


def _calls(*ids: str) -> ChatMessage:
    return ChatMessage(
        role="assistant",
        content="",
        tool_calls=[
            {
                "id": id_,
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }
            for id_ in ids
        ],
    )


def _result(id_: str) -> ChatMessage:
    return ChatMessage(role="tool", content="done", tool_call_id=id_)


def _user(text: str) -> ChatMessage:
    return ChatMessage(role="user", content=text)


def _said(text: str) -> ChatMessage:
    return ChatMessage(role="assistant", content=text)


HISTORIES = {
    "stopped during a tool": [_user("one"), _calls("a", "b"), _result("a")],
    "further back": [_user("one"), _calls("a"), _user("two"), _said("ok")],
    "a result after a follow-up": [
        _user("one"),
        _calls("a", "b"),
        _result("a"),
        _user("and Friday"),
        _result("b"),
        _said("ok"),
    ],
}


@pytest.mark.asyncio(loop_scope="function")
@pytest.mark.parametrize("history", HISTORIES)
@pytest.mark.parametrize(
    "engine", ["baseline-openrouter", "baseline-anthropic", "sdk-anthropic"]
)
async def test_the_next_message_is_answered(
    engine: str,
    history: str,
    ledger: PlatformLedger,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with _StrictProvider() as provider:
        session = await _ask(
            engine, HISTORIES[history], provider, ledger, tmp_path, monkeypatch
        )

    assert provider.refused == 0
    assert session.messages[-1].role == "assistant"
    assert session.messages[-1].content == GREETING


@pytest.mark.asyncio(loop_scope="function")
async def test_baseline_says_the_call_was_interrupted_and_changes_no_saved_row(
    ledger: PlatformLedger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rows = HISTORIES["stopped during a tool"]
    async with _StrictProvider() as provider:
        session = await _ask(
            "baseline-openrouter", rows, provider, ledger, tmp_path, monkeypatch
        )

    [request] = provider.requests
    answers = {
        message["tool_call_id"]: message["content"]
        for message in request["messages"]
        if message["role"] == "tool"
    }
    assert answers == {"a": "done", "b": INTERRUPTED_TOOL_RESULT}
    saved = [(row.role, row.tool_call_id, row.content) for row in session.messages]
    assert saved[: len(rows)] == [
        (row.role, row.tool_call_id, row.content) for row in rows
    ]


async def _ask(
    engine: str,
    history: list[ChatMessage],
    provider: FakeProvider,
    ledger: PlatformLedger,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> ChatSession:
    """The chat after its next message, already saved as the route saves it."""
    [scenario] = [scenario for scenario in SCENARIOS if scenario.id == engine]
    if scenario.needs_cli and _resolve_cli_path() is None:
        pytest.skip("No Claude Code CLI binary available")
    run_turn = _turn_runner(scenario, provider, tmp_path, monkeypatch)
    session = _session(scenario)
    session.messages = [
        row.model_copy(deep=True, update={"sequence": sequence})
        for sequence, row in enumerate([*history, _user("next")])
    ]
    await run_turn(session, "next", new_pod=True)
    await ledger.settle()
    return session


class _StrictProvider(FakeProvider):
    """The fake provider, refusing a call without its result as the real ones do."""

    def __init__(self) -> None:
        super().__init__()
        self.requests: list[dict[str, Any]] = []
        self.refused = 0

    async def _messages(self, request: web.Request, route: Route) -> web.StreamResponse:
        return await self._refusal(request) or await super()._messages(request, route)

    async def _chat(self, request: web.Request, route: Route) -> web.StreamResponse:
        return await self._refusal(request) or await super()._chat(request, route)

    async def _refusal(self, request: web.Request) -> web.Response | None:
        body = await request.json()
        self.requests.append(body)
        open_calls = _calls_without_a_result(body["messages"])
        if not open_calls:
            return None
        self.refused += 1
        message = f"tool_use ids without tool_result blocks: {json.dumps(open_calls)}"
        error = {"type": "invalid_request_error", "message": message}
        return web.json_response({"type": "error", "error": error}, status=400)


def _calls_without_a_result(messages: list[dict[str, Any]]) -> list[str]:
    """A result counts only right after its call, in either API's shape."""
    unanswered: list[str] = []
    for index, message in enumerate(messages):
        if message["role"] != "assistant":
            continue
        calls = [call["id"] for call in message.get("tool_calls") or []]
        calls += _block_ids(message, "tool_use", "id")
        answered: set[str] = set()
        for reply in messages[index + 1 :]:
            if reply["role"] == "tool":
                answered.add(reply["tool_call_id"])
                continue
            answered.update(_block_ids(reply, "tool_result", "tool_use_id"))
            break
        unanswered += [call for call in calls if call not in answered]
    return unanswered


def _block_ids(message: dict[str, Any], block_type: str, key: str) -> list[str]:
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [block[key] for block in content if block.get("type") == block_type]
