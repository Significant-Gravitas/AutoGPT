import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import cast

import httpx
import pytest
from aiohttp import ClientSession, ClientTimeout, web
from openai import AuthenticationError

from backend.copilot.pending_messages import (
    PendingMessage,
    PendingReport,
    format_pending_as_followup,
    report_block,
)
from backend.copilot.provider_failure import ProviderFailureKind
from backend.copilot.sdk import codex_compat_gateway
from backend.copilot.sdk.codex_compat_gateway import (
    CodexAnthropicGateway,
    _safe_tool_name,
    _serialize_messages,
)
from backend.integrations.codex.models import (
    CodexDynamicToolCall,
    CodexDynamicToolResult,
    CodexDynamicToolSpec,
    CodexInvocationRequest,
    CodexInvocationResult,
    CodexStreamEvent,
    CodexTokenUsage,
)
from backend.integrations.credential_lease import CredentialLease


class _FakeAgentSession:
    def __init__(self, *, use_tool: bool = False) -> None:
        self.use_tool = use_tool
        self.requests: list[CodexInvocationRequest] = []
        self.tools: list[list[CodexDynamicToolSpec]] = []
        self.tool_result: CodexDynamicToolResult | None = None
        self.cancelled = asyncio.Event()

    async def invoke(
        self,
        request,
        dynamic_tools,
        tool_handler,
        event_handler=None,
    ) -> CodexInvocationResult:
        self.requests.append(request)
        self.tools.append(dynamic_tools)
        try:
            if self.use_tool:
                self.tool_result = await tool_handler(
                    CodexDynamicToolCall(
                        thread_id="thread-1",
                        turn_id="turn-1",
                        call_id="call-1",
                        tool=dynamic_tools[0].name,
                        arguments={"query": "status"},
                    )
                )
            if event_handler is not None:
                await event_handler(
                    CodexStreamEvent(
                        type="text_delta", delta="done" if self.use_tool else "hello"
                    )
                )
            return _result("done" if self.use_tool else "hello")
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


class _FailingAgentSession(_FakeAgentSession):
    def __init__(self, error: BaseException) -> None:
        super().__init__()
        self.error = error

    async def invoke(
        self,
        request,
        dynamic_tools,
        tool_handler,
        event_handler=None,
    ) -> CodexInvocationResult:
        raise self.error


class _FailingOnTheRelaunchSession(_FakeAgentSession):
    """A tool call, then an attempt that dies, then one that works."""

    def __init__(self) -> None:
        super().__init__(use_tool=True)

    async def invoke(
        self,
        request,
        dynamic_tools,
        tool_handler,
        event_handler=None,
    ) -> CodexInvocationResult:
        self.requests.append(request)
        self.tools.append(dynamic_tools)
        if len(self.requests) == 1:
            self.tool_result = await tool_handler(
                CodexDynamicToolCall(
                    thread_id="thread-1",
                    turn_id="turn-1",
                    call_id="call-1",
                    tool=dynamic_tools[0].name,
                    arguments={"query": "status"},
                )
            )
            return _result("done")
        if len(self.requests) == 2:
            raise RuntimeError("codex transport blew up")
        return _result("recovered")


class _FinalWithoutDeltaSession:
    async def invoke(
        self,
        request,
        dynamic_tools,
        tool_handler,
        event_handler=None,
    ) -> CodexInvocationResult:
        assert event_handler is not None
        await event_handler(CodexStreamEvent(type="text_delta", delta="before tool"))
        await tool_handler(
            CodexDynamicToolCall(
                thread_id="thread-before",
                turn_id="turn-before",
                call_id="raw-before",
                tool=dynamic_tools[0].name,
                arguments={},
            )
        )
        return _result("after tool")


class _CollidingCallSession:
    def __init__(self) -> None:
        self.results: dict[int, CodexDynamicToolResult] = {}
        self.raw_call_ids: list[str] = []

    async def invoke(
        self,
        request,
        dynamic_tools,
        tool_handler,
        event_handler=None,
    ) -> CodexInvocationResult:
        invocation_index = len(self.raw_call_ids)
        self.raw_call_ids.append("raw-collision")
        result = await tool_handler(
            CodexDynamicToolCall(
                thread_id=f"thread-{invocation_index}",
                turn_id=f"turn-{invocation_index}",
                call_id="raw-collision",
                tool=dynamic_tools[0].name,
                arguments={"invocation": invocation_index},
            )
        )
        self.results[invocation_index] = result
        assert event_handler is not None
        await event_handler(
            CodexStreamEvent(type="text_delta", delta=f"completed:{result.content}")
        )
        return _result(f"completed:{result.content}")


class _TwoRoundSession:
    """Codex calling a tool, then another, as a long turn does."""

    def __init__(self) -> None:
        self.tool_results: list[CodexDynamicToolResult] = []

    async def invoke(
        self,
        request,
        dynamic_tools,
        tool_handler,
        event_handler=None,
    ) -> CodexInvocationResult:
        for round_index in range(2):
            self.tool_results.append(
                await tool_handler(
                    CodexDynamicToolCall(
                        thread_id="thread-1",
                        turn_id="turn-1",
                        call_id=f"call-{round_index}",
                        tool=dynamic_tools[0].name,
                        arguments={"round": round_index},
                    )
                )
            )
        assert event_handler is not None
        await event_handler(CodexStreamEvent(type="text_delta", delta="done"))
        return _result("done")


class _FakeTransport:
    def __init__(self, session: _FakeAgentSession) -> None:
        self.session = session
        self.entered = False
        self.exited = False

    @asynccontextmanager
    async def agent_session(
        self,
        _lease: CredentialLease,
    ) -> AsyncIterator[_FakeAgentSession]:
        self.entered = True
        try:
            yield self.session
        finally:
            self.exited = True


def _result(text: str) -> CodexInvocationResult:
    return CodexInvocationResult(
        response_id="response-1",
        final_response=text,
        status="completed",
        usage=CodexTokenUsage(
            input_tokens=10,
            cached_input_tokens=2,
            output_tokens=3,
            reasoning_output_tokens=1,
            total_tokens=13,
        ),
    )


def _lease() -> CredentialLease:
    # A failure names the account it spent, as a real lease carries.
    credentials = SimpleNamespace(id="codex-test-credential")
    return cast(CredentialLease, SimpleNamespace(credentials=credentials))


def _headers(gateway: CodexAnthropicGateway) -> dict[str, str]:
    return {"Authorization": f"Bearer {gateway.auth_token}"}


async def _post_simple_message(gateway: CodexAnthropicGateway) -> int:
    async with ClientSession() as client:
        response = await client.post(
            f"{gateway.base_url}/v1/messages",
            headers=_headers(gateway),
            json={"messages": [{"role": "user", "content": "hello"}]},
        )
        await response.read()
        return response.status


def _events(body: str) -> list[dict[str, object]]:
    return [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ")
    ]


def _tool_request(message: str, *, stream: bool | None = None) -> dict[str, object]:
    payload: dict[str, object] = {
        "messages": [{"role": "user", "content": message}],
        "tools": [
            {
                "name": "mcp.tool/status",
                "description": "Read status",
                "input_schema": {"type": "object"},
            }
        ],
    }
    if stream is not None:
        payload["stream"] = stream
    return payload


def _tool_result_request(
    gateway_call_id: str,
    content: str,
    *,
    stream: bool | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": gateway_call_id,
                        "content": content,
                    }
                ],
            }
        ]
    }
    if stream is not None:
        payload["stream"] = stream
    return payload


_USER_FOLLOW_UP = format_pending_as_followup(
    [PendingMessage(content="also check the logs")]
)
_TOTAL_TOKENS = "<total_tokens>14989339 tokens left</total_tokens>"
# What the CLI sends with a tool result whose PostToolUse hook returned a
# queued message: the hook's label and context, then (CLI 2.1.296) its own
# token count.
_HOOK_CONTEXT = (
    "PostToolUse:mcp__copilot__run_block hook additional context: "
    f"{_USER_FOLLOW_UP}\n\n{_TOTAL_TOKENS}"
)


def _with_cli_context(
    payload: dict[str, object],
    shape: str,
    text: str = _HOOK_CONTEXT,
) -> dict[str, object]:
    """Add what the CLI sends with a tool result, in one of its shapes.

    Given a non-Claude model name, as on the ChatGPT route, the CLI sends it
    as a ``system`` message after the tool_result's message: a text block on
    2.1.284, which claude-agent-sdk 0.2.161 bundles, a string on 2.1.296.
    Older builds put it in a text block beside the tool_result; given a Claude
    model name, the CLI folds it into the tool_result's own content.
    """
    messages = cast(list[dict[str, object]], payload["messages"])
    if shape == "system-message":
        messages.append({"role": "system", "content": text})
        return payload
    if shape == "system-message-blocks":
        messages.append({"role": "system", "content": [{"type": "text", "text": text}]})
        return payload
    reminder = {
        "type": "text",
        "text": f"<system-reminder>\n{text}\n</system-reminder>",
    }
    content = cast(list[dict[str, object]], messages[-1]["content"])
    if shape == "beside-result":
        content.append(reminder)
        return payload
    result = content[0]
    result["content"] = [{"type": "text", "text": str(result["content"])}, reminder]
    return payload


async def _answer_first_tool_call(
    client: ClientSession,
    gateway: CodexAnthropicGateway,
    shape: str,
    text: str = _HOOK_CONTEXT,
) -> dict[str, object]:
    """Start a turn, then build the request that answers its tool call."""
    first = await client.post(
        f"{gateway.base_url}/v1/messages",
        headers=_headers(gateway),
        json=_tool_request("run", stream=True),
    )
    gateway_call_id = _streamed_tool_use_id(_events(await first.text()))
    return _with_cli_context(
        _tool_result_request(gateway_call_id, "one result", stream=True),
        shape,
        text,
    )


def _tool_use_message(call_id: str) -> dict[str, object]:
    return {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": call_id, "name": "mcp.tool/status", "input": {}}
        ],
    }


def _tool_result_message(call_id: str, content: str) -> dict[str, object]:
    return {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": call_id, "content": content}
        ],
    }


def _streamed_tool_use_id(events: list[dict[str, object]]) -> str:
    start = next(
        event
        for event in events
        if event["type"] == "content_block_start"
        and cast(dict[str, object], event["content_block"])["type"] == "tool_use"
    )
    call_id = cast(dict[str, object], start["content_block"])["id"]
    assert isinstance(call_id, str)
    return call_id


def _tool_use_id(payload: dict[str, object]) -> str:
    content = payload["content"]
    assert isinstance(content, list)
    block = next(
        item
        for item in content
        if isinstance(item, dict) and item.get("type") == "tool_use"
    )
    call_id = block["id"]
    assert isinstance(call_id, str)
    return call_id


def test_reserved_mcp_tool_name_is_deterministically_remapped() -> None:
    original = "mcp__copilot__add_understanding"

    first = _safe_tool_name(original, set())
    second = _safe_tool_name(original, set())

    assert first == second
    assert first != original
    assert not first.startswith("mcp__")
    assert len(first) <= 128


def test_reserved_mcp_tool_name_collision_is_remapped_uniquely() -> None:
    original = "mcp__copilot__add_understanding"
    first = _safe_tool_name(original, set())

    collided = _safe_tool_name(original, {first})

    assert collided != first
    assert collided == _safe_tool_name(original, {first})
    assert not collided.startswith("mcp__")
    assert len(collided) <= 128


def test_reserved_mcp_tool_name_remap_respects_max_length() -> None:
    remapped = _safe_tool_name("mcp__" + "x" * 300, set())

    assert len(remapped) == 128
    assert not remapped.startswith("mcp__")


def test_non_reserved_valid_tool_name_is_unchanged() -> None:
    assert _safe_tool_name("regular_tool", set()) == "regular_tool"


def test_non_reserved_tool_name_collision_preserves_digest() -> None:
    original = "regular tool"
    first = _safe_tool_name(original, set())

    collided = _safe_tool_name(original, {first})

    digest = first.rsplit("_", 1)[-1]
    assert collided.endswith(f"_{digest}_1")
    assert collided != first
    assert len(collided) <= 128


@pytest.mark.asyncio
async def test_streams_codex_text_as_anthropic_events() -> None:
    session = _FakeAgentSession()
    transport = _FakeTransport(session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        effort="high",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            response = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json={
                    "model": "ignored-by-transport",
                    "stream": True,
                    "system": "follow the system",
                    "messages": [{"role": "user", "content": "hello"}],
                },
            )
            assert response.status == 200
            events = _events(await response.text())

        assert [event["type"] for event in events] == [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop",
        ]
        assert events[2]["delta"] == {"type": "text_delta", "text": "hello"}
        assert events[0]["message"]["usage"]["input_tokens"] > 0
        assert session.requests[0].model == "gpt-5.6-terra"
        assert session.requests[0].effort == "high"
        assert session.requests[0].instructions == "follow the system"
        assert '"content":"hello"' in session.requests[0].prompt
        assert gateway.result is not None
        assert gateway.result.usage is not None
        assert gateway.result.usage.input_tokens == 10

    assert transport.entered
    assert transport.exited


@pytest.mark.asyncio
async def test_transport_failure_logs_useful_bounded_context(
    caplog: pytest.LogCaptureFixture,
) -> None:
    session = _FailingAgentSession(
        RuntimeError("app-server overloaded while starting turn " + "x" * 500)
    )
    transport = _FakeTransport(session)
    with caplog.at_level(
        logging.ERROR,
        logger="backend.copilot.sdk.codex_compat_gateway",
    ):
        async with CodexAnthropicGateway(
            credential_lease=_lease(),
            model="gpt-5.6-terra",
            transport=transport,
        ) as gateway:
            status = await _post_simple_message(gateway)

    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == "backend.copilot.sdk.codex_compat_gateway"
    ]
    assert status == 502
    assert len(messages) == 1
    assert "exception_type=RuntimeError" in messages[0]
    assert "app-server overloaded while starting turn" in messages[0]
    assert len(messages[0]) < 340
    assert messages[0].endswith("...")


@pytest.mark.asyncio
async def test_transport_failure_logs_redact_all_auth_shapes(
    caplog: pytest.LogCaptureFixture,
) -> None:
    jwt = "eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJ1c2VyIn0.signaturevalue"
    bearer = "bearer-top-secret-123"
    access_token = "access-top-secret-456"
    refresh_token = "refresh-top-secret-789"
    provider_secret = "provider-top-secret-012"
    device_code = "ABCD-EFGH"
    session = _FailingAgentSession(RuntimeError("not configured"))
    transport = _FakeTransport(session)
    with caplog.at_level(
        logging.ERROR,
        logger="backend.copilot.sdk.codex_compat_gateway",
    ):
        async with CodexAnthropicGateway(
            credential_lease=_lease(),
            model="gpt-5.6-terra",
            transport=transport,
        ) as gateway:
            capability = gateway.auth_token
            session.error = RuntimeError(
                f"upstream auth failed jwt={jwt} Authorization: Bearer {bearer} "
                f"access_token={access_token} "
                f'"refresh_token":"{refresh_token}" '
                f"device verification {device_code} capability={capability} "
                f'provider_state={{"tokens":{{"access_token":"{provider_secret}"}}}}'
            )
            status = await _post_simple_message(gateway)

    message = "\n".join(
        record.getMessage()
        for record in caplog.records
        if record.name == "backend.copilot.sdk.codex_compat_gateway"
    )
    assert status == 502
    assert "exception_type=RuntimeError" in message
    assert "upstream auth failed" in message
    assert "[REDACTED]" in message
    for secret in (
        jwt,
        bearer,
        access_token,
        refresh_token,
        provider_secret,
        device_code,
        capability,
    ):
        assert secret not in message


@pytest.mark.asyncio
async def test_round_trips_tool_use_through_claude_harness() -> None:
    original_tool_name = "mcp__copilot__add_understanding"
    session = _FakeAgentSession(use_tool=True)
    transport = _FakeTransport(session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-sol",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json={
                    "stream": True,
                    "messages": [{"role": "user", "content": "check"}],
                    "tools": [
                        {
                            "name": original_tool_name,
                            "description": "Read status",
                            "input_schema": {
                                "type": "object",
                                "properties": {"query": {"type": "string"}},
                            },
                        }
                    ],
                },
            )
            first_events = _events(await first.text())
            tool_start = next(
                event
                for event in first_events
                if event["type"] == "content_block_start"
            )
            content_block = tool_start["content_block"]
            assert content_block["type"] == "tool_use"
            assert content_block["name"] == original_tool_name
            assert content_block["input"] == {}
            gateway_call_id = content_block["id"]
            assert isinstance(gateway_call_id, str)
            assert gateway_call_id.startswith("toolu_codex_")
            assert gateway_call_id != "call-1"
            assert first_events[-2]["delta"] == {
                "stop_reason": "tool_use",
                "stop_sequence": None,
            }

            second = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json={
                    "stream": True,
                    "messages": [
                        {"role": "user", "content": "check"},
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": gateway_call_id,
                                    "name": original_tool_name,
                                    "input": {"query": "status"},
                                }
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": gateway_call_id,
                                    "content": "all green",
                                }
                            ],
                        },
                    ],
                },
            )
            second_events = _events(await second.text())

        assert any(
            event.get("delta") == {"type": "text_delta", "text": "done"}
            for event in second_events
        )
        assert second_events[-2]["delta"] == {
            "stop_reason": "end_turn",
            "stop_sequence": None,
        }
        assert session.tool_result == CodexDynamicToolResult(
            content="all green",
            success=True,
        )
        assert session.tools[0][0].name != original_tool_name
        assert not session.tools[0][0].name.startswith("mcp__")


@pytest.mark.asyncio
async def test_messages_default_to_nonstreaming_and_report_estimated_input() -> None:
    transport = _FakeTransport(_FakeAgentSession())
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-luna",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            response = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json={"messages": [{"role": "user", "content": "hello"}]},
            )
            payload = await response.json()
            count_response = await client.post(
                f"{gateway.base_url}/v1/messages/count_tokens",
                headers=_headers(gateway),
                json={"messages": [{"role": "user", "content": "hello"}]},
            )
            count_payload = await count_response.json()

    assert response.status == 200
    assert payload["type"] == "message"
    assert payload["content"] == [{"type": "text", "text": "hello"}]
    assert payload["usage"]["input_tokens"] > 0
    assert payload["usage"]["input_tokens"] == count_payload["input_tokens"]


@pytest.mark.asyncio
async def test_final_response_fallback_is_scoped_to_each_tool_boundary() -> None:
    transport = _FakeTransport(_FinalWithoutDeltaSession())
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run", stream=True),
            )
            first_events = _events(await first.text())
            tool_start = next(
                event
                for event in first_events
                if event["type"] == "content_block_start"
                and event["content_block"]["type"] == "tool_use"
            )
            gateway_call_id = tool_start["content_block"]["id"]
            assert isinstance(gateway_call_id, str)

            second = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_result_request(
                    gateway_call_id,
                    "ok",
                    stream=True,
                ),
            )
            second_events = _events(await second.text())

    assert any(
        event.get("delta") == {"type": "text_delta", "text": "before tool"}
        for event in first_events
    )
    assert any(
        event.get("delta") == {"type": "text_delta", "text": "after tool"}
        for event in second_events
    )


@pytest.mark.asyncio
async def test_raw_codex_call_id_collisions_are_isolated_by_gateway_ids() -> None:
    agent_session = _CollidingCallSession()
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-sol",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first_response, second_response = await asyncio.gather(
                client.post(
                    f"{gateway.base_url}/v1/messages",
                    headers=_headers(gateway),
                    json=_tool_request("first"),
                ),
                client.post(
                    f"{gateway.base_url}/v1/messages",
                    headers=_headers(gateway),
                    json=_tool_request("second"),
                ),
            )
            first_payload, second_payload = await asyncio.gather(
                first_response.json(),
                second_response.json(),
            )
            first_id = _tool_use_id(first_payload)
            second_id = _tool_use_id(second_payload)

            cross_conversation = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json={
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": first_id,
                                    "content": "wrong-first",
                                },
                                {
                                    "type": "tool_result",
                                    "tool_use_id": second_id,
                                    "content": "wrong-second",
                                },
                            ],
                        }
                    ]
                },
            )

            first_result, second_result = await asyncio.gather(
                client.post(
                    f"{gateway.base_url}/v1/messages",
                    headers=_headers(gateway),
                    json=_tool_result_request(first_id, "first-result"),
                ),
                client.post(
                    f"{gateway.base_url}/v1/messages",
                    headers=_headers(gateway),
                    json=_tool_result_request(second_id, "second-result"),
                ),
            )
            first_completed, second_completed = await asyncio.gather(
                first_result.json(),
                second_result.json(),
            )

    assert first_id != second_id
    assert cross_conversation.status == 400
    assert first_id.startswith("toolu_codex_")
    assert second_id.startswith("toolu_codex_")
    assert agent_session.raw_call_ids == ["raw-collision", "raw-collision"]
    assert {result.content for result in agent_session.results.values()} == {
        "first-result",
        "second-result",
    }
    completed_text = {
        block["text"]
        for payload in (first_completed, second_completed)
        for block in payload["content"]
        if block["type"] == "text"
    }
    assert completed_text == {
        "completed:first-result",
        "completed:second-result",
    }


@pytest.mark.asyncio
async def test_duplicate_tool_result_request_is_claimed_once_without_new_turn() -> None:
    """A concurrent duplicate waits for the accepted request's answer.

    It used to lose the race with a 409; it now receives the same response,
    and the invariant this test exists for -- one turn reaches the model --
    is unchanged.
    """
    agent_session = _FakeAgentSession(use_tool=True)
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run"),
            )
            gateway_call_id = _tool_use_id(await first.json())
            continuation = _tool_result_request(gateway_call_id, "one result")

            responses = await asyncio.gather(
                client.post(
                    f"{gateway.base_url}/v1/messages",
                    headers=_headers(gateway),
                    json=continuation,
                ),
                client.post(
                    f"{gateway.base_url}/v1/messages",
                    headers=_headers(gateway),
                    json=continuation,
                ),
            )
            bodies = await asyncio.gather(*(response.read() for response in responses))

    assert [response.status for response in responses] == [200, 200]
    assert bodies[0] == bodies[1]
    assert len(agent_session.requests) == 1
    assert agent_session.tool_result == CodexDynamicToolResult(
        content="one result",
        success=True,
    )


@pytest.mark.asyncio
async def test_a_relaunched_attempt_starts_a_new_conversation() -> None:
    """What a building-mode relaunch sends after the model used some tools.

    The service interrupts the CLI and resumes the same session with the
    guide added, so the replayed request carries results the abandoned
    conversation already consumed, plus the continuation message -- which no
    claim fingerprint can match. Refusing it killed the whole turn and sent
    the refusal to the user as the reply (SECRT-3333).
    """
    agent_session = _FakeAgentSession(use_tool=True)
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run"),
            )
            abandoned_call_id = _tool_use_id(await first.json())
            answered = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_result_request(abandoned_call_id, "one result"),
            )
            assert answered.status == 200
            await answered.read()

            relaunch = _tool_result_request(abandoned_call_id, "one result")
            relaunch_messages = relaunch["messages"]
            assert isinstance(relaunch_messages, list)
            replayed_result = relaunch_messages[0]
            relaunch_messages.append(
                {"role": "user", "content": "Building mode is now active"}
            )
            # Every request carries the tool list, this one included: it is
            # the one that has to open a conversation of its own.
            relaunch["tools"] = _tool_request("run")["tools"]
            resumed = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=relaunch,
            )
            assert resumed.status == 200
            resumed_call_id = _tool_use_id(await resumed.json())

            # The resumed session replays the abandoned result alongside the
            # new one on every later round, so they must not refuse it either.
            continuation = _tool_result_request(resumed_call_id, "second result")
            continuation_messages = continuation["messages"]
            assert isinstance(continuation_messages, list)
            continuation_messages.insert(0, replayed_result)
            continued = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            assert continued.status == 200
            await continued.read()

    assert resumed_call_id != abandoned_call_id
    assert len(agent_session.requests) == 2
    assert "Building mode is now active" in agent_session.requests[1].prompt
    assert agent_session.tool_result == CodexDynamicToolResult(
        content="second result",
        success=True,
    )


@pytest.mark.asyncio
async def test_a_resent_relaunch_is_replayed_without_a_second_invocation() -> None:
    """A relaunch is resent verbatim like any other request, and costs quota.

    Nothing claimable is left behind a relaunch, so its fingerprint is the
    only thing that can answer its own resend: unregistered, every CLI retry
    opens another Codex invocation and leaves it waiting on tools.
    """
    agent_session = _FakeAgentSession(use_tool=True)
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run"),
            )
            abandoned_call_id = _tool_use_id(await first.json())
            answered = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_result_request(abandoned_call_id, "one result"),
            )
            assert answered.status == 200
            await answered.read()

            relaunch = _tool_result_request(abandoned_call_id, "one result")
            relaunch_messages = relaunch["messages"]
            assert isinstance(relaunch_messages, list)
            relaunch_messages.append(
                {"role": "user", "content": "Building mode is now active"}
            )
            relaunch["tools"] = _tool_request("run")["tools"]
            resumed = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=relaunch,
            )
            assert resumed.status == 200
            resumed_body = await resumed.json()

            # What the CLI sends when it times out or disconnects waiting on
            # the relaunch: the same bytes again.
            resent = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=relaunch,
            )
            assert resent.status == 200
            resent_body = await resent.json()

    assert resent_body == resumed_body
    assert gateway.last_refusal is None
    assert len(agent_session.requests) == 2


@pytest.mark.asyncio
async def test_a_retry_after_a_failed_relaunch_opens_a_new_attempt() -> None:
    """A relaunch that dies leaves nothing to replay, so its retry must run.

    Holding the fingerprint past a failure would answer the CLI's retry with
    409 "already accepted" -- the refusal that killed the turn in SECRT-3333,
    reintroduced one layer down.
    """
    agent_session = _FailingOnTheRelaunchSession()
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run"),
            )
            abandoned_call_id = _tool_use_id(await first.json())
            answered = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_result_request(abandoned_call_id, "one result"),
            )
            assert answered.status == 200
            await answered.read()

            relaunch = _tool_result_request(abandoned_call_id, "one result")
            relaunch_messages = relaunch["messages"]
            assert isinstance(relaunch_messages, list)
            relaunch_messages.append(
                {"role": "user", "content": "Building mode is now active"}
            )
            relaunch["tools"] = _tool_request("run")["tools"]
            failed = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=relaunch,
            )
            assert failed.status >= 500
            await failed.read()

            retried = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=relaunch,
            )
            assert retried.status == 200
            recovered = await retried.json()

    assert recovered["content"][0]["text"] == "recovered"
    assert len(agent_session.requests) == 3


@pytest.mark.asyncio
async def test_two_results_for_one_call_are_refused_and_remembered() -> None:
    """The guard a relaunch must not cost: one call, one answer.

    ``last_refusal`` is how the service layer tells our own 4xx, which the
    CLI reports as an assistant-message error, from the model's answer.
    """
    agent_session = _FakeAgentSession(use_tool=True)
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        assert gateway.last_refusal is None
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run"),
            )
            gateway_call_id = _tool_use_id(await first.json())
            answered = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_result_request(gateway_call_id, "one result"),
            )
            assert answered.status == 200
            await answered.read()

            conflicting = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_result_request(gateway_call_id, "another result"),
            )
            refused = await conflicting.json()

    assert conflicting.status == 409
    assert refused["error"]["message"].startswith("Conflicting result for tool_use_id")
    assert gateway.last_refusal == refused["error"]["message"]
    assert len(agent_session.requests) == 1


@pytest.mark.asyncio
async def test_closing_while_a_tool_call_is_unanswered_cancels_the_codex_turn() -> None:
    """Codex has no round cap of its own, so this is what ends a long turn.

    When the CLI reaches ``CHAT_AGENT_MAX_TURNS`` it stops answering tool
    calls and the service closes the gateway; the Codex loop must stop too.
    """
    agent_session = _FakeAgentSession(use_tool=True)
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            response = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run", stream=True),
            )
            _streamed_tool_use_id(_events(await response.text()))

    assert agent_session.cancelled.is_set()
    assert agent_session.tool_result is None


@pytest.mark.asyncio
async def test_rejects_missing_gateway_capability() -> None:
    transport = _FakeTransport(_FakeAgentSession())
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-luna",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            response = await client.post(
                f"{gateway.base_url}/v1/messages",
                json={"messages": [{"role": "user", "content": "hello"}]},
            )
            payload = await response.json()
        assert response.status == 401
        assert payload["error"]["type"] == "authentication_error"


def test_serialize_messages_keeps_inline_system_turns() -> None:
    serialized = _serialize_messages(
        [
            {"role": "user", "content": "hello"},
            {
                "role": "system",
                "content": "<system-reminder>stay on task</system-reminder>",
            },
            {"role": "assistant", "content": "sure"},
        ]
    )
    transcript = json.loads(serialized[serialized.index("[") :])

    assert [message["role"] for message in transcript] == [
        "user",
        "system",
        "assistant",
    ]
    assert transcript[1]["content"] == "<system-reminder>stay on task</system-reminder>"


def test_serialize_messages_rejects_unknown_roles() -> None:
    with pytest.raises(ValueError):
        _serialize_messages([{"role": "tool", "content": "result"}])


@pytest.mark.asyncio
async def test_identical_tool_result_retry_replays_the_streamed_response() -> None:
    agent_session = _FakeAgentSession(use_tool=True)
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run", stream=True),
            )
            gateway_call_id = _streamed_tool_use_id(_events(await first.text()))
            continuation = _tool_result_request(
                gateway_call_id,
                "one result",
                stream=True,
            )
            accepted = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            accepted_body = await accepted.read()
            retried = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            retried_body = await retried.read()

    assert accepted.status == 200
    assert retried.status == 200
    assert retried_body == accepted_body
    assert retried.headers["Content-Type"] == accepted.headers["Content-Type"]
    assert len(agent_session.requests) == 1


class _TextThenSignedOutSession(_FakeAgentSession):
    """A tool call, then some text, then ChatGPT refusing an expired login."""

    def __init__(self) -> None:
        super().__init__(use_tool=True)

    async def invoke(
        self,
        request,
        dynamic_tools,
        tool_handler,
        event_handler=None,
    ) -> CodexInvocationResult:
        self.requests.append(request)
        self.tools.append(dynamic_tools)
        self.tool_result = await tool_handler(
            CodexDynamicToolCall(
                thread_id="thread-1",
                turn_id="turn-1",
                call_id="call-1",
                tool=dynamic_tools[0].name,
                arguments={"query": "status"},
            )
        )
        if event_handler is not None:
            await event_handler(CodexStreamEvent(type="text_delta", delta="partial"))
        refused = httpx.Request("POST", "https://chatgpt.test/responses")
        raise AuthenticationError(
            "Error code: 401",
            response=httpx.Response(401, request=refused),
            body=None,
        )


@pytest.mark.asyncio
async def test_a_replayed_error_stream_keeps_the_failure_it_named() -> None:
    # The CLI resends a tool-result request it gave up waiting on, and gets
    # the cached answer. That answer failed after some text, so the turn must
    # still stop on the failure it named, not on nothing.
    agent_session = _TextThenSignedOutSession()
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run", stream=True),
            )
            gateway_call_id = _streamed_tool_use_id(_events(await first.text()))
            continuation = _tool_result_request(
                gateway_call_id,
                "one result",
                stream=True,
            )
            accepted = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            accepted_body = await accepted.read()
            named = gateway.last_failure
            retried = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            retried_body = await retried.read()
            replayed = gateway.last_failure

    assert named is not None
    assert named.kind is ProviderFailureKind.AUTH_EXPIRED
    assert retried_body == accepted_body
    assert b"partial" in retried_body
    assert replayed is not None
    assert replayed.kind is ProviderFailureKind.AUTH_EXPIRED
    assert len(agent_session.requests) == 1


@pytest.mark.asyncio
async def test_identical_tool_result_retry_replays_the_json_response() -> None:
    agent_session = _FakeAgentSession(use_tool=True)
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run"),
            )
            gateway_call_id = _tool_use_id(await first.json())
            continuation = _tool_result_request(gateway_call_id, "one result")
            accepted = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            accepted_body = await accepted.read()
            retried = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            retried_body = await retried.read()

    assert accepted.status == 200
    assert retried.status == 200
    assert retried_body == accepted_body
    assert json.loads(retried_body)["id"] == json.loads(accepted_body)["id"]
    assert len(agent_session.requests) == 1


@pytest.mark.asyncio
async def test_evicted_replay_falls_back_to_the_duplicate_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codex_compat_gateway, "_MAX_REPLAY_ENTRIES", 0)
    agent_session = _FakeAgentSession(use_tool=True)
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run"),
            )
            gateway_call_id = _tool_use_id(await first.json())
            continuation = _tool_result_request(gateway_call_id, "one result")
            accepted = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            await accepted.read()
            retried = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            retried_payload = await retried.json()

    assert accepted.status == 200
    assert retried.status == 409
    assert retried_payload["error"]["message"] == (
        "This tool-result request was already accepted"
    )


@pytest.mark.asyncio
async def test_replay_entries_are_per_conversation_and_expire() -> None:
    # A same-fingerprint request cannot cross conversations over HTTP -- the
    # fingerprint covers the gateway tool_use ids, which are unique per
    # conversation -- so the scoping is asserted on the store itself.
    gateway = CodexAnthropicGateway(
        agent_session=_FakeAgentSession(),
        model="gpt-5.6-terra",
    )
    mine = codex_compat_gateway._Conversation(id="mine")
    theirs = codex_compat_gateway._Conversation(id="theirs")
    replay = codex_compat_gateway._Replay(
        status=200,
        headers={"Content-Type": "application/json"},
        body=b"{}",
        streamed=False,
        expires_at=asyncio.get_running_loop().time() + 60,
    )
    gateway._record_replay(mine, "fingerprint", replay)

    assert gateway._take_replay(mine, "fingerprint", streamed=False) is replay
    assert gateway._take_replay(theirs, "fingerprint", streamed=False) is None
    assert gateway._take_replay(mine, "fingerprint", streamed=True) is None

    expired = replay.model_copy(
        update={"expires_at": asyncio.get_running_loop().time() - 1}
    )
    gateway._record_replay(mine, "fingerprint", expired)
    assert gateway._take_replay(mine, "fingerprint", streamed=False) is None
    assert "fingerprint" not in mine.replays


@pytest.mark.asyncio
async def test_retry_with_a_changed_system_prompt_still_replays() -> None:
    # The continuation applies neither `system` nor `tools`, so a recomposed
    # system prompt is the same tool-result submission and must still replay.
    agent_session = _FakeAgentSession(use_tool=True)
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run"),
            )
            gateway_call_id = _tool_use_id(await first.json())
            continuation = _tool_result_request(gateway_call_id, "one result")
            accepted = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            accepted_body = await accepted.read()
            retried = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json={**continuation, "system": "recomposed for the retry"},
            )
            retried_body = await retried.read()

    assert accepted.status == 200
    assert retried.status == 200
    assert retried_body == accepted_body
    assert len(agent_session.requests) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "shape, expected",
    [
        (
            "system-message",
            CodexDynamicToolResult(content="one result", followup=_USER_FOLLOW_UP),
        ),
        (
            "system-message-blocks",
            CodexDynamicToolResult(content="one result", followup=_USER_FOLLOW_UP),
        ),
        (
            "beside-result",
            CodexDynamicToolResult(content="one result", followup=_USER_FOLLOW_UP),
        ),
        # The result is forwarded whole, so Codex reads the message in the
        # tool's output and a follow-up would say it twice.
        (
            "inside-result",
            CodexDynamicToolResult(
                content=f"one result\n<system-reminder>\n{_HOOK_CONTEXT}\n"
                "</system-reminder>"
            ),
        ),
    ],
)
async def test_only_the_users_queued_messages_reach_codex_as_a_followup(
    shape: str,
    expected: CodexDynamicToolResult,
) -> None:
    """A message the user sends mid-turn rides in with a tool result.

    The PostToolUse hook drains it from the queue, so if the gateway drops it
    here it is gone. It reaches Codex as its own follow-up, wrapper and all,
    without the hook's label or the CLI's token count around it.
    """
    agent_session = _FakeAgentSession(use_tool=True)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=_FakeTransport(agent_session),
    ) as gateway:
        async with ClientSession() as client:
            continuation = await _answer_first_tool_call(client, gateway, shape)
            continued = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            await continued.read()

    assert continued.status == 200
    assert agent_session.tool_result == expected


@pytest.mark.asyncio
async def test_a_round_with_only_the_clis_own_note_forwards_nothing() -> None:
    """The CLI adds a token count after every tool round. It is not the user."""
    agent_session = _FakeAgentSession(use_tool=True)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=_FakeTransport(agent_session),
    ) as gateway:
        async with ClientSession() as client:
            continuation = await _answer_first_tool_call(
                client, gateway, "system-message", _TOTAL_TOKENS
            )
            continued = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            await continued.read()

    assert continued.status == 200
    assert agent_session.tool_result == CodexDynamicToolResult(content="one result")


@pytest.mark.asyncio
async def test_a_retried_followup_request_replays_and_reaches_codex_once() -> None:
    agent_session = _FakeAgentSession(use_tool=True)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=_FakeTransport(agent_session),
    ) as gateway:
        async with ClientSession() as client:
            continuation = await _answer_first_tool_call(
                client, gateway, "system-message"
            )
            accepted = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            accepted_body = await accepted.read()
            retried = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            retried_body = await retried.read()

    assert [accepted.status, retried.status] == [200, 200]
    assert retried_body == accepted_body
    assert len(agent_session.requests) == 1
    assert agent_session.tool_result is not None
    assert agent_session.tool_result.followup == _USER_FOLLOW_UP


@pytest.mark.asyncio
async def test_the_round_after_a_followup_is_not_a_conflict() -> None:
    """The follow-up stays in the history; the stored result must still match.

    Every request re-checks earlier tool results against what was claimed, so
    the claimed result has to stay exactly what the CLI sent as the result.
    """
    agent_session = _TwoRoundSession()
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            start = _tool_request("run", stream=True)
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=start,
            )
            first_id = _streamed_tool_use_id(_events(await first.text()))
            history = [
                {"role": "user", "content": "run"},
                _tool_use_message(first_id),
                _tool_result_message(first_id, "first result"),
                {"role": "system", "content": _HOOK_CONTEXT},
            ]
            second = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json={**start, "messages": history},
            )
            second_id = _streamed_tool_use_id(_events(await second.text()))
            third = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json={
                    **start,
                    "messages": [
                        *history,
                        _tool_use_message(second_id),
                        _tool_result_message(second_id, "second result"),
                        {"role": "system", "content": _TOTAL_TOKENS},
                    ],
                },
            )
            third_events = _events(await third.text())

    assert [first.status, second.status, third.status] == [200, 200, 200]
    assert any(
        event.get("delta") == {"type": "text_delta", "text": "done"}
        for event in third_events
    )
    assert agent_session.tool_results == [
        CodexDynamicToolResult(content="first result", followup=_USER_FOLLOW_UP),
        CodexDynamicToolResult(content="second result"),
    ]


def test_a_message_quoting_the_closing_tag_is_not_cut_short() -> None:
    block = format_pending_as_followup(
        [PendingMessage(content="why is </user_follow_up> in my logs?")]
    )
    messages = [
        _tool_result_message("toolu_codex_1", "one result"),
        {
            "role": "system",
            "content": f"PostToolUse:x hook additional context: {block}\n\n"
            f"{_TOTAL_TOKENS}",
        },
    ]

    followup = codex_compat_gateway._followup_after_results(messages, ["toolu_codex_1"])

    assert followup == block


def test_a_message_quoting_the_opening_tag_reaches_codex_whole() -> None:
    block = format_pending_as_followup(
        [PendingMessage(content="Stop! do NOT drop the <user_follow_up> table")]
    )
    messages = [
        _tool_result_message("toolu_codex_1", "one result"),
        {
            "role": "system",
            "content": f"PostToolUse:x hook additional context: {block}\n\n"
            f"{_TOTAL_TOKENS}",
        },
    ]

    followup = codex_compat_gateway._followup_after_results(messages, ["toolu_codex_1"])

    assert followup == block
    assert "Stop! do NOT drop the" in followup


def test_two_blocks_reach_codex_without_the_cli_text_between_them() -> None:
    first = format_pending_as_followup([PendingMessage(content="also check logs")])
    second = format_pending_as_followup([PendingMessage(content="and the config")])
    messages = [
        _tool_result_message("toolu_codex_1", "one result"),
        {
            "role": "system",
            "content": f"PostToolUse:x hook additional context: {first}\n\n"
            f"{_TOTAL_TOKENS}\n\nPostToolUse:y hook additional context: {second}",
        },
    ]

    followup = codex_compat_gateway._followup_after_results(messages, ["toolu_codex_1"])

    assert followup == f"{first}\n\n{second}"


_REPORT = PendingMessage(
    content=report_block("Bit finished: the PR is open."),
    report=PendingReport(from_session_id="s", from_name="Bit", title="Bit finished"),
)


@pytest.mark.parametrize(
    "pending",
    [
        [
            PendingMessage(content="also check logs"),
            _REPORT,
        ],
        [
            PendingMessage(
                content="why are <report_from_another_chat> and "
                "</report_from_another_chat> in my logs?"
            ),
            _REPORT,
        ],
    ],
    ids=["beside-the-users-words", "user-quotes-the-report-tags"],
)
def test_a_report_from_another_chat_reaches_codex_whole(
    pending: list[PendingMessage],
) -> None:
    block = format_pending_as_followup(pending)
    messages = [
        _tool_result_message("toolu_codex_1", "one result"),
        {
            "role": "system",
            "content": f"PostToolUse:x hook additional context: {block}\n\n"
            f"{_TOTAL_TOKENS}",
        },
    ]

    followup = codex_compat_gateway._followup_after_results(messages, ["toolu_codex_1"])

    assert followup == block
    assert "Bit finished: the PR is open." in followup


@pytest.mark.asyncio
async def test_recording_sink_drops_the_buffer_past_the_replay_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codex_compat_gateway, "_MAX_REPLAY_BYTES", 8)
    forwarded: list[bytes] = []

    class _Response:
        async def write(self, data: bytes) -> None:
            forwarded.append(data)

    sink = codex_compat_gateway._RecordingSink(cast(web.StreamResponse, _Response()))
    await sink.write(b"12345")

    assert sink.body == b"12345"

    await sink.write(b"67890")

    assert sink.body is None
    assert sink._chunks == []
    assert forwarded == [b"12345", b"67890"]


@pytest.mark.asyncio
async def test_a_stream_past_the_replay_cap_is_forwarded_whole_and_not_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(codex_compat_gateway, "_MAX_REPLAY_BYTES", 8)
    agent_session = _FakeAgentSession(use_tool=True)
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run", stream=True),
            )
            gateway_call_id = _streamed_tool_use_id(_events(await first.text()))
            continuation = _tool_result_request(
                gateway_call_id,
                "one result",
                stream=True,
            )
            accepted = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            accepted_events = _events(await accepted.text())
            retried = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            retried_payload = await retried.json()

    assert accepted.status == 200
    assert [event["type"] for event in accepted_events][-1] == "message_stop"
    assert retried.status == 409
    assert retried_payload["error"]["message"] == (
        "This tool-result request was already accepted"
    )


def test_replay_cache_evicts_the_oldest_entry_first() -> None:
    gateway = CodexAnthropicGateway(
        agent_session=_FakeAgentSession(),
        model="gpt-5.6-terra",
    )
    conversation = codex_compat_gateway._Conversation(id="conversation")

    def _entry(body: bytes) -> codex_compat_gateway._Replay:
        return codex_compat_gateway._Replay(
            status=200,
            headers={},
            body=body,
            streamed=False,
            expires_at=float("inf"),
        )

    for index in range(codex_compat_gateway._MAX_REPLAY_ENTRIES + 2):
        gateway._record_replay(conversation, f"key-{index}", _entry(b"x"))

    assert len(conversation.replays) == codex_compat_gateway._MAX_REPLAY_ENTRIES
    assert "key-0" not in conversation.replays
    assert "key-1" not in conversation.replays
    assert f"key-{codex_compat_gateway._MAX_REPLAY_ENTRIES + 1}" in conversation.replays

    gateway._record_replay(
        conversation,
        "oversized",
        _entry(b"x" * (codex_compat_gateway._MAX_REPLAY_BYTES + 1)),
    )
    assert "oversized" not in conversation.replays


class _SlowAfterToolSession(_FakeAgentSession):
    """Answers the tool result only once ``release`` is set, like a huge turn.

    With ``early_delta``, that text is streamed before the wait, so the
    response is already open when the client goes away.
    """

    def __init__(self, early_delta: str | None = None) -> None:
        super().__init__(use_tool=True)
        self.release = asyncio.Event()
        self.early_delta = early_delta

    async def invoke(
        self,
        request,
        dynamic_tools,
        tool_handler,
        event_handler=None,
    ) -> CodexInvocationResult:
        self.requests.append(request)
        try:
            self.tool_result = await tool_handler(
                CodexDynamicToolCall(
                    thread_id="thread-1",
                    turn_id="turn-1",
                    call_id="call-1",
                    tool=dynamic_tools[0].name,
                    arguments={"query": "status"},
                )
            )
            assert event_handler is not None
            if self.early_delta is not None:
                await event_handler(
                    CodexStreamEvent(type="text_delta", delta=self.early_delta)
                )
            await self.release.wait()
            await event_handler(CodexStreamEvent(type="text_delta", delta="done"))
            return _result("done")
        except asyncio.CancelledError:
            self.cancelled.set()
            raise


@pytest.mark.asyncio
async def test_retry_after_the_client_timed_out_replays_the_streamed_answer() -> None:
    """SECRT-2673 / AUTOGPT-SERVER-875, still live on prod after #14760.

    The CLI gives up on a slow tool-result request and resends it verbatim.
    The original's answer then lands on a closed socket; it must still be kept
    for the resend, not dropped with the model call cancelled, which left the
    resend a 409 "already accepted".
    """
    agent_session = _SlowAfterToolSession()
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run", stream=True),
            )
            gateway_call_id = _streamed_tool_use_id(_events(await first.text()))
        continuation = _tool_result_request(gateway_call_id, "one result", stream=True)

        async with ClientSession() as impatient:
            with pytest.raises(asyncio.TimeoutError):
                await impatient.post(
                    f"{gateway.base_url}/v1/messages",
                    headers=_headers(gateway),
                    json=continuation,
                    timeout=ClientTimeout(total=0.2),
                )

        async with ClientSession() as client:
            retry = asyncio.create_task(
                client.post(
                    f"{gateway.base_url}/v1/messages",
                    headers=_headers(gateway),
                    json=continuation,
                )
            )
            await asyncio.sleep(0.1)
            agent_session.release.set()
            retried = await retry
            retried_body = await retried.text()

    assert retried.status == 200, retried_body
    retried_events = _events(retried_body)
    assert [event["type"] for event in retried_events][-1] == "message_stop"
    assert any(
        cast(dict[str, object], event.get("delta", {})).get("text") == "done"
        for event in retried_events
    )
    assert not agent_session.cancelled.is_set()
    assert len(agent_session.requests) == 1


@pytest.mark.asyncio
async def test_retry_after_a_mid_stream_disconnect_replays_the_answer() -> None:
    """The same resend, but the client leaves after the stream has begun.

    The answer's later writes then land on a closed socket. They must not end
    the handler: the model call has to finish and the whole answer has to be
    kept for the resend.
    """
    agent_session = _SlowAfterToolSession(early_delta="partial ")
    transport = _FakeTransport(agent_session)
    async with CodexAnthropicGateway(
        credential_lease=_lease(),
        model="gpt-5.6-terra",
        transport=transport,
    ) as gateway:
        async with ClientSession() as client:
            first = await client.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=_tool_request("run", stream=True),
            )
            gateway_call_id = _streamed_tool_use_id(_events(await first.text()))
        continuation = _tool_result_request(gateway_call_id, "one result", stream=True)

        async with ClientSession() as leaving:
            started = await leaving.post(
                f"{gateway.base_url}/v1/messages",
                headers=_headers(gateway),
                json=continuation,
            )
            assert started.status == 200
            opening = await started.content.readuntil(b"\n\n")
            assert b"message_start" in opening
            started.close()
        await asyncio.sleep(0.1)

        async with ClientSession() as client:
            retry = asyncio.create_task(
                client.post(
                    f"{gateway.base_url}/v1/messages",
                    headers=_headers(gateway),
                    json=continuation,
                )
            )
            await asyncio.sleep(0.1)
            agent_session.release.set()
            retried = await retry
            retried_body = await retried.text()

    assert retried.status == 200, retried_body
    retried_events = _events(retried_body)
    assert [event["type"] for event in retried_events][-1] == "message_stop"
    texts = [
        cast(dict[str, object], event.get("delta", {})).get("text")
        for event in retried_events
    ]
    assert "partial " in texts
    assert "done" in texts
    assert not agent_session.cancelled.is_set()
    assert len(agent_session.requests) == 1


class _ClosingResponse:
    """A response whose client is gone by the time the stream ends."""

    def __init__(self) -> None:
        self.written: list[bytes] = []

    async def write(self, data: bytes) -> None:
        self.written.append(data)

    async def write_eof(self) -> None:
        raise ConnectionResetError("Cannot write to closing transport")


@pytest.mark.asyncio
async def test_recording_keeps_the_answer_when_the_client_leaves_before_eof() -> None:
    response = _ClosingResponse()
    sink = codex_compat_gateway._RecordingSink(cast(web.StreamResponse, response))

    await sink.write(b"event: message_stop\n\n")
    await sink.write_eof()

    assert response.written == [b"event: message_stop\n\n"]
    assert sink.body == b"event: message_stop\n\n"
