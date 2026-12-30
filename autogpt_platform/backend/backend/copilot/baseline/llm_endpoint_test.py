"""The baseline engine on a chat's operator-registered LLM endpoint."""

from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from openai import APIConnectionError, APIStatusError
from pydantic import SecretStr

from backend.copilot.baseline import stream_chat_completion_baseline
from backend.copilot.baseline.service import (
    _baseline_llm_caller,
    _BaselineStreamState,
    _humanize_baseline_error,
)
from backend.copilot.llm_endpoints import LlmEndpoint
from backend.copilot.model import ChatSession
from backend.copilot.response_model import StreamError

ENDPOINT = LlmEndpoint(
    id="ollama",
    name="Ollama",
    base_url="http://localhost:11434/v1",
    models=("llama3.1", "qwen3"),
)


def _stream_mock():
    stream = MagicMock()
    stream.close = AsyncMock()

    async def aiter():
        return
        yield  # pragma: no cover

    stream.__aiter__ = lambda self: aiter()
    return stream


@pytest.mark.asyncio
async def test_caller_uses_the_endpoint_client_and_plain_request():
    endpoint_client = MagicMock()
    endpoint_client.chat.completions.create = AsyncMock(return_value=_stream_mock())
    main_client = MagicMock()
    main_client.chat.completions.create = AsyncMock(return_value=_stream_mock())
    state = _BaselineStreamState(model="qwen3", endpoint_client=endpoint_client)

    with patch(
        "backend.copilot.baseline.service._get_main_client", return_value=main_client
    ):
        await _baseline_llm_caller(
            messages=[{"role": "user", "content": "hi"}], tools=[], state=state
        )

    main_client.chat.completions.create.assert_not_called()
    endpoint_client.chat.completions.create.assert_awaited_once()
    kwargs = endpoint_client.chat.completions.create.await_args.kwargs
    assert kwargs["model"] == "qwen3"
    # No OpenRouter or Anthropic request extras go to a self-hosted server.
    assert not kwargs.get("extra_body")
    assert not kwargs.get("extra_headers")


@pytest.mark.asyncio
async def test_a_claude_named_endpoint_model_gets_no_anthropic_cache_markers():
    endpoint_client = MagicMock()
    endpoint_client.chat.completions.create = AsyncMock(return_value=_stream_mock())
    state = _BaselineStreamState(
        model="anthropic/claude-sonnet-4-6", endpoint_client=endpoint_client
    )

    await _baseline_llm_caller(
        messages=[
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "hi"},
        ],
        tools=[],
        state=state,
    )

    kwargs = endpoint_client.chat.completions.create.await_args.kwargs
    assert not kwargs.get("extra_headers")
    assert "cache_control" not in str(kwargs["messages"])


@pytest.mark.asyncio
async def test_a_removed_endpoint_stops_the_turn_instead_of_falling_back():
    session = ChatSession.new("user-1", dry_run=False, session_id="session-1")
    session.metadata.llm_endpoint_id = "gone"
    session.metadata.llm_endpoint_model = "llama3.1"

    with patch("backend.copilot.llm_endpoints._registered", return_value=[]):
        events = [
            e
            async for e in stream_chat_completion_baseline(
                "session-1", "hello", user_id="user-1", session=session
            )
        ]

    assert len(events) == 1
    assert isinstance(events[0], StreamError)
    assert events[0].code == "llm_endpoint_unavailable"


@pytest.mark.asyncio
async def test_a_model_the_operator_dropped_stops_the_turn():
    session = ChatSession.new("user-1", dry_run=False, session_id="session-1")
    session.metadata.llm_endpoint_id = "ollama"
    session.metadata.llm_endpoint_model = "removed-model"

    with patch("backend.copilot.llm_endpoints._registered", return_value=[ENDPOINT]):
        events = [
            e
            async for e in stream_chat_completion_baseline(
                "session-1", "hello", user_id="user-1", session=session
            )
        ]

    assert [type(e) for e in events] == [StreamError]
    assert events[0].code == "llm_endpoint_unavailable"


def test_connection_error_names_the_endpoint_not_the_global_url():
    error = APIConnectionError(request=MagicMock())
    message = _humanize_baseline_error(error, ENDPOINT)
    assert "Ollama" in message
    assert "localhost" not in message


@pytest.mark.parametrize("status", [401, 500])
def test_an_endpoint_refusal_never_shows_its_key(status):
    endpoint = ENDPOINT.model_copy(update={"api_key": SecretStr("sk-SECRETKEY1234")})
    response = httpx.Response(status, request=httpx.Request("POST", "http://h/v1"))
    error = APIStatusError("bad key sk-SECRETKEY1234", response=response, body=None)

    message = _humanize_baseline_error(error, endpoint)

    assert "sk-SECRETKEY1234" not in message
    assert endpoint.name in message and str(status) in message
