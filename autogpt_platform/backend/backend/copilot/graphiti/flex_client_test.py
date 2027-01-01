"""FlexOpenAIClient injects service_tier=flex on every underlying call."""

from unittest.mock import AsyncMock, patch

import pytest
from graphiti_core.llm_client import LLMConfig
from pydantic import BaseModel

from backend.copilot.graphiti.flex_client import FlexOpenAIClient


class _DummyResponseModel(BaseModel):
    answer: str


def _make_client_with_stub_openai() -> tuple[FlexOpenAIClient, AsyncMock, AsyncMock]:
    """Build a FlexOpenAIClient with its OpenAI client SDK swapped for mocks."""
    config = LLMConfig(api_key="test-key", model="gpt-4.1-mini")
    client = FlexOpenAIClient(config=config)

    create_mock = AsyncMock(return_value=object())
    chat_create_mock = AsyncMock(return_value=object())

    client.client.responses.create = create_mock  # type: ignore[assignment]
    client.client.chat.completions.create = chat_create_mock  # type: ignore[assignment]

    return client, create_mock, chat_create_mock


@pytest.mark.asyncio
async def test_structured_completion_sends_service_tier_in_extra_body():
    client, create_mock, _ = _make_client_with_stub_openai()

    with patch("openai.lib._parsing._responses.parse_response", return_value=object()):
        await client._create_structured_completion(
            model="gpt-4.1-mini",
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.0,
            max_tokens=128,
            response_model=_DummyResponseModel,
        )

    create_mock.assert_awaited_once()
    kwargs = create_mock.await_args.kwargs
    assert kwargs["extra_body"] == {"service_tier": "flex"}
    schema = kwargs["text"]["format"]
    assert schema["name"] == "_DummyResponseModel"
    assert schema["schema"]["properties"]["answer"]["type"] == "string"
    assert schema["schema"]["required"] == ["answer"]


@pytest.mark.asyncio
async def test_completion_sends_service_tier_in_extra_body():
    client, _, chat_create_mock = _make_client_with_stub_openai()

    await client._create_completion(
        model="gpt-4.1-mini",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.0,
        max_tokens=128,
    )

    chat_create_mock.assert_awaited_once()
    kwargs = chat_create_mock.await_args.kwargs
    assert kwargs["extra_body"] == {"service_tier": "flex"}
    assert kwargs["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model", ["gpt-5-thinking", "gpt-6.1-terra", "openai/gpt-6.2-sol"]
)
async def test_reasoning_model_skips_temperature_keeps_flex(model: str):
    """The gpt-5 and gpt-6 families don't accept temperature, but still get
    the flex tag."""
    client, create_mock, chat_create_mock = _make_client_with_stub_openai()

    with patch("openai.lib._parsing._responses.parse_response", return_value=object()):
        await client._create_structured_completion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.5,
            max_tokens=128,
            response_model=_DummyResponseModel,
            reasoning="medium",
            verbosity="low",
        )

    create_kwargs = create_mock.await_args.kwargs
    assert "temperature" not in create_kwargs
    assert create_kwargs["reasoning"] == {"effort": "medium"}
    assert create_kwargs["text"]["verbosity"] == "low"
    assert create_kwargs["extra_body"] == {"service_tier": "flex"}

    await client._create_completion(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.5,
        max_tokens=128,
    )
    chat_kwargs = chat_create_mock.await_args.kwargs
    assert "temperature" not in chat_kwargs
    assert chat_kwargs["extra_body"] == {"service_tier": "flex"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model, effort",
    [
        ("gpt-6.1-terra", "none"),
        ("openai/gpt-6.2-sol", "low"),
        ("gpt-5-thinking", "minimal"),
    ],
)
async def test_graphiti_default_reasoning_is_sent_as_a_real_effort(
    model: str, effort: str
):
    """graphiti-core's default reasoning, "auto", is a sentinel the API
    refuses: the request carries the model's least effort instead."""
    client, create_mock, _ = _make_client_with_stub_openai()

    with patch("openai.lib._parsing._responses.parse_response", return_value=object()):
        await client._create_structured_completion(
            model=model,
            messages=[{"role": "user", "content": "hi"}],
            temperature=0.5,
            max_tokens=128,
            response_model=_DummyResponseModel,
            reasoning="auto",
        )

    assert create_mock.await_args.kwargs["reasoning"] == {"effort": effort}
