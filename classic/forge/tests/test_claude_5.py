"""Claude 5 models decide how much to think, and reject some settings of older ones."""

import json
from typing import Any

import httpx
import pytest
from anthropic import AsyncAnthropic

from forge.content_processing.text import summarize_text
from forge.llm.providers.anthropic import (
    ANTHROPIC_CHAT_MODELS,
    AnthropicModelName,
    AnthropicProvider,
)
from forge.llm.providers.multi import MultiProvider
from forge.llm.providers.schema import (
    AssistantChatMessage,
    ChatMessage,
    CompletionModelFunction,
)
from forge.utils.exceptions import InvalidAgentResponseError

SONNET = AnthropicModelName.CLAUDE5_6_SONNET_v1
HAIKU_4_5 = AnthropicModelName.CLAUDE4_5_HAIKU_v1
FINISH = CompletionModelFunction(name="finish", description="Finish", parameters={})

THINKING = {"type": "thinking", "thinking": "", "signature": "c2lnbmF0dXJl"}
TOOL_USE = {"type": "tool_use", "id": "toolu_1", "name": "finish", "input": {}}


def text(content: str) -> dict[str, Any]:
    return {"type": "text", "text": content}


class FakeAPI:
    """Answers with the given content blocks and keeps the requests"""

    def __init__(self) -> None:
        self.replies: list[list[dict[str, Any]]] = [[text("Hi")]]
        self.stop_reason = "end_turn"
        self.stop_details: dict[str, str] | None = None
        self.requests: list[dict[str, Any]] = []

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": self.requests[-1]["model"],
                "content": self.replies.pop(0),
                "stop_reason": self.stop_reason,
                "stop_sequence": None,
                "stop_details": self.stop_details,
                "usage": {"input_tokens": 1_000_000, "output_tokens": 100_000},
            },
        )


@pytest.fixture
def api() -> FakeAPI:
    return FakeAPI()


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch, api: FakeAPI) -> AnthropicProvider:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    provider = AnthropicProvider()
    transport = httpx.MockTransport(api.answer)
    provider._client = AsyncAnthropic(
        api_key="test", http_client=httpx.AsyncClient(transport=transport)
    )
    return provider


async def test_claude_5_gets_only_settings_it_accepts(
    provider: AnthropicProvider, api: FakeAPI
) -> None:
    api.replies = [[THINKING, text("Done."), TOOL_USE]]

    result = await provider.create_chat_completion(
        [ChatMessage.system("Be brief."), ChatMessage.user("Hello")],
        SONNET,
        functions=[FINISH],
        max_output_tokens=500,
        prefill_response="{",
        temperature=0.5,
        thinking_budget_tokens=10_000,
        reasoning_effort="high",
    )

    assert api.requests == [
        {
            "model": "claude-sonnet-5-6",
            "system": "Be brief.",
            "messages": [{"role": "user", "content": "Hello"}],
            "tools": [
                {
                    "name": "finish",
                    "description": "Finish",
                    "input_schema": {
                        "type": "object",
                        "properties": {},
                        "required": [],
                    },
                }
            ],
            "max_tokens": 12_500,
            "output_config": {"effort": "high"},
        }
    ]
    assert result.response.content == "Done."
    assert result.response.tool_calls
    assert result.response.tool_calls[0].function.name == "finish"
    # $2 for 1M tokens of input and $1 for 100K of output
    assert provider.get_incurred_cost() == pytest.approx(3)


async def test_older_models_keep_their_settings(
    provider: AnthropicProvider, api: FakeAPI
) -> None:
    result = await provider.create_chat_completion(
        [ChatMessage.user("Hello")],
        HAIKU_4_5,
        max_output_tokens=500,
        prefill_response="{",
        temperature=0.5,
        reasoning_effort="high",
    )

    assert api.requests == [
        {
            "model": "claude-haiku-4-5-20251001",
            "system": "",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "{"},
            ],
            "max_tokens": 500,
            "temperature": 0.5,
        }
    ]
    assert result.response.content == "{Hi"


@pytest.mark.parametrize(
    "first_reply, sent_back",
    [
        ([THINKING, text("Bad")], ["Bad"]),
        ([THINKING], []),
    ],
    ids=["text", "only thinking"],
)
async def test_thinking_is_left_out_when_an_answer_needs_correcting(
    provider: AnthropicProvider,
    api: FakeAPI,
    first_reply: list[dict[str, Any]],
    sent_back: list[str],
) -> None:
    api.replies = [first_reply, [THINKING, text("Good")]]

    def parse(message: AssistantChatMessage) -> str:
        if message.content != "Good":
            raise ValueError("Try again")
        return message.content

    result = await provider.create_chat_completion(
        [ChatMessage.user("Hello")], SONNET, completion_parser=parse
    )

    assert result.parsed_result == "Good"
    question, *answers, correction = api.requests[1]["messages"]
    assert question == {"role": "user", "content": "Hello"}
    assert [b["text"] for a in answers for b in a["content"]] == sent_back
    assert "ValueError: Try again" in correction["content"][0]["text"]


@pytest.mark.parametrize(
    "details, reason",
    [
        (None, "no reason given"),
        ({"category": "cyber", "explanation": "It is not safe."}, "It is not safe."),
    ],
)
async def test_a_refusal_is_reported(
    provider: AnthropicProvider,
    api: FakeAPI,
    details: dict[str, str] | None,
    reason: str,
) -> None:
    api.replies, api.stop_reason, api.stop_details = [[]], "refusal", details

    with pytest.raises(InvalidAgentResponseError, match=f"declined.*: {reason}"):
        await provider.create_chat_completion([ChatMessage.user("Hello")], SONNET)


async def test_text_over_the_token_limit_is_summarized_in_parts(
    monkeypatch: pytest.MonkeyPatch, provider: AnthropicProvider, api: FakeAPI
) -> None:
    haiku = AnthropicModelName.CLAUDE_HAIKU
    monkeypatch.setattr(ANTHROPIC_CHAT_MODELS[haiku], "max_tokens", 1_000)
    multi_provider = MultiProvider()
    monkeypatch.setattr(multi_provider, "get_model_provider", lambda _: provider)
    api.replies = [[text(reply)] for reply in ("One", "Two", "Three", "Everything")]

    summary, _ = await summarize_text(
        "This is a sentence. " * 150, multi_provider, haiku
    )

    assert summary == "Everything"
    *parts, last = [request["messages"][0]["content"] for request in api.requests]
    assert all(part.startswith('"""This is a sentence.') for part in parts)
    assert last == '"""One\n\nTwo\n\nThree"""'
