"""Claude 5 models decide how much to think, and reject some settings of older ones."""

import json
from typing import Any, AsyncIterator

import httpx
import pytest
from anthropic import AsyncAnthropic

from forge.components.action_history.model import EpisodicActionHistory
from forge.content_processing.text import summarize_text
from forge.llm.providers.anthropic import (
    ANTHROPIC_CHAT_MODELS,
    AnthropicModelName,
    AnthropicProvider,
)
from forge.llm.providers.multi import MultiProvider
from forge.llm.providers.schema import (
    AssistantChatMessage,
    AssistantFunctionCall,
    ChatMessage,
    CompletionModelFunction,
)
from forge.models.action import ActionProposal, ActionSuccessResult
from forge.utils.exceptions import InvalidAgentResponseError

SONNET = AnthropicModelName.CLAUDE5_6_SONNET_v1
SONNET_4_6 = AnthropicModelName.CLAUDE4_6_SONNET_v1
HAIKU_4_5 = AnthropicModelName.CLAUDE4_5_HAIKU_v1
FINISH = CompletionModelFunction(name="finish", description="Finish", parameters={})

CACHED = {"cache_control": {"type": "ephemeral"}}
THINKING = {"type": "thinking", "thinking": "", "signature": "c2lnbmF0dXJl"}
TOOL_USE = {"type": "tool_use", "id": "toolu_1", "name": "finish", "input": {}}


def text(content: str) -> dict[str, Any]:
    return {"type": "text", "text": content}


class FakeAPI:
    """Answers with the given content blocks and keeps the requests"""

    def __init__(self) -> None:
        self.replies: list[list[dict[str, Any]]] = [[text("Hi")]]
        self.cut_off = 0
        """How many replies are cut off at the end"""
        self.declines: str | None = None
        """Text it declines to answer to"""
        self.stop_details: dict[str, str] | None = None
        self.usage = {"input_tokens": 1_000_000, "output_tokens": 100_000}
        self.requests: list[dict[str, Any]] = []

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        declined = self.declines and self.declines in request.content.decode()
        self.cut_off -= 1
        return httpx.Response(
            200,
            json={
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": self.requests[-1]["model"],
                "content": [] if declined else self.replies.pop(0),
                "stop_reason": (
                    "refusal"
                    if declined
                    else "max_tokens" if self.cut_off >= 0 else "end_turn"
                ),
                "stop_sequence": None,
                "stop_details": self.stop_details,
                "usage": self.usage,
            },
        )


@pytest.fixture
def api() -> FakeAPI:
    return FakeAPI()


@pytest.fixture
async def provider(
    monkeypatch: pytest.MonkeyPatch, api: FakeAPI
) -> AsyncIterator[AnthropicProvider]:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    provider = AnthropicProvider()
    await provider._client.close()
    transport = httpx.MockTransport(api.answer)
    async with AsyncAnthropic(
        api_key="test", http_client=httpx.AsyncClient(transport=transport)
    ) as provider._client:
        yield provider


@pytest.fixture
def multi_provider(
    monkeypatch: pytest.MonkeyPatch, provider: AnthropicProvider
) -> MultiProvider:
    multi_provider = MultiProvider()
    monkeypatch.setattr(multi_provider, "get_model_provider", lambda _: provider)
    return multi_provider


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
            "system": [{"type": "text", "text": "Be brief.", **CACHED}],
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
                    **CACHED,
                }
            ],
            "max_tokens": 16_500,
            "thinking": {"type": "adaptive", "display": "summarized"},
            "output_config": {"effort": "high"},
        }
    ]
    assert result.response.content == "Done."
    assert result.response.tool_calls
    assert result.response.tool_calls[0].function.name == "finish"
    # $2 for 1M tokens of input and $1 for 100K of output
    assert provider.get_incurred_cost() == pytest.approx(3)


async def test_only_what_stays_the_same_between_steps_is_cached(
    provider: AnthropicProvider, api: FakeAPI
) -> None:
    read = FINISH.model_copy(update={"name": "read"})

    await provider.create_chat_completion(
        [
            ChatMessage.system("You are an agent."),
            ChatMessage.user("Hello"),
            ChatMessage.system("It is 9 o'clock."),
            ChatMessage.system(""),
        ],
        SONNET,
        functions=[read, FINISH],
    )

    (request,) = api.requests
    # The API caches everything up to a mark. The tools come before the system prompt.
    assert ["cache_control" in tool for tool in request["tools"]] == [False, True]
    assert request["system"] == [
        {"type": "text", "text": "You are an agent.", **CACHED},
        {"type": "text", "text": "It is 9 o'clock."},
    ]


async def test_a_blank_system_prompt_is_not_cached(
    provider: AnthropicProvider, api: FakeAPI
) -> None:
    """The API rejects blank blocks."""
    messages = [ChatMessage.system(" "), ChatMessage.system("It is 9 o'clock.")]

    await provider.create_chat_completion(
        [*messages, ChatMessage.user("Hello")], SONNET, functions=[FINISH]
    )

    (request,) = api.requests
    assert request["system"].strip() == "It is 9 o'clock."


@pytest.mark.parametrize(
    "model, cost",
    [
        # $ per 1M tokens: input + stored + reused + output
        (AnthropicModelName.CLAUDE5_5_HAIKU_v1, 0.1 + 0.125 + 0.01 + 0.5),
        (AnthropicModelName.CLAUDE5_6_SONNET_v1, 2 + 2.5 + 0.1 + 10),
        (AnthropicModelName.CLAUDE5_6_OPUS_v1, 4 + 5 + 0.2 + 20),
        (AnthropicModelName.CLAUDE5_2_FABLE_v1, 8 + 10 + 0.2 + 40),
        (AnthropicModelName.CLAUDE4_6_SONNET_v1, 3 + 3.75 + 0.3 + 15),
    ],
)
async def test_the_cost_depends_on_the_cache(
    provider: AnthropicProvider, api: FakeAPI, model: AnthropicModelName, cost: float
) -> None:
    api.usage = {
        "input_tokens": 1_000_000,
        "cache_creation_input_tokens": 1_000_000,
        "cache_read_input_tokens": 1_000_000,
        "output_tokens": 1_000_000,
    }

    result = await provider.create_chat_completion([ChatMessage.user("Hello")], model)

    assert result.prompt_tokens_used == 3_000_000
    assert provider.get_incurred_cost() == pytest.approx(cost)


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


async def test_claude_4_6_gets_an_effort_but_no_prefill(
    provider: AnthropicProvider, api: FakeAPI
) -> None:
    result = await provider.create_chat_completion(
        [ChatMessage.user("Hello")],
        SONNET_4_6,
        max_output_tokens=500,
        prefill_response="{",
        temperature=0.5,
        reasoning_effort="high",
    )

    assert api.requests == [
        {
            "model": "claude-sonnet-4-6",
            "system": "",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 500,
            "temperature": 0.5,
            "output_config": {"effort": "high"},
        }
    ]
    assert result.response.content == "Hi"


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


async def test_the_last_thought_before_the_answer_is_kept_for_the_user(
    provider: AnthropicProvider, api: FakeAPI
) -> None:
    thoughts = ["The user wants a file.", "I'll read it first.", " "]
    api.replies = [[{**THINKING, "thinking": t} for t in thoughts] + [TOOL_USE]]

    result = await provider.create_chat_completion([ChatMessage.user("Hello")], SONNET)

    assert result.response.thinking == "I'll read it first."
    # It counts neither as an answer, nor as a part of the prompt
    assert result.response.content == ""
    assert "I'll read it" not in str(result.response)


async def test_a_reply_that_was_cut_off_is_not_used(
    provider: AnthropicProvider, api: FakeAPI
) -> None:
    api.replies = [[text("I'll finish"), TOOL_USE], [text("Done"), TOOL_USE]]
    api.cut_off = 1

    result = await provider.create_chat_completion(
        [ChatMessage.user("Hello")], SONNET, functions=[FINISH]
    )

    assert result.response.content == "Done"
    correction = api.requests[1]["messages"][-1]["content"]
    assert correction[0]["tool_use_id"] == "toolu_1"
    assert "Your reply was too long and got cut off" in correction[1]["text"]


async def test_text_that_was_cut_off_is_better_than_none(
    provider: AnthropicProvider, api: FakeAPI
) -> None:
    api.replies = [[THINKING], [THINKING, text("A summary that")]]
    api.cut_off = 2

    result = await provider.create_chat_completion([ChatMessage.user("Hello")], SONNET)

    assert result.response.content == "A summary that"
    assert len(api.requests) == 2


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
    api.declines, api.stop_details = "Hello", details

    with pytest.raises(InvalidAgentResponseError, match=f"declined.*: {reason}"):
        await provider.create_chat_completion([ChatMessage.user("Hello")], SONNET)


async def test_a_step_claude_declines_to_summarize_stays_in_full(
    multi_provider: MultiProvider, api: FakeAPI
) -> None:
    history = EpisodicActionHistory[ActionProposal]()
    for output in ("one", "two", "three"):
        history.register_action(
            ActionProposal(
                thoughts="Next file",
                use_tool=AssistantFunctionCall(name="read_file", arguments={}),
                raw_message=AssistantChatMessage(content=""),
            )
        )
        history.register_result(ActionSuccessResult(outputs=output))
    haiku = AnthropicModelName.CLAUDE_HAIKU
    api.replies = [[text("Read a file")]] * 2
    api.declines = "two"

    await history.handle_compression(multi_provider, haiku, "", full_message_count=0)

    summaries = [step.summary for step in history.episodes]
    assert summaries == ["Read a file", None, "Read a file"]


async def test_text_over_the_token_limit_is_summarized_in_parts(
    monkeypatch: pytest.MonkeyPatch, multi_provider: MultiProvider, api: FakeAPI
) -> None:
    haiku = AnthropicModelName.CLAUDE_HAIKU
    monkeypatch.setattr(ANTHROPIC_CHAT_MODELS[haiku], "max_tokens", 1_000)
    api.replies = [[text(reply)] for reply in ("One", "Two", "Three", "Everything")]

    summary, _ = await summarize_text(
        "This is a sentence. " * 150, multi_provider, haiku
    )

    assert summary == "Everything"
    *parts, last = [request["messages"][0]["content"] for request in api.requests]
    assert all(part.startswith('"""This is a sentence.') for part in parts)
    assert last == '"""One\n\nTwo\n\nThree"""'
