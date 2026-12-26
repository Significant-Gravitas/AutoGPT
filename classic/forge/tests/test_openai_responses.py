"""OpenAI's newer models are called through the Responses API."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai.types.chat import ChatCompletion
from openai.types.responses import Response
from pydantic import SecretStr

from forge.llm.providers._openai_responses import to_chat_completion
from forge.llm.providers.openai import (
    OpenAICredentials,
    OpenAIModelName,
    OpenAIProvider,
)
from forge.llm.providers.schema import (
    AssistantChatMessage,
    AssistantFunctionCall,
    AssistantToolCall,
    ChatMessage,
    CompletionModelFunction,
    ToolResultMessage,
)
from forge.models.json_schema import JSONSchema

READ_FILE = CompletionModelFunction(
    name="read_file",
    description="Read a file",
    parameters={
        "filename": JSONSchema(
            type=JSONSchema.Type.STRING, description="Its name", required=True
        )
    },
)
FINISH = CompletionModelFunction(name="finish", description="Finish", parameters={})

TOOLS = {"functions": [READ_FILE, FINISH]}
EFFORT = {"reasoning_effort": "high"}

REASONING = {"type": "reasoning", "id": "rs_1", "summary": []}
TOOL_CALL = {
    "type": "function_call",
    "id": "fc_1",
    "call_id": "call_2",
    "name": "read_file",
    "arguments": '{"filename": "b.txt"}',
}


def text(content: str) -> dict[str, Any]:
    return {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": content, "annotations": []}],
    }


def api_response(*output: dict[str, Any], **fields: Any) -> Response:
    return Response.model_validate(
        {
            "id": "resp_1",
            "object": "response",
            "created_at": 1.0,
            "model": "gpt-6.2-sol",
            "status": "completed",
            "output": output,
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [],
            "usage": {
                "input_tokens": 1_000_000,
                "input_tokens_details": {"cached_tokens": 0},
                "output_tokens": 100_000,
                "output_tokens_details": {"reasoning_tokens": 90_000},
                "total_tokens": 1_100_000,
            },
            **fields,
        }
    )


@pytest.fixture
def client() -> MagicMock:
    client = MagicMock()
    client.responses.create = AsyncMock(return_value=api_response(text("Hi")))
    client.chat.completions.create = AsyncMock(
        return_value=ChatCompletion.model_validate(
            {
                "id": "chat_1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4.1",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Hi"},
                    }
                ],
            }
        )
    )
    return client


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch, client: MagicMock) -> OpenAIProvider:
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    provider = OpenAIProvider()
    provider._client = client
    return provider


@pytest.mark.parametrize(
    "model, options, uses_responses",
    [
        (OpenAIModelName.GPT6_3_ASTRA, {}, True),
        (OpenAIModelName.GPT6_2_SOL, {}, True),
        (OpenAIModelName.GPT6_LUNA, {}, True),
        (OpenAIModelName.GPT5_4, TOOLS | EFFORT, True),
        (OpenAIModelName.GPT5_4, TOOLS, False),
        (OpenAIModelName.GPT5_4, EFFORT, False),
        (OpenAIModelName.GPT5_2, TOOLS | EFFORT, False),
        (OpenAIModelName.GPT4_1, TOOLS, False),
    ],
)
async def test_each_request_uses_the_api_that_supports_it(
    provider: OpenAIProvider,
    client: MagicMock,
    model: OpenAIModelName,
    options: dict[str, Any],
    uses_responses: bool,
) -> None:
    result = await provider.create_chat_completion(
        [ChatMessage.user("Hello")], model, **options
    )

    assert result.response.content == "Hi"
    assert client.responses.create.call_count == uses_responses
    assert client.chat.completions.create.call_count == (not uses_responses)


async def test_request_and_response_are_converted(
    provider: OpenAIProvider, client: MagicMock
) -> None:
    client.responses.create.return_value = api_response(
        REASONING, text("Next file."), TOOL_CALL
    )

    result = await provider.create_chat_completion(
        [
            ChatMessage.system("You are helpful."),
            ChatMessage.user("Read both files."),
            AssistantChatMessage(
                content="",
                tool_calls=[
                    AssistantToolCall(
                        id="call_1",
                        type="function",
                        function=AssistantFunctionCall(
                            name="read_file", arguments={"filename": "a.txt"}
                        ),
                    )
                ],
            ),
            ToolResultMessage(content="Contents of a", tool_call_id="call_1"),
        ],
        OpenAIModelName.GPT6_2_SOL,
        functions=[READ_FILE, FINISH],
        max_output_tokens=500,
        reasoning_effort="high",
        temperature=0.5,
    )

    assert client.responses.create.call_args.kwargs == {
        "model": "gpt-6.2-sol",
        "input": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Read both files."},
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "read_file",
                "arguments": '{"filename": "a.txt"}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": "Contents of a",
            },
        ],
        "tools": [
            {
                "type": "function",
                "strict": False,
                "name": "read_file",
                "description": "Read a file",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "filename": {"type": "string", "description": "Its name"}
                    },
                    "required": ["filename"],
                },
            },
            {
                "type": "function",
                "strict": False,
                "name": "finish",
                "description": "Finish",
                "parameters": {"type": "object", "properties": {}, "required": []},
            },
        ],
        "reasoning": {"effort": "high"},
        "max_output_tokens": 25_500,
        "store": False,
    }
    assert result.response.content == "Next file."
    assert result.response.tool_calls == [
        AssistantToolCall(
            id="call_2",
            type="function",
            function=AssistantFunctionCall(
                name="read_file", arguments={"filename": "b.txt"}
            ),
        )
    ]
    # $2 for 1M tokens of input and $1 for 100K of output
    assert provider.get_incurred_cost() == pytest.approx(3)


async def test_a_single_tool_is_forced(
    provider: OpenAIProvider, client: MagicMock
) -> None:
    await provider.create_chat_completion(
        [ChatMessage.user("Read it")], OpenAIModelName.GPT6_LUNA, functions=[READ_FILE]
    )

    tool_choice = client.responses.create.call_args.kwargs["tool_choice"]
    assert tool_choice == {"type": "function", "name": "read_file"}


async def test_a_general_tool_choice_is_kept(
    provider: OpenAIProvider, client: MagicMock
) -> None:
    await provider.create_chat_completion(
        [ChatMessage.user("Go on")],
        OpenAIModelName.GPT6_LUNA,
        functions=[READ_FILE, FINISH],
        tool_choice="required",
    )

    assert client.responses.create.call_args.kwargs["tool_choice"] == "required"


async def test_the_model_can_correct_an_unusable_reply(
    provider: OpenAIProvider, client: MagicMock
) -> None:
    client.responses.create.side_effect = [
        api_response(TOOL_CALL),
        api_response(text("Better")),
    ]

    def parse(message: AssistantChatMessage) -> str:
        if not message.content:
            raise ValueError("No text")
        return message.content

    result = await provider.create_chat_completion(
        [ChatMessage.user("Hello")], OpenAIModelName.GPT6_2_SOL, completion_parser=parse
    )

    assert result.parsed_result == "Better"
    _, retry = client.responses.create.call_args_list
    first, error = retry.kwargs["input"]
    assert first == {"role": "user", "content": "Hello"}
    assert "ValueError: No text" in error["content"]


async def test_an_error_from_openai_is_raised(
    provider: OpenAIProvider, client: MagicMock
) -> None:
    client.responses.create.return_value = api_response(
        status="failed", error={"code": "invalid_prompt", "message": "Not allowed"}
    )

    with pytest.raises(RuntimeError, match="Not allowed"):
        await provider.create_chat_completion(
            [ChatMessage.user("Hello")], OpenAIModelName.GPT6_2_SOL
        )

    client.responses.create.assert_awaited_once()


async def test_a_temporary_error_is_retried(
    provider: OpenAIProvider, client: MagicMock
) -> None:
    client.responses.create.side_effect = [
        api_response(
            status="failed",
            error={"code": "server_error", "message": "Try again later"},
        ),
        api_response(text("Hi")),
    ]

    result = await provider.create_chat_completion(
        [ChatMessage.user("Hello")], OpenAIModelName.GPT6_2_SOL
    )

    assert result.response.content == "Hi"


def test_an_unfinished_reply_says_so() -> None:
    completion = to_chat_completion(api_response(status="incomplete", usage=None))

    assert completion.choices[0].finish_reason == "length"
    assert completion.choices[0].message.content is None
    assert completion.usage is None


async def test_azure_deployments_use_the_api_of_their_model(
    provider: OpenAIProvider, client: MagicMock
) -> None:
    provider._credentials = OpenAICredentials(
        api_key=SecretStr("test"),
        api_type=SecretStr("azure"),
        azure_model_to_deploy_id_map={"gpt-6.2-sol": "my-deployment"},
    )

    await provider.create_chat_completion(
        [ChatMessage.user("Hello")], OpenAIModelName.GPT6_2_SOL
    )

    request = client.responses.create.call_args.kwargs
    assert request["model"] == "my-deployment"
