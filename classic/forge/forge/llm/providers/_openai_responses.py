"""Use OpenAI's Responses API with the arguments and results of Chat Completions.

Since GPT-5.4, OpenAI's models can't use tools and reason at the same time in Chat
Completions, and some GPT-6 models can't turn reasoning off. Converting only the request
and the response lets the provider treat all its models the same.
"""

from typing import Any, Iterator, Mapping

import httpx
from openai import InternalServerError
from openai.types import CompletionUsage
from openai.types.chat import (
    ChatCompletion,
    ChatCompletionMessage,
    ChatCompletionMessageToolCall,
)
from openai.types.chat.chat_completion import Choice
from openai.types.chat.chat_completion_message_tool_call import Function
from openai.types.responses import Response

REASONING_ALLOWANCE = 25_000
"""Tokens to add to an output limit, because reasoning counts towards it. This is what
OpenAI advises to reserve."""


def needs_responses_api(model: str, kwargs: Mapping[str, Any]) -> bool:
    """Whether OpenAI would refuse this Chat Completions request.

    GPT-6 models reason unless told otherwise. GPT-5.4 models only do when asked.
    """
    return model.startswith("gpt-6") or (
        model.startswith("gpt-5.4")
        and "tools" in kwargs
        and "reasoning_effort" in kwargs
    )


def to_responses_args(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """Convert the arguments of a Chat Completions request.

    Anything not mentioned here is left out. That includes `temperature`, which models
    reject while they reason.
    """
    args: dict[str, Any] = {
        "model": kwargs["model"],
        "input": [
            item for message in kwargs["messages"] for item in _to_input_items(message)
        ],
        "store": False,  # the default in Chat Completions, but not here
    }
    if max_tokens := kwargs.get("max_completion_tokens"):
        args["max_output_tokens"] = max_tokens + REASONING_ALLOWANCE
    if effort := kwargs.get("reasoning_effort"):
        args["reasoning"] = {"effort": effort}
    if tools := kwargs.get("tools"):
        args["tools"] = [
            {"type": "function", "strict": False, **tool["function"]} for tool in tools
        ]
    if tool_choice := kwargs.get("tool_choice"):
        args["tool_choice"] = (
            tool_choice  # "auto", "required" or "none"
            if isinstance(tool_choice, str)
            else {"type": "function", "name": tool_choice["function"]["name"]}
        )
    if extra_headers := kwargs.get("extra_headers"):
        args["extra_headers"] = extra_headers
    return args


def _to_input_items(message: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    if message["role"] == "tool":
        yield {
            "type": "function_call_output",
            "call_id": message["tool_call_id"],
            "output": message["content"],
        }
        return

    if message.get("content"):
        yield {"role": message["role"], "content": message["content"]}
    for tool_call in message.get("tool_calls") or []:
        yield {
            "type": "function_call",
            "call_id": tool_call["id"],
            "name": tool_call["function"]["name"],
            "arguments": tool_call["function"]["arguments"],
        }


def to_chat_completion(response: Response) -> ChatCompletion:
    """Convert a response to what Chat Completions would have returned."""
    if error := response.error:
        message = f"OpenAI could not respond: {error.message}"
        if error.code in ("server_error", "rate_limit_exceeded"):
            # A status code makes the provider try again, as for Chat Completions
            request = httpx.Request("POST", "https://api.openai.com/v1/responses")
            reply = httpx.Response(502, request=request)
            raise InternalServerError(message, response=reply, body=None)
        raise RuntimeError(message)

    tool_calls = [
        ChatCompletionMessageToolCall(
            id=item.call_id,
            type="function",
            function=Function(name=item.name, arguments=item.arguments),
        )
        for item in response.output
        if item.type == "function_call"
    ]
    return ChatCompletion(
        id=response.id,
        object="chat.completion",
        created=int(response.created_at),
        model=response.model,
        choices=[
            Choice(
                index=0,
                finish_reason=(
                    "length"
                    if response.status == "incomplete"
                    else "tool_calls" if tool_calls else "stop"
                ),
                message=ChatCompletionMessage(
                    role="assistant",
                    content=response.output_text or None,
                    tool_calls=tool_calls or None,  # type: ignore[arg-type]
                ),
            )
        ],
        usage=response.usage
        and CompletionUsage(
            prompt_tokens=response.usage.input_tokens,
            completion_tokens=response.usage.output_tokens,
            total_tokens=response.usage.total_tokens,
        ),
    )
