"""Helpers for OpenAI Responses API.

This module provides utilities for using OpenAI's Responses API, which is the
default for all OpenAI models supported by the platform.
"""

from typing import Any


def convert_tools_to_responses_format(tools: list[dict] | None) -> list[dict]:
    """Convert Chat Completions tool format to Responses API format.

    The Responses API uses internally-tagged polymorphism (flatter structure)
    and explicit function strictness must be preserved.

    Chat Completions format:
        {"type": "function", "function": {"name": "...", "parameters": {...}}}

    Responses API format:
        {"type": "function", "name": "...", "parameters": {...}}

    Args:
        tools: List of tools in Chat Completions format

    Returns:
        List of tools in Responses API format
    """
    if not tools:
        return []

    converted = []
    for tool in tools:
        if tool.get("type") == "function":
            func = tool.get("function", {})
            name = func.get("name")
            if not name:
                raise ValueError(
                    f"Function tool is missing required 'name' field: {tool}"
                )
            entry: dict[str, Any] = {
                "type": "function",
                "name": name,
            }
            if func.get("strict") is not None:
                entry["strict"] = func["strict"]
            if func.get("description") is not None:
                entry["description"] = func["description"]
            if func.get("parameters") is not None:
                entry["parameters"] = func["parameters"]
            converted.append(entry)
        else:
            # Pass through non-function tools as-is
            converted.append(tool)
    return converted


def extract_responses_tool_calls(response: Any) -> list[dict] | None:
    """Extract tool calls from Responses API response.

    The Responses API returns tool calls as separate items in the output array
    with type="function_call".

    Args:
        response: The Responses API response object

    Returns:
        List of tool calls in a normalized format, or None if no tool calls
    """
    tool_calls = []
    for item in response.output:
        if getattr(item, "type", None) == "function_call":
            tool_calls.append(
                {
                    "id": item.call_id,
                    "type": "function",
                    "function": {
                        "name": item.name,
                        "arguments": item.arguments,
                    },
                }
            )
    return tool_calls if tool_calls else None


def extract_responses_usage(response: Any) -> tuple[int, int, int]:
    """Extract token usage from Responses API response.

    The Responses API uses input_tokens/output_tokens (not prompt_tokens/completion_tokens),
    and ``input_tokens`` includes ``input_tokens_details.cached_tokens``. Cached tokens are
    subtracted so ``uncached_input_tokens`` and ``cache_read_tokens`` are disjoint and match
    the additive billing formula in ``block_cost_config``.

    Args:
        response: The Responses API response object

    Returns:
        Tuple of (uncached_input_tokens, output_tokens, cache_read_tokens)
    """
    usage = getattr(response, "usage", None)
    if not usage:
        return 0, 0, 0

    raw_input = getattr(usage, "input_tokens", 0)
    raw_output = getattr(usage, "output_tokens", 0)
    input_tokens = (
        raw_input
        if isinstance(raw_input, int) and not isinstance(raw_input, bool)
        else 0
    )
    output_tokens = (
        raw_output
        if isinstance(raw_output, int) and not isinstance(raw_output, bool)
        else 0
    )

    details = getattr(usage, "input_tokens_details", None)
    if isinstance(details, dict):
        raw_cached = details.get("cached_tokens", 0)
    elif details is not None:
        raw_cached = getattr(details, "cached_tokens", 0)
    else:
        raw_cached = 0

    if isinstance(raw_cached, int) and not isinstance(raw_cached, bool):
        cache_read_tokens = max(0, min(raw_cached, input_tokens))
    else:
        cache_read_tokens = 0

    uncached_input_tokens = max(0, input_tokens - cache_read_tokens)
    return uncached_input_tokens, output_tokens, cache_read_tokens


def extract_responses_content(response: Any) -> str:
    """Extract text content from Responses API response.

    Args:
        response: The Responses API response object

    Returns:
        The text content from the response, or empty string if none
    """
    # The SDK provides a helper property
    if hasattr(response, "output_text"):
        return response.output_text or ""

    # Fallback: manually extract from output items
    for item in response.output:
        if getattr(item, "type", None) == "message":
            for content in getattr(item, "content", []):
                if getattr(content, "type", None) == "output_text":
                    return getattr(content, "text", "")
    return ""


def extract_responses_reasoning(response: Any) -> str | None:
    """Extract reasoning content from Responses API response.

    Reasoning models return their reasoning process in the response,
    which can be useful for debugging or display.

    Args:
        response: The Responses API response object

    Returns:
        The reasoning text, or None if not present
    """
    for item in response.output:
        if getattr(item, "type", None) == "reasoning":
            # Reasoning items may have summary or content
            summary = getattr(item, "summary", [])
            if summary:
                # Join summary items if present
                texts = []
                for s in summary:
                    if hasattr(s, "text"):
                        texts.append(s.text)
                if texts:
                    return "\n".join(texts)
    return None
