"""Anthropic Messages protocol to OpenAI chat completions, and back.

The Claude Agent SDK CLI speaks Anthropic's wire protocol only. A Local PC
chat set to an operator-registered OpenAI-style endpoint (Ollama, vLLM, a
hosted API) therefore goes through ``llm_endpoint_gateway``, which uses these
pure functions to translate each request and response.

What is carried across: system prompt, text, images, tool definitions, tool
calls and tool results, stop reasons and token usage. What is dropped:
thinking blocks, prompt-cache hints and every other Anthropic-only field.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from typing import Any

logger = logging.getLogger(__name__)

_OPENAI_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_NO_OUTPUT = "(no output)"
_NO_RESULT = "(no result was recorded for this tool call)"

_STOP_REASONS = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}


class ToolNames:
    """Maps tool names the CLI uses to names OpenAI accepts, and back."""

    def __init__(self) -> None:
        self._outbound: dict[str, str] = {}
        self._inbound: dict[str, str] = {}

    def outbound(self, name: str) -> str:
        known = self._outbound.get(name)
        if known is not None:
            return known
        if _OPENAI_NAME.match(name):
            safe = name
        else:
            digest = hashlib.sha256(name.encode()).hexdigest()[:8]
            stem = re.sub(r"[^A-Za-z0-9_-]", "_", name)[:50] or "tool"
            safe = f"{stem}_{digest}"
        self._outbound[name] = safe
        self._inbound[safe] = name
        return safe

    def inbound(self, name: str) -> str:
        return self._inbound.get(name, name)


def _text(blocks: object) -> str:
    """Plain text of a content value; non-text blocks are noted, not lost."""
    if isinstance(blocks, str):
        return blocks
    if not isinstance(blocks, list):
        return "" if blocks is None else str(blocks)
    parts: list[str] = []
    for block in blocks:
        if not isinstance(block, dict):
            parts.append(str(block))
        elif block.get("type") == "text":
            parts.append(str(block.get("text", "")))
        elif block.get("type") == "image":
            parts.append("[image]")
        else:
            parts.append(json.dumps(block, default=str))
    return "\n".join(p for p in parts if p)


def _image_part(block: dict[str, Any]) -> dict[str, Any] | None:
    source = block.get("source")
    if not isinstance(source, dict):
        return None
    if source.get("type") == "base64":
        url = f"data:{source.get('media_type', 'image/png')};base64,{source.get('data', '')}"
    elif source.get("type") == "url":
        url = str(source.get("url", ""))
    else:
        return None
    return {"type": "image_url", "image_url": {"url": url}} if url else None


def _user_content(parts: list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    if all(p["type"] == "text" for p in parts):
        return "\n\n".join(p["text"] for p in parts)
    return parts


def _user_messages(content: object) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return [{"role": "user", "content": _text(content)}]
    tool_messages: list[dict[str, Any]] = []
    parts: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            parts.append({"type": "text", "text": str(block.get("text", ""))})
        elif kind == "image":
            if (image := _image_part(block)) is not None:
                parts.append(image)
        elif kind == "tool_result":
            result = block.get("content")
            text = _text(result) or _NO_OUTPUT
            if block.get("is_error"):
                text = f"Error: {text}"
            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": str(block.get("tool_use_id", "")),
                    "content": text,
                }
            )
            # Tool messages are text only; an image a tool returned follows
            # as part of the next user turn.
            if isinstance(result, list):
                parts.extend(
                    image
                    for item in result
                    if isinstance(item, dict)
                    and item.get("type") == "image"
                    and (image := _image_part(item)) is not None
                )
    messages = tool_messages
    if parts:
        messages.append({"role": "user", "content": _user_content(parts)})
    return messages


def _assistant_message(content: object, names: ToolNames) -> dict[str, Any] | None:
    if not isinstance(content, list):
        text = _text(content)
        return {"role": "assistant", "content": text} if text else None
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    for block in content:
        if not isinstance(block, dict):
            continue
        if block.get("type") == "text":
            texts.append(str(block.get("text", "")))
        elif block.get("type") == "tool_use":
            calls.append(
                {
                    "id": str(block.get("id", "")),
                    "type": "function",
                    "function": {
                        "name": names.outbound(str(block.get("name", ""))),
                        "arguments": json.dumps(block.get("input") or {}),
                    },
                }
            )
    text = "".join(texts)
    if not text and not calls:
        return None
    message: dict[str, Any] = {"role": "assistant", "content": text or None}
    if calls:
        message["tool_calls"] = calls
    return message


def _pair_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every tool call gets exactly one result right after it, and no result
    stands alone; strict servers reject anything else, and an interrupted
    turn leaves both."""
    out: list[dict[str, Any]] = []
    pending: list[str] = []
    answered: set[str] = set()
    for message in messages:
        if message["role"] == "tool":
            call_id = message["tool_call_id"]
            if call_id in pending and call_id not in answered:
                answered.add(call_id)
                out.append(message)
            continue
        out.extend(
            {"role": "tool", "tool_call_id": c, "content": _NO_RESULT}
            for c in pending
            if c not in answered
        )
        pending, answered = [], set()
        out.append(message)
        if message["role"] == "assistant":
            pending = [c["id"] for c in message.get("tool_calls", [])]
    out.extend(
        {"role": "tool", "tool_call_id": c, "content": _NO_RESULT}
        for c in pending
        if c not in answered
    )
    return out


def _tool_choice(value: object, names: ToolNames) -> object | None:
    if not isinstance(value, dict):
        return None
    kind = value.get("type")
    if kind == "any":
        return "required"
    if kind == "none":
        return "none"
    if kind == "tool" and value.get("name"):
        return {
            "type": "function",
            "function": {"name": names.outbound(str(value["name"]))},
        }
    return "auto"


def build_chat_request(
    payload: dict[str, Any],
    *,
    model: str,
    names: ToolNames,
    max_output_tokens: int | None,
) -> dict[str, Any]:
    """The chat-completions body for an Anthropic Messages request.

    The model is always the endpoint's own: the CLI names Claude models for
    its side requests, none of which the endpoint would know.
    """
    messages: list[dict[str, Any]] = []
    if system := _text(payload.get("system")):
        messages.append({"role": "system", "content": system})
    for item in payload.get("messages") or []:
        if not isinstance(item, dict):
            continue
        if item.get("role") == "assistant":
            if (
                assistant := _assistant_message(item.get("content"), names)
            ) is not None:
                messages.append(assistant)
        else:
            messages.extend(_user_messages(item.get("content")))
    body: dict[str, Any] = {"model": model, "messages": _pair_tool_calls(messages)}

    tools = [
        {
            "type": "function",
            "function": {
                "name": names.outbound(str(tool["name"])),
                "description": str(tool.get("description") or ""),
                "parameters": tool.get("input_schema")
                or {"type": "object", "properties": {}},
            },
        }
        for tool in payload.get("tools") or []
        if isinstance(tool, dict) and tool.get("name")
    ]
    if tools:
        body["tools"] = tools
        if (choice := _tool_choice(payload.get("tool_choice"), names)) is not None:
            body["tool_choice"] = choice

    requested = payload.get("max_tokens")
    limits = [v for v in (requested, max_output_tokens) if isinstance(v, int) and v > 0]
    if limits:
        body["max_tokens"] = min(limits)
    for key in ("temperature", "top_p"):
        if isinstance(payload.get(key), (int, float)):
            body[key] = payload[key]
    if stop := payload.get("stop_sequences"):
        body["stop"] = stop
    return body


class EndpointStreamError(Exception):
    """The endpoint's answer cannot be passed on as a finished one."""


def _arguments(raw: object, name: str) -> dict[str, Any] | None:
    """The call's arguments, or None when they are not a JSON object.

    An empty string or ``"{}"`` is a valid call with no arguments. Anything
    that does not parse (a cut-off ``{"command":``) is None: it must not
    become an empty call that would run with different arguments.
    """
    if isinstance(raw, dict):
        return raw
    if raw is None or raw == "":
        return {}
    if not isinstance(raw, (str, bytes, bytearray)):
        logger.warning("Model sent unparseable arguments for tool %r", name)
        return None
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        logger.warning("Model sent unparseable arguments for tool %r", name)
        return None
    return value if isinstance(value, dict) else None


def _usage(raw: object) -> dict[str, int]:
    usage = raw if isinstance(raw, dict) else {}
    return {
        "input_tokens": int(usage.get("prompt_tokens") or 0),
        "output_tokens": int(usage.get("completion_tokens") or 0),
    }


def _stop_reason(finish: str | None, has_tools: bool, truncated: bool = False) -> str:
    # A tool call that was cut off was dropped, so the turn ended on the
    # output limit, not on a finished tool call.
    if truncated:
        return "max_tokens"
    if has_tools:
        return "tool_use"
    return _STOP_REASONS.get(finish or "stop", "end_turn")


def message_from_completion(
    completion: dict[str, Any], *, model: str, names: ToolNames
) -> dict[str, Any]:
    """An Anthropic message for a non-streamed chat completion."""
    choice = (completion.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    content: list[dict[str, Any]] = []
    if message.get("content"):
        content.append({"type": "text", "text": str(message["content"])})
    truncated = False
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        name = names.inbound(str(function.get("name", "")))
        arguments = _arguments(function.get("arguments"), name)
        if arguments is None:
            truncated = True
            continue
        content.append(
            {
                "type": "tool_use",
                "id": call.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                "name": name,
                "input": arguments,
            }
        )
    if truncated and choice.get("finish_reason") != "length":
        raise EndpointStreamError(
            "sent a tool call with arguments that are not valid JSON."
        )
    if not content:
        content.append({"type": "text", "text": ""})
    has_tools = any(block["type"] == "tool_use" for block in content)
    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": _stop_reason(choice.get("finish_reason"), has_tools, truncated),
        "stop_sequence": None,
        "usage": _usage(completion.get("usage")),
    }


def _event(name: str, data: dict[str, Any]) -> bytes:
    return f"event: {name}\ndata: {json.dumps(data)}\n\n".encode()


class _PendingCall:
    def __init__(self) -> None:
        self.id = ""
        self.name = ""
        self.arguments = ""
        self.arguments_invalid = False


class StreamTranslator:
    """Turns OpenAI stream chunks into Anthropic stream events.

    Text streams as it arrives. Tool calls are held until the stream ends and
    sent whole, which keeps every block in order even when a server
    interleaves the pieces of parallel calls.
    """

    def __init__(self, *, model: str, names: ToolNames) -> None:
        self._model = model
        self._names = names
        self._index = 0
        self._text_open = False
        self._emitted_any = False
        self._calls: dict[int, _PendingCall] = {}
        self._finish: str | None = None
        self._finished = False
        self._usage = {"input_tokens": 0, "output_tokens": 0}

    def start(self) -> list[bytes]:
        return [
            _event(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": f"msg_{uuid.uuid4().hex[:24]}",
                        "type": "message",
                        "role": "assistant",
                        "model": self._model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 0, "output_tokens": 0},
                    },
                },
            )
        ]

    def feed(self, chunk: dict[str, Any]) -> list[bytes]:
        events: list[bytes] = []
        if chunk.get("usage"):
            self._usage = _usage(chunk["usage"])
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                events.extend(self._text(str(delta["content"])))
            for position, call in enumerate(delta.get("tool_calls") or []):
                self._collect(call, position)
            if choice.get("finish_reason"):
                self._finish = choice["finish_reason"]
                self._finished = True
        return events

    def finish(self) -> list[bytes]:
        """Closing events. Raises ``EndpointStreamError`` when the stream ended
        without a finish reason, or sent a finished tool call whose arguments
        are not valid JSON; neither may pass for a completed answer."""
        if not self._finished:
            raise EndpointStreamError("ended its answer before it was complete.")
        parsed: list[tuple[_PendingCall, str, dict[str, Any]]] = []
        truncated = False
        for call in self._calls.values():
            name = self._names.inbound(call.name)
            arguments = (
                None if call.arguments_invalid else _arguments(call.arguments, name)
            )
            if arguments is None:
                truncated = True
            else:
                parsed.append((call, name, arguments))
        if truncated and self._finish != "length":
            raise EndpointStreamError(
                "sent a tool call with arguments that are not valid JSON."
            )
        events = self._close_text()
        for call, name, arguments in parsed:
            events.extend(
                self._block(
                    {
                        "type": "tool_use",
                        "id": call.id or f"call_{uuid.uuid4().hex[:24]}",
                        "name": name,
                        "input": {},
                    },
                    {
                        "type": "input_json_delta",
                        "partial_json": json.dumps(arguments),
                    },
                )
            )
        if not self._emitted_any:
            events.extend(
                self._block(
                    {"type": "text", "text": ""},
                    {"type": "text_delta", "text": ""},
                )
            )
        reason = _stop_reason(self._finish, bool(parsed), truncated)
        events.append(
            _event(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": reason, "stop_sequence": None},
                    "usage": self._usage,
                },
            )
        )
        events.append(_event("message_stop", {"type": "message_stop"}))
        return events

    def _collect(self, call: dict[str, Any], position: int) -> None:
        key = call.get("index")
        pending = self._calls.setdefault(
            key if isinstance(key, int) else position, _PendingCall()
        )
        pending.id = call.get("id") or pending.id
        function = call.get("function") or {}
        pending.name += function.get("name") or ""
        fragment = function.get("arguments")
        if fragment is None or fragment == "":
            return
        if not isinstance(fragment, str):
            pending.arguments_invalid = True
            return
        pending.arguments += fragment

    def _text(self, text: str) -> list[bytes]:
        events: list[bytes] = []
        if not self._text_open:
            self._text_open = self._emitted_any = True
            events.append(
                _event(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": self._index,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            )
        events.append(
            _event(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": self._index,
                    "delta": {"type": "text_delta", "text": text},
                },
            )
        )
        return events

    def _close_text(self) -> list[bytes]:
        if not self._text_open:
            return []
        self._text_open = False
        stop = _event(
            "content_block_stop",
            {"type": "content_block_stop", "index": self._index},
        )
        self._index += 1
        return [stop]

    def _block(self, start: dict[str, Any], delta: dict[str, Any]) -> list[bytes]:
        index = self._index
        self._index += 1
        self._emitted_any = True
        return [
            _event(
                "content_block_start",
                {"type": "content_block_start", "index": index, "content_block": start},
            ),
            _event(
                "content_block_delta",
                {"type": "content_block_delta", "index": index, "delta": delta},
            ),
            _event(
                "content_block_stop", {"type": "content_block_stop", "index": index}
            ),
        ]


def estimate_input_tokens(payload: dict[str, Any]) -> int:
    """A rough count for ``count_tokens``; images are not counted by size."""

    def strip(value: object) -> object:
        if isinstance(value, dict):
            if value.get("type") == "base64":
                return {k: v for k, v in value.items() if k != "data"}
            return {k: strip(v) for k, v in value.items()}
        if isinstance(value, list):
            return [strip(v) for v in value]
        return value

    return max(1, len(json.dumps(strip(payload), default=str)) // 4)
