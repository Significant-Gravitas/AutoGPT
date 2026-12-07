"""MCP calls and models for Google Maps Code Assist.

Maps Code Assist (https://developers.google.com/maps/ai/code-assist) is only
offered as a remote MCP server; there is no REST API behind it. The server is
stateless and its tools need no credentials, so each block sends one JSON-RPC
``tools/call`` request.
"""

from typing import Any, Optional

from pydantic import BaseModel, Field

from backend.util.json import loads
from backend.util.request import Requests, Response

MCP_URL = "https://mapscodeassist.googleapis.com/mcp"
CLIENT_SOURCE = "autogpt-platform"
_REQUEST_ID = 1


class MapsPlatformDocPassage(BaseModel):
    """A passage from Google Maps Platform documentation or sample code."""

    text: str = Field(description="The passage: documentation text or code")
    url: Optional[str] = Field(
        default=None,
        description="Where the passage comes from. Google requires it to be cited",
    )
    relevance_score: Optional[float] = Field(
        default=None, description="How relevant the passage is to the query"
    )
    api_state: Optional[str] = Field(
        default=None,
        description=(
            "The release stage of the API it covers, when Google gives one: ga, "
            "preview, alpha, beta or deprecated"
        ),
    )


class MapsCodeAssistError(ValueError):
    """Maps Code Assist failed or returned an error.

    A ``ValueError``, so the block executor reports it to the user as a
    ``BlockExecutionError`` with this message.
    """


async def call_maps_code_assist(tool: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Call one Maps Code Assist tool and return its structured result.

    The tools are read-only, so throttled and 5xx replies are safe to retry.
    """
    response = await Requests(
        trusted_origins=[MCP_URL],
        raise_for_status=False,
        retry_max_attempts=3,
    ).post(
        MCP_URL,
        headers={"Accept": "application/json, text/event-stream"},
        json={
            "jsonrpc": "2.0",
            "id": _REQUEST_ID,
            "method": "tools/call",
            "params": {"name": tool, "arguments": arguments},
        },
    )
    if not response.ok:
        busy = response.status == 429 or response.status >= 500
        raise MapsCodeAssistError(
            f"Google Maps Code Assist returned HTTP {response.status}."
            + (" Try again later." if busy else "")
        )
    reply = jsonrpc_reply(response)
    if error := reply.get("error"):
        detail = error.get("message") if isinstance(error, dict) else error
        raise MapsCodeAssistError(f"Google Maps Code Assist error: {detail}")
    result = reply.get("result")
    if not isinstance(result, dict):
        raise MapsCodeAssistError("Google Maps Code Assist returned no result.")
    if result.get("isError"):
        raise MapsCodeAssistError(
            f"Google Maps Code Assist couldn't answer: {content_text(result) or 'no details'}"
        )
    return structured_result(result)


def jsonrpc_reply(response: Response) -> dict[str, Any]:
    """The JSON-RPC reply, whether the server answered in JSON or as SSE."""
    body = response.text()
    if "text/event-stream" in response.headers.get("content-type", ""):
        # The reply answers our request's id; notifications may come before or
        # after it. Without one, the last event is taken.
        messages = [loads(data, fallback=None) for data in sse_event_data(body)]
        replies = [message for message in messages if is_our_reply(message)]
        reply = replies[-1] if replies else (messages[-1] if messages else None)
    else:
        reply = loads(body, fallback=None) if body else None
    if not isinstance(reply, dict):
        raise MapsCodeAssistError("Google Maps Code Assist sent an unreadable reply.")
    return reply


def is_our_reply(message: Any) -> bool:
    """Whether an SSE message is the response to our request, not a
    notification or a request of the server's own."""
    return (
        isinstance(message, dict)
        and message.get("id") == _REQUEST_ID
        and ("result" in message or "error" in message)
    )


def sse_event_data(body: str) -> list[str]:
    """Each server-sent event's data, its ``data:`` lines joined by newlines.

    Events end at a blank line, and one event's data may span several lines.
    """
    events: list[list[str]] = [[]]
    for line in body.splitlines():
        if not line:
            events.append([])
        elif line.startswith("data:"):
            value = line[len("data:") :]
            events[-1].append(value[1:] if value.startswith(" ") else value)
    return ["\n".join(lines) for lines in events if lines]


def structured_result(result: dict[str, Any]) -> dict[str, Any]:
    """A tool's structured output; older replies carry it as JSON text only."""
    structured = result.get("structuredContent")
    if isinstance(structured, dict):
        return structured
    parsed = loads(content_text(result), fallback=None)
    if not isinstance(parsed, dict):
        raise MapsCodeAssistError("Google Maps Code Assist sent an unreadable result.")
    return parsed


def content_text(result: dict[str, Any]) -> str:
    return "\n".join(
        item.get("text") or ""
        for item in result.get("content") or []
        if isinstance(item, dict) and item.get("type") == "text"
    )


def to_maps_passages(result: dict[str, Any]) -> list[MapsPlatformDocPassage]:
    """The passages in a retrieval result. A null or non-list ``contexts``
    has none, and entries that aren't objects are skipped."""
    contexts = result.get("contexts")
    if not isinstance(contexts, list):
        return []
    return [to_maps_passage(item) for item in contexts if isinstance(item, dict)]


def instruction_text(result: dict[str, Any]) -> str:
    """The instruction sections joined into one text, skipping any that are
    empty or not text; a null or non-list ``systemInstructions`` gives ""."""
    sections = result.get("systemInstructions")
    if not isinstance(sections, list):
        return ""
    return "\n\n".join(s for s in sections if isinstance(s, str) and s)


def to_maps_passage(context: dict[str, Any]) -> MapsPlatformDocPassage:
    """Map a retrieved ``Context`` to a passage.

    The text is kept exactly as Google sends it: a backslash-n in it can be
    part of the code (``fmt.Printf("%s\\n", name)``), so it is never unescaped.
    """
    uri = context.get("documentationUri")
    url = None
    if isinstance(uri, str) and uri:
        url = uri if "://" in uri else f"https://{uri}"
    return MapsPlatformDocPassage(
        text=context.get("text") or "",
        url=url,
        relevance_score=context.get("score"),
        api_state=context.get("apiState"),
    )
