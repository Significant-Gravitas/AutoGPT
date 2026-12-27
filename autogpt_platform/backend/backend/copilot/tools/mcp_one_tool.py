"""One MCP tool's description and input schema, cut to fit the reply."""

import json
from typing import Any

from pydantic_core import PydanticSerializationError, to_json

from backend.blocks.mcp.client import MCPTool

from .mcp_discovery_messages import shortened_note
from .mcp_schema_bounds import bounded_schema
from .models import MCPToolInfo, MCPToolsDiscoveredResponse

ONE_TOOL_DESCRIPTION_MAX_CHARS = 2000
ONE_TOOL_SCHEMA_MAX_CHARS = 8000
EXPANDED_DESCRIPTION_MAX_CHARS = 8000
# An expanded description is also cut where it would take more than this as
# sent, escapes included, so one of control characters (six each) can't crowd
# its schema out. It still keeps 6,000 of them, more than the default 2,000.
EXPANDED_DESCRIPTION_SENT_MAX_CHARS = 36_000
# With expand=true the schema gets what the rest of the reply leaves under the
# tool base's 45,000 characters, past which Otto gets a cut preview and a file.
# The reply is counted as the base counts it: as JSON, escapes included.
EXPANDED_REPLY_MAX_CHARS = 45_000
# Tries at cutting a schema before leaving it out. Each try cuts below the
# last, and a schema too long or too deep fits by the second.
_CUT_TRIES = 4
# What the reply sends when not even the shortest cut of a schema fits.
_OMITTED = {"$truncated": "schema omitted to fit the reply"}
# The reply nests the schema three containers down (the reply, its tools,
# the tool), and pydantic's depth limit counts from the top of the reply.
_NESTING_CHARS = len(to_json({"tools": [{"input_schema": None}]})) - len("null")


def one_tool_reply(
    match: MCPTool, message: str, expand: bool, server_url: str, session_id: str
) -> MCPToolsDiscoveredResponse:
    """*match*'s description and input schema, cut to fit, with a note on
    *message* when anything was cut. Heavy for a large schema: run it off the
    event loop."""
    expanded = _sent_prefix(
        match.description[:EXPANDED_DESCRIPTION_MAX_CHARS],
        EXPANDED_DESCRIPTION_SENT_MAX_CHARS,
    )
    room = _expanded_room(match.name, expanded, message, server_url, session_id)
    if expand:
        description = expanded
        schema, cut = _schema_within(match.input_schema, room)
    else:
        description = match.description[:ONE_TOOL_DESCRIPTION_MAX_CHARS]
        schema, cut = _schema_within(match.input_schema, ONE_TOOL_SCHEMA_MAX_CHARS)
    if description != match.description or cut:
        message += (
            shortened_note(True, False)
            if expand
            else _default_note(match, description, expanded, schema, room)
        )
    info = MCPToolInfo(name=match.name, description=description, input_schema=schema)
    return _tool_reply(message, info, server_url, session_id).from_outside(info)


def _default_note(
    match: MCPTool,
    description: str,
    expanded: str,
    schema: dict[str, Any],
    room: int,
) -> str:
    """The note on a default reply that left something out: expand=true
    returns all of it, more of it, or nothing more."""
    if expanded == match.description and _fits_whole(match.input_schema, room):
        return shortened_note(False, True)
    if expanded != description or _schema_within(match.input_schema, room)[0] != schema:
        return shortened_note(False, False)
    return shortened_note(True, False)


def _expanded_room(
    name: str, description: str, message: str, server_url: str, session_id: str
) -> int:
    """What an expanded reply leaves its schema: the limit less the rest of the
    reply, the note it may carry included, counted as the tool base counts it."""
    rest = _tool_reply(
        message + shortened_note(True, False),
        MCPToolInfo(name=name, description=description, input_schema={}),
        server_url,
        session_id,
    )
    sent = len(rest.model_dump_json(exclude_none=True)) - len("{}")
    return max(EXPANDED_REPLY_MAX_CHARS - sent, 0)


def _schema_within(
    schema: dict[str, Any], max_chars: int
) -> tuple[dict[str, Any], bool]:
    """*schema* parsed for the reply and whether it was cut. ``bounded_schema``
    cuts it to *max_chars* as ``json.dumps`` writes it, and this cuts further
    until the reply writes it within that too; past every cut, a marker
    that the schema was left out, or nothing."""
    cap = max_chars
    for _ in range(_CUT_TRIES):
        bounded = bounded_schema(schema, max(cap, 0))
        parsed = json.loads(bounded.text)
        written = _written_length(parsed)
        if written is not None and written <= max_chars:
            return parsed, bounded.shortened
        # Too long as the reply writes it: cut by the excess. Too deep to write
        # at all: cut it to its top level within the same room.
        excess = 0 if written is None else written - max_chars
        cap = min(cap - excess, len(bounded.text) - 1)
    return (_OMITTED if len(json.dumps(_OMITTED)) <= max_chars else {}), True


def _fits_whole(schema: dict[str, Any], max_chars: int) -> bool:
    """Whether ``_schema_within`` would keep *schema* whole within *max_chars*."""
    if len(json.dumps(schema)) > max_chars:
        return False
    written = _written_length(schema)
    return written is not None and written <= max_chars


def _written_length(value: Any) -> int | None:
    """How long the reply writes *value* as a tool's input schema, or None
    when it is nested too deep for the reply to write."""
    try:
        nested = to_json({"tools": [{"input_schema": value}]}, inf_nan_mode="null")
    except PydanticSerializationError:
        return None
    return len(nested.decode()) - _NESTING_CHARS


def _sent_prefix(text: str, max_chars: int) -> str:
    """The longest start of *text* that takes at most *max_chars* inside a
    JSON string, escaped as pydantic writes it (checked in the tests)."""
    size = 0
    for index, char in enumerate(text):
        size += 2 if char in '"\\\n\r\t\b\f' else 6 if char < " " else 1
        if size > max_chars:
            return text[:index]
    return text


def _tool_reply(
    message: str, info: MCPToolInfo, server_url: str, session_id: str
) -> MCPToolsDiscoveredResponse:
    return MCPToolsDiscoveredResponse(
        message=message,
        server_url=server_url,
        tools=[info],
        session_id=session_id,
        listing="tool",
    )
