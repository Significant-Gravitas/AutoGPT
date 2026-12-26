"""What Otto sees of an MCP server's tools: every tool with its description
and arguments, only their names when there are too many, the best matches
for a query, or one tool's description and input schema."""

import asyncio
import difflib
import json
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from backend.blocks.mcp.client import MCPTool
from backend.blocks.mcp.helpers import server_host
from backend.copilot.capabilities.gateways import gateway_note
from backend.copilot.capabilities.mcp_tool_search import rank_tools

from .mcp_discovery_messages import (
    listing_message,
    names_message,
    no_matches_message,
    no_such_tool_message,
    one_tool_message,
    outside_note,
    partial_note,
    query_set_aside,
    search_message,
    shortened_note,
    unknown_tool_message,
)
from .mcp_schema_bounds import BoundedSchema, bounded_schema, summarize_params
from .models import (
    ErrorResponse,
    MCPToolInfo,
    MCPToolsDiscoveredResponse,
    ToolResponseBase,
)

# Discovery-response size caps: keep multi-tool catalogs small enough that a
# 20-tool server doesn't consume a meaningful share of the context window.
# All inputs here are server-controlled, so every dimension is bounded:
# tool count, description length, and per-tool params-summary length.
TOOL_DESCRIPTION_MAX_CHARS = 300
DISCOVERY_MAX_TOOLS = 100

SEARCH_MAX_RESULTS = 10
SEARCH_QUERY_MAX_CHARS = 200
# Names and search cover the first SEARCH_MAX_TOOLS tools whose names are
# 1 to NAME_MAX_CHARS characters; a longer name is left out, never cut, as a
# cut name can't be called.
SEARCH_MAX_TOOLS = 1000
NAME_MAX_CHARS = 128
# Counted as sent: a JSON array, brackets, commas, quotes and escapes included.
NAME_INDEX_MAX_CHARS = 20_000
# run_capability's listing stays under the tool base's digest threshold.
RUN_NAME_INDEX_MAX_CHARS = 6_000
ONE_TOOL_DESCRIPTION_MAX_CHARS = 2000
ONE_TOOL_SCHEMA_MAX_CHARS = 8000
EXPANDED_DESCRIPTION_MAX_CHARS = 8000
# With expand=true the schema gets what the rest of the reply leaves under the
# tool base's 45,000 characters, past which Otto gets a cut preview and a file.
# The reply is counted as the base counts it: as JSON, escapes included.
EXPANDED_REPLY_MAX_CHARS = 45_000
CLOSEST_NAMES = 10
UNKNOWN_TOOL_LISTED_NAMES = 40


class MCPToolLookup(BaseModel):
    query: str = ""
    tool: str = ""
    expand: bool = False
    capability_id: str = ""  # the id to print in messages; the server URL when empty
    server_name: str = ""  # the host when empty
    name_index_max_chars: int = NAME_INDEX_MAX_CHARS


async def discovery_response(
    tools: Sequence[MCPTool],
    lookup: MCPToolLookup,
    server_url: str,
    session_id: str,
    partial: bool = False,
) -> ToolResponseBase:
    """One tool when the lookup names one, the best matches for its query,
    the names alone above ``DISCOVERY_MAX_TOOLS`` tools, else every tool.
    *partial*: the server's tool list goes on past the page read."""
    if lookup.tool:
        return await _one_tool(tools, lookup, server_url, session_id, partial)
    searchable = _searchable(tools)
    if lookup.query.strip():
        found = await _search(
            tools, searchable, lookup, server_url, session_id, partial
        )
    elif len(tools) > DISCOVERY_MAX_TOOLS:
        found = _names(tools, searchable, lookup, server_url, session_id, partial)
    else:
        found = _listing(tools, searchable, lookup, server_url, session_id, partial)
    found.message += gateway_note(server_url, lookup.capability_id or server_url)
    return found


def unknown_tool_hint(
    tools: Sequence[MCPTool], tool_name: str, capability_id: str, partial: bool = False
) -> tuple[str, str]:
    """The hint for a call to a name the server does not list, and the part
    of it the server wrote."""
    searchable = _searchable(tools)
    closest = _closest_names(searchable, tool_name)
    first = [t.name for t in searchable[:UNKNOWN_TOOL_LISTED_NAMES]]
    outside = outside_note(
        len(tools), len(searchable), SEARCH_MAX_TOOLS, NAME_MAX_CHARS
    )
    hint = unknown_tool_message(
        tool_name,
        closest,
        first,
        len(searchable),
        len(tools),
        capability_id,
        partial,
        outside,
    )
    return hint, ", ".join(closest or first)


def _listing(
    tools: Sequence[MCPTool],
    searchable: list[MCPTool],
    lookup: MCPToolLookup,
    server_url: str,
    session_id: str,
    partial: bool,
) -> MCPToolsDiscoveredResponse:
    # Full input schemas are deliberately omitted: a server like Notion
    # exposes 20 tools whose schemas total ~67KB (~17K tokens) — enough
    # to trigger context compaction on its own. The compact per-tool
    # param summary covers tool selection; one tool's schema comes on
    # demand from describe_capability(tool=...) or an argument error's hint.
    # Tool count and params-summary length are bounded too — both are
    # server-controlled and would otherwise be unbounded context cost.
    tool_infos = [_tool_info(t) for t in searchable]
    name, capability_id = _labels(lookup, server_url)
    message = listing_message(
        len(tool_infos), name, capability_id, described=bool(lookup.server_name)
    )
    return MCPToolsDiscoveredResponse(
        message=message + _notes(tools, searchable, partial),
        server_url=server_url,
        tools=tool_infos,
        session_id=session_id,
    ).from_outside(tool_infos)


def _names(
    tools: Sequence[MCPTool],
    searchable: list[MCPTool],
    lookup: MCPToolLookup,
    server_url: str,
    session_id: str,
    partial: bool,
    query: str | None = None,
) -> MCPToolsDiscoveredResponse:
    """The names the budget holds; also a search's answer when none match."""
    name, capability_id = _labels(lookup, server_url)
    names = _name_index(searchable, lookup.name_index_max_chars)
    counts = len(tools), len(searchable), len(names)
    message = (
        names_message(name, capability_id, *counts)
        if query is None
        else no_matches_message(name, query, *counts, partial)
    )
    return MCPToolsDiscoveredResponse(
        message=message + _notes(tools, searchable, partial),
        server_url=server_url,
        tools=[],
        session_id=session_id,
        listing="names" if query is None else "search",
        total_tools=len(tools),
        tool_names=names,
        query=query,
    ).from_outside(names)


async def _search(
    tools: Sequence[MCPTool],
    searchable: list[MCPTool],
    lookup: MCPToolLookup,
    server_url: str,
    session_id: str,
    partial: bool,
) -> MCPToolsDiscoveredResponse:
    name, capability_id = _labels(lookup, server_url)
    query = lookup.query.strip()[:SEARCH_QUERY_MAX_CHARS]
    matches = await asyncio.to_thread(rank_tools, searchable, query, SEARCH_MAX_RESULTS)
    if not matches.hits:
        return _names(tools, searchable, lookup, server_url, session_id, partial, query)
    hits = [_tool_info(t) for t in matches.hits]
    counts = matches.matched, len(hits), len(tools), len(searchable)
    message = search_message(name, capability_id, query, *counts)
    return MCPToolsDiscoveredResponse(
        message=message + _notes(tools, searchable, partial),
        server_url=server_url,
        tools=hits,
        session_id=session_id,
        listing="search",
        total_tools=len(tools),
        query=query,
    ).from_outside(hits)


async def _one_tool(
    tools: Sequence[MCPTool],
    lookup: MCPToolLookup,
    server_url: str,
    session_id: str,
    partial: bool,
) -> ToolResponseBase:
    name, capability_id = _labels(lookup, server_url)
    match = next((t for t in tools if t.name == lookup.tool), None)
    if match is None:
        missing = await asyncio.to_thread(
            _no_such_tool, tools, lookup.tool, name, capability_id, session_id, partial
        )
        missing.message += gateway_note(server_url, capability_id)
        return missing
    message = one_tool_message(lookup.tool, name, capability_id) + query_set_aside(
        lookup.query
    )
    room = _expanded_room(match, message, server_url, session_id)
    if lookup.expand:
        description = match.description[:EXPANDED_DESCRIPTION_MAX_CHARS]
        schema_cap = room
    else:
        description = match.description[:ONE_TOOL_DESCRIPTION_MAX_CHARS]
        schema_cap = ONE_TOOL_SCHEMA_MAX_CHARS
    schema, input_schema = await asyncio.to_thread(
        _parsed_schema, match.input_schema, schema_cap
    )
    if description != match.description or schema.shortened:
        message += shortened_note(
            lookup.expand,
            len(match.description) <= EXPANDED_DESCRIPTION_MAX_CHARS
            and schema.full_length <= room,
        )
    info = MCPToolInfo(
        name=match.name, description=description, input_schema=input_schema
    )
    return _tool_reply(message, info, server_url, session_id).from_outside(info)


def _expanded_room(
    match: MCPTool, message: str, server_url: str, session_id: str
) -> int:
    """What an expanded reply leaves its schema: the limit less the rest of the
    reply, the note it may carry included, counted as the tool base counts it."""
    rest = _tool_reply(
        message + shortened_note(True, False),
        MCPToolInfo(
            name=match.name,
            description=match.description[:EXPANDED_DESCRIPTION_MAX_CHARS],
            input_schema={},
        ),
        server_url,
        session_id,
    )
    sent = len(rest.model_dump_json(exclude_none=True)) - len("{}")
    return max(EXPANDED_REPLY_MAX_CHARS - sent, 0)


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


def _no_such_tool(
    tools: Sequence[MCPTool],
    tool: str,
    name: str,
    capability_id: str,
    session_id: str,
    partial: bool,
) -> ErrorResponse:
    closest = ", ".join(_closest_names(_searchable(tools), tool))
    return ErrorResponse(
        message=no_such_tool_message(
            tool[:NAME_MAX_CHARS], name, capability_id, closest, partial
        ),
        session_id=session_id,
    ).from_outside(closest)


def _parsed_schema(
    schema: dict[str, Any], max_chars: int
) -> tuple[BoundedSchema, dict[str, Any]]:
    """The schema cut to *max_chars*, and that text parsed for the response."""
    bounded = bounded_schema(schema, max_chars)
    return bounded, json.loads(bounded.text)


def _searchable(tools: Sequence[MCPTool]) -> list[MCPTool]:
    """The tools names and search cover."""
    return [t for t in tools[:SEARCH_MAX_TOOLS] if 0 < len(t.name) <= NAME_MAX_CHARS]


def _notes(tools: Sequence[MCPTool], searchable: list[MCPTool], partial: bool) -> str:
    """What the names and search leave out, then whether the list goes on."""
    note = outside_note(len(tools), len(searchable), SEARCH_MAX_TOOLS, NAME_MAX_CHARS)
    return note + partial_note(partial)


def _labels(lookup: MCPToolLookup, server_url: str) -> tuple[str, str]:
    """The server's name and the capability id the messages print."""
    return (
        lookup.server_name or server_host(server_url),
        lookup.capability_id or server_url,
    )


def _tool_info(tool: MCPTool) -> MCPToolInfo:
    return MCPToolInfo(
        name=tool.name,
        description=(tool.description or "")[:TOOL_DESCRIPTION_MAX_CHARS],
        params=summarize_params(tool.input_schema),
    )


def _name_index(searchable: Sequence[MCPTool], max_chars: int) -> list[str]:
    """The names in the server's order, up to *max_chars* as a JSON array."""
    names: list[str] = []
    size = 2
    for tool in searchable:
        size += len(json.dumps(tool.name, ensure_ascii=False)) + (1 if names else 0)
        if size > max_chars:
            break
        names.append(tool.name)
    return names


def _closest_names(searchable: Sequence[MCPTool], name: str) -> list[str]:
    candidates = list(dict.fromkeys(t.name for t in searchable))
    return difflib.get_close_matches(name[:NAME_MAX_CHARS], candidates, n=CLOSEST_NAMES)
