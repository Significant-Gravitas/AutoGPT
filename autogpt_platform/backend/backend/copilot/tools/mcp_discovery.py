"""What Otto sees of an MCP server's tools: every tool with its description
and arguments, only their names when there are too many, the best matches
for a query, or one tool's description and input schema."""

import asyncio
import difflib
import json
from collections.abc import Sequence

from pydantic import BaseModel

from backend.blocks.mcp.client import MCPTool
from backend.blocks.mcp.helpers import server_host
from backend.copilot.capabilities.mcp_tool_search import rank_tools

from .mcp_discovery_messages import (
    listing_message,
    names_message,
    no_matches_message,
    no_such_tool_message,
    one_tool_message,
    outside_note,
    search_message,
    shortened_note,
    unknown_tool_message,
)
from .mcp_schema_bounds import bounded_schema_hint, summarize_params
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
# Counted as the names are sent, quotes and escapes included.
NAME_INDEX_MAX_CHARS = 20_000
# run_capability's listing stays under the tool base's digest threshold.
RUN_NAME_INDEX_MAX_CHARS = 6_000
ONE_TOOL_DESCRIPTION_MAX_CHARS = 2000
ONE_TOOL_SCHEMA_MAX_CHARS = 8000
EXPANDED_DESCRIPTION_MAX_CHARS = 8000
EXPANDED_SCHEMA_MAX_CHARS = 60_000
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
) -> ToolResponseBase:
    """One tool when the lookup names one, the best matches for its query,
    the names alone above ``DISCOVERY_MAX_TOOLS`` tools, else every tool."""
    if lookup.tool:
        return await _one_tool(tools, lookup, server_url, session_id)
    searchable = _searchable(tools)
    if lookup.query.strip():
        return await _search(tools, searchable, lookup, server_url, session_id)
    if len(tools) > DISCOVERY_MAX_TOOLS:
        return _names(tools, searchable, lookup, server_url, session_id)
    return _listing(tools, server_url, session_id)


def unknown_tool_hint(tools: Sequence[MCPTool], tool_name: str) -> tuple[str, str]:
    """The hint for a call to a name the server does not list, and the part
    of it the server wrote."""
    searchable = _searchable(tools)
    closest = _closest_names(searchable, tool_name)
    first_names = [t.name for t in searchable[:UNKNOWN_TOOL_LISTED_NAMES]]
    hint = unknown_tool_message(
        tool_name, closest, first_names, len(searchable), len(tools)
    )
    return hint, ", ".join(closest or first_names)


def _listing(
    tools: Sequence[MCPTool], server_url: str, session_id: str
) -> MCPToolsDiscoveredResponse:
    # Full input schemas are deliberately omitted: a server like Notion
    # exposes 20 tools whose schemas total ~67KB (~17K tokens) — enough
    # to trigger context compaction on its own. The compact per-tool
    # param summary covers tool selection; the full schema of a single
    # tool is delivered on demand via the execution error path.
    # Tool count and params-summary length are bounded too — both are
    # server-controlled and would otherwise be unbounded context cost.
    tool_infos = [_tool_info(t) for t in tools]
    return MCPToolsDiscoveredResponse(
        message=listing_message(len(tool_infos), server_host(server_url)),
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
) -> MCPToolsDiscoveredResponse:
    name, capability_id = _labels(lookup, server_url)
    names = _name_index(searchable, lookup.name_index_max_chars)
    message = names_message(
        name, capability_id, len(tools), len(searchable), len(names)
    )
    return MCPToolsDiscoveredResponse(
        message=message + _outside(tools, searchable),
        server_url=server_url,
        tools=[],
        session_id=session_id,
        listing="names",
        total_tools=len(tools),
        tool_names=names,
    ).from_outside(names)


async def _search(
    tools: Sequence[MCPTool],
    searchable: list[MCPTool],
    lookup: MCPToolLookup,
    server_url: str,
    session_id: str,
) -> MCPToolsDiscoveredResponse:
    name, capability_id = _labels(lookup, server_url)
    query = lookup.query.strip()[:SEARCH_QUERY_MAX_CHARS]
    matches = await asyncio.to_thread(rank_tools, searchable, query, SEARCH_MAX_RESULTS)
    if not matches.hits:
        return _no_matches(
            tools, searchable, lookup, name, query, server_url, session_id
        )
    hits = [_tool_info(t) for t in matches.hits]
    message = search_message(
        name,
        capability_id,
        query,
        matches.matched,
        len(hits),
        len(tools),
        len(searchable),
    )
    return MCPToolsDiscoveredResponse(
        message=message + _outside(tools, searchable),
        server_url=server_url,
        tools=hits,
        session_id=session_id,
        listing="search",
        total_tools=len(tools),
        query=query,
    ).from_outside(hits)


def _no_matches(
    tools: Sequence[MCPTool],
    searchable: list[MCPTool],
    lookup: MCPToolLookup,
    name: str,
    query: str,
    server_url: str,
    session_id: str,
) -> MCPToolsDiscoveredResponse:
    names = _name_index(searchable, lookup.name_index_max_chars)
    message = no_matches_message(name, query, len(tools), len(searchable), len(names))
    return MCPToolsDiscoveredResponse(
        message=message + _outside(tools, searchable),
        server_url=server_url,
        tools=[],
        session_id=session_id,
        listing="search",
        total_tools=len(tools),
        tool_names=names,
        query=query,
    ).from_outside(names)


async def _one_tool(
    tools: Sequence[MCPTool],
    lookup: MCPToolLookup,
    server_url: str,
    session_id: str,
) -> ToolResponseBase:
    name, capability_id = _labels(lookup, server_url)
    match = next((t for t in tools if t.name == lookup.tool), None)
    if match is None:
        return await asyncio.to_thread(
            _no_such_tool, tools, lookup.tool, name, capability_id, session_id
        )
    description_cap, schema_cap = (
        (EXPANDED_DESCRIPTION_MAX_CHARS, EXPANDED_SCHEMA_MAX_CHARS)
        if lookup.expand
        else (ONE_TOOL_DESCRIPTION_MAX_CHARS, ONE_TOOL_SCHEMA_MAX_CHARS)
    )
    schema = bounded_schema_hint(match.input_schema, schema_cap)
    full_schema = json.dumps(match.input_schema)
    info = MCPToolInfo(
        name=match.name,
        description=match.description[:description_cap],
        input_schema=json.loads(schema),
    )
    message = one_tool_message(lookup.tool, name, capability_id)
    if info.description != match.description or schema != full_schema:
        message += shortened_note(
            lookup.expand,
            len(match.description) <= EXPANDED_DESCRIPTION_MAX_CHARS
            and len(full_schema) <= EXPANDED_SCHEMA_MAX_CHARS,
        )
    return MCPToolsDiscoveredResponse(
        message=message,
        server_url=server_url,
        tools=[info],
        session_id=session_id,
        listing="tool",
    ).from_outside(info)


def _no_such_tool(
    tools: Sequence[MCPTool],
    tool: str,
    name: str,
    capability_id: str,
    session_id: str,
) -> ErrorResponse:
    closest = ", ".join(_closest_names(_searchable(tools), tool))
    return ErrorResponse(
        message=no_such_tool_message(
            tool[:NAME_MAX_CHARS], name, capability_id, closest
        ),
        session_id=session_id,
    ).from_outside(closest)


def _searchable(tools: Sequence[MCPTool]) -> list[MCPTool]:
    """The tools names and search cover."""
    return [t for t in tools[:SEARCH_MAX_TOOLS] if 0 < len(t.name) <= NAME_MAX_CHARS]


def _outside(tools: Sequence[MCPTool], searchable: list[MCPTool]) -> str:
    return outside_note(len(tools), len(searchable), SEARCH_MAX_TOOLS, NAME_MAX_CHARS)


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
    """The names in the server's order, up to *max_chars* as sent."""
    names: list[str] = []
    size = 0
    for tool in searchable:
        size += len(json.dumps(tool.name, ensure_ascii=False))
        if size > max_chars:
            break
        names.append(tool.name)
    return names


def _closest_names(searchable: Sequence[MCPTool], name: str) -> list[str]:
    candidates = list(dict.fromkeys(t.name for t in searchable))
    return difflib.get_close_matches(name[:NAME_MAX_CHARS], candidates, n=CLOSEST_NAMES)
