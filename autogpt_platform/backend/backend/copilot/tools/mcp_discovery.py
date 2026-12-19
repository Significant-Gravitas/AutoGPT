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
from backend.copilot.capabilities.mcp_tool_search import rank_tools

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
ERROR_SCHEMA_MAX_CHARS = 4000
DISCOVERY_MAX_TOOLS = 100
PARAMS_SUMMARY_MAX_CHARS = 400

SEARCH_MAX_RESULTS = 10
SEARCH_QUERY_MAX_CHARS = 200
# A longer name is left out of the name index, never cut: a cut name can't
# be called.
NAME_MAX_CHARS = 128
NAME_INDEX_MAX_TOOLS = 1000
# Counted as the names are sent, quotes and escapes included.
NAME_INDEX_MAX_CHARS = 20_000
ONE_TOOL_DESCRIPTION_MAX_CHARS = 2000
ONE_TOOL_SCHEMA_MAX_CHARS = 8000
EXPANDED_DESCRIPTION_MAX_CHARS = 8000
EXPANDED_SCHEMA_MAX_CHARS = 60_000
CLOSEST_NAMES = 10


class MCPToolLookup(BaseModel):
    query: str = ""
    tool: str = ""
    expand: bool = False
    capability_id: str = ""  # the id to print in messages; the server URL when empty
    server_name: str = ""  # the host when empty


async def discovery_response(
    tools: Sequence[MCPTool],
    lookup: MCPToolLookup,
    server_url: str,
    session_id: str,
) -> ToolResponseBase:
    """One tool when the lookup names one, the best matches for its query,
    the names alone above ``DISCOVERY_MAX_TOOLS`` tools, else every tool."""
    if lookup.tool:
        return _one_tool(tools, lookup, server_url, session_id)
    if lookup.query.strip():
        return await _search(tools, lookup, server_url, session_id)
    if len(tools) > DISCOVERY_MAX_TOOLS:
        return _names(tools, lookup, server_url, session_id)
    return _listing(tools, server_url, session_id)


def unknown_tool_hint(tools: Sequence[MCPTool], tool_name: str) -> tuple[str, str]:
    """The hint for a call to a name the server does not list, and the part
    of it the server wrote."""
    closest = _closest_names(tools, tool_name)
    if not closest:
        names = ", ".join(t.name for t in tools[:40])
        return (
            f" No tool named '{tool_name}' exists on this server. "
            f"Available tools: {names}"
        ), names
    names = ", ".join(closest)
    return (
        f" No tool named '{tool_name}' exists on this server. Closest names: "
        f"{names}. Search its tools with describe_capability and "
        "query='<what you need>'."
    ), names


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
    host = server_host(server_url)
    return MCPToolsDiscoveredResponse(
        message=(
            f"Discovered {len(tool_infos)} tool(s) on {host}. Full input "
            "schemas are omitted to save context — `params` lists each "
            "tool's argument names with required ones marked `*`. Call "
            "run_capability again with input {tool, arguments} to "
            "execute one; if the arguments are wrong, the error response "
            "includes a schema hint for that tool. Do NOT re-run "
            "discovery after an argument error."
        ),
        server_url=server_url,
        tools=tool_infos,
        session_id=session_id,
    ).from_outside(tool_infos)


def _names(
    tools: Sequence[MCPTool],
    lookup: MCPToolLookup,
    server_url: str,
    session_id: str,
) -> MCPToolsDiscoveredResponse:
    name, capability_id = _labels(lookup, server_url)
    names = _name_index(tools)
    message = (
        f"{name} lists {len(tools)} tools, too many to show with details, so "
        "`tool_names` has their names only. Search them with "
        f"describe_capability(id='{capability_id}', query='<what you need>'), "
        "or read one tool's description and input schema with "
        f"describe_capability(id='{capability_id}', tool='<name>'). "
        f"{_run_hint(capability_id)}"
    )
    if len(names) < len(tools):
        message += (
            f" {len(tools) - len(names)} more name(s) are not shown; search "
            "reaches them too."
        )
    return MCPToolsDiscoveredResponse(
        message=message,
        server_url=server_url,
        tools=[],
        session_id=session_id,
        listing="names",
        total_tools=len(tools),
        tool_names=names,
    ).from_outside(names)


async def _search(
    tools: Sequence[MCPTool],
    lookup: MCPToolLookup,
    server_url: str,
    session_id: str,
) -> MCPToolsDiscoveredResponse:
    name, capability_id = _labels(lookup, server_url)
    query = lookup.query.strip()[:SEARCH_QUERY_MAX_CHARS]
    matches = await asyncio.to_thread(rank_tools, tools, query, SEARCH_MAX_RESULTS)
    if not matches.hits:
        return _no_matches(tools, name, query, server_url, session_id)
    hits = [_tool_info(t) for t in matches.hits]
    return MCPToolsDiscoveredResponse(
        message=(
            f"{matches.matched} of {name}'s {len(tools)} tools match '{query}'. "
            f"The best {len(hits)} are listed, best first; `params` names each "
            "tool's arguments, required ones marked *. "
            f"{_run_hint(capability_id)} For a tool's full description and "
            "input schema first, "
            f"describe_capability(id='{capability_id}', tool='<name>'). If none "
            "fits, search again with other words."
        ),
        server_url=server_url,
        tools=hits,
        session_id=session_id,
        listing="search",
        total_tools=len(tools),
        query=query,
    ).from_outside(hits)


def _no_matches(
    tools: Sequence[MCPTool],
    name: str,
    query: str,
    server_url: str,
    session_id: str,
) -> MCPToolsDiscoveredResponse:
    names = _name_index(tools)
    return MCPToolsDiscoveredResponse(
        message=(
            f"No tool on {name} matches '{query}'. `tool_names` lists the "
            f"{len(tools)} it has; search again with other words, such as "
            "part of a tool's name."
        ),
        server_url=server_url,
        tools=[],
        session_id=session_id,
        listing="search",
        total_tools=len(tools),
        tool_names=names,
        query=query,
    ).from_outside(names)


def _one_tool(
    tools: Sequence[MCPTool],
    lookup: MCPToolLookup,
    server_url: str,
    session_id: str,
) -> ToolResponseBase:
    name, capability_id = _labels(lookup, server_url)
    match = next((t for t in tools if t.name == lookup.tool), None)
    if match is None:
        return _no_such_tool(tools, lookup.tool, name, capability_id, session_id)
    description_cap, schema_cap = (
        (EXPANDED_DESCRIPTION_MAX_CHARS, EXPANDED_SCHEMA_MAX_CHARS)
        if lookup.expand
        else (ONE_TOOL_DESCRIPTION_MAX_CHARS, ONE_TOOL_SCHEMA_MAX_CHARS)
    )
    schema = bounded_schema_hint(match.input_schema, schema_cap)
    info = MCPToolInfo(
        name=match.name,
        description=match.description[:description_cap],
        input_schema=json.loads(schema),
    )
    message = (
        f"'{lookup.tool}' on {name}: its description and input schema. Run it "
        f"with run_capability(id='{capability_id}', input={{'tool': "
        f"'{lookup.tool}', 'arguments': {{...}}}})."
    )
    if info.description != match.description or schema != json.dumps(
        match.input_schema
    ):
        message += (
            " Part of it was shortened; describe again with expand=true for all "
            "of it."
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
    closest = ", ".join(_closest_names(tools, tool))
    return ErrorResponse(
        message=(
            f"No tool named '{tool}' on {name}."
            + (f" Closest names: {closest}." if closest else "")
            + f" Search with describe_capability(id='{capability_id}', "
            "query='<what you need>')."
        ),
        session_id=session_id,
    ).from_outside(closest)


def _labels(lookup: MCPToolLookup, server_url: str) -> tuple[str, str]:
    """The server's name and the capability id the messages print."""
    return (
        lookup.server_name or server_host(server_url),
        lookup.capability_id or server_url,
    )


def _run_hint(capability_id: str) -> str:
    return (
        f"Run one with run_capability(id='{capability_id}', input={{'tool': "
        "<name>, 'arguments': {...}}); an argument error returns that tool's "
        "schema."
    )


def _tool_info(tool: MCPTool) -> MCPToolInfo:
    return MCPToolInfo(
        name=tool.name,
        description=(tool.description or "")[:TOOL_DESCRIPTION_MAX_CHARS],
        params=summarize_params(tool.input_schema),
    )


def _name_index(tools: Sequence[MCPTool]) -> list[str]:
    """The names in the server's order, up to the index's caps."""
    names: list[str] = []
    size = 0
    for tool in tools[:NAME_INDEX_MAX_TOOLS]:
        if len(tool.name) > NAME_MAX_CHARS:
            continue
        size += len(json.dumps(tool.name, ensure_ascii=False))
        if size > NAME_INDEX_MAX_CHARS:
            break
        names.append(tool.name)
    return names


def _closest_names(tools: Sequence[MCPTool], name: str) -> list[str]:
    candidates = dict.fromkeys(t.name for t in tools if len(t.name) <= NAME_MAX_CHARS)
    return difflib.get_close_matches(name, list(candidates), n=CLOSEST_NAMES)


def summarize_params(schema: dict | None) -> str | None:
    """Compact one-line argument summary for a tool's input schema.

    Returns ``"query*, limit, filter"`` style output — top-level property
    names with required ones marked ``*`` — or ``None`` when the schema has
    no usable properties. Nested structure is intentionally dropped; the
    full schema is available via the execution error path.
    """
    if not isinstance(schema, dict):
        return None
    properties = schema.get("properties")
    if not isinstance(properties, dict) or not properties:
        return None
    required = schema.get("required")
    required_names = set(required) if isinstance(required, list) else set()
    summary = ", ".join(
        f"{name}*" if name in required_names else name for name in properties
    )
    if len(summary) > PARAMS_SUMMARY_MAX_CHARS:
        summary = summary[:PARAMS_SUMMARY_MAX_CHARS] + "…"
    return summary


def bounded_schema_hint(schema: dict | None, max_chars: int) -> str:
    """Serialize *schema* bounded to *max_chars*, as parseable JSON.

    Small schemas pass through verbatim. Oversized ones are reduced
    structurally — top-level properties keep only their ``type`` and a
    shortened ``description``, plus the ``required`` list and a
    ``$truncated`` marker — so the hint stays valid JSON instead of a
    sliced string.
    """
    full = json.dumps(schema)
    if len(full) <= max_chars:
        return full
    if not isinstance(schema, dict):
        return full[:max_chars]

    properties = schema.get("properties")
    reduced_props: dict[str, Any] = {}
    if isinstance(properties, dict):
        for name, prop in properties.items():
            entry: dict[str, Any] = {}
            if isinstance(prop, dict):
                if "type" in prop:
                    entry["type"] = prop["type"]
                if isinstance(prop.get("description"), str):
                    entry["description"] = prop["description"][:120]
            reduced_props[name] = entry
    reduced = {
        "type": schema.get("type", "object"),
        "properties": reduced_props,
        "required": schema.get("required", []),
        "$truncated": "nested structure omitted to bound context size",
    }
    return json.dumps(reduced)
