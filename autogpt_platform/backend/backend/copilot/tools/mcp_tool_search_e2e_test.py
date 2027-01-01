import json
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import urlsplit

import pytest
import pytest_asyncio

from backend.blocks.mcp.client import MCPTool
from backend.copilot.gate.subject import NO_OP
from backend.copilot.tools.test.mcp_tool_search_catalog import (
    LARGE_SCHEMA_TOOL,
    LONG_DESCRIPTION_TOOL,
    argument_word,
    catalog,
    description_word,
)
from backend.copilot.tools.test.mcp_tool_search_catalog import tool as listed_tool
from backend.copilot.tools.test.mcp_tool_search_test_support import (
    ERAS,
    LOOKUPS,
    Account,
    connected_account,
    executed,
    look_up,
    run_tool,
)

from ._test_data import make_session
from .base import _LARGE_OUTPUT_THRESHOLD
from .describe_capability import DescribeCapabilityTool
from .mcp_discovery import MCPToolLookup, discovery_response
from .mcp_one_tool import ONE_TOOL_SCHEMA_MAX_CHARS
from .models import MCPToolOutputResponse, MCPToolsDiscoveredResponse, ToolResponseBase
from .run_capability import RunCapabilityTool

CATALOG = catalog()
TOOLS = [
    MCPTool(name=t["name"], description=t["description"], input_schema=t["inputSchema"])
    for t in CATALOG
]
SHORTENED = [LARGE_SCHEMA_TOOL, LONG_DESCRIPTION_TOOL]
# Through a server in both eras: the first tool, the last of the first 100, the
# first past them, the last, and the two that describe shortened.
SAMPLED = sorted(
    {0, 99, 100, len(CATALOG) - 1}
    | {index for index, listed in enumerate(CATALOG) if listed["name"] in SHORTENED}
)
SETTING = {"type": "string", "description": "One setting. " * 9}
# Larger than expand=true can send whole and stay under the tool base's limit:
# a 51 KB schema, and a 7 KB description and 40 KB schema that each fit alone.
OVER_EXPAND = [
    listed_tool(
        name,
        description,
        {
            "type": "object",
            "properties": {f"setting_{n}": SETTING for n in range(settings)},
        },
    )
    for name, description, settings in (
        ("scene_settings", "Every setting of a scene.", 300),
        ("scene_guide", "How a scene is built. " * 320, 233),
    )
]


@pytest_asyncio.fixture(scope="module")
async def account() -> AsyncIterator[Account]:
    async with connected_account() as connected:
        yield connected


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("index", SAMPLED, ids=lambda i: CATALOG[i]["name"])
async def test_a_tool_anywhere_in_the_list_is_found_described_and_reached(
    account: Account, era: str, index: int
):
    name = CATALOG[index]["name"]
    server = account.servers[era]
    server.serve(CATALOG)
    session = make_session(account.user_id)
    describe = DescribeCapabilityTool()._execute

    found = [
        await describe(account.user_id, session, id=server.url, query=words)
        for words in _words(index)
    ]
    described = await describe(account.user_id, session, id=server.url, tool=name)
    ran = await run_tool(account, server, session, name)

    assert [_first_hit(search) for search in found] == [name] * 3
    _assert_described(described, index)
    assert isinstance(ran, MCPToolOutputResponse)
    assert ran.result == f"ran {name}"
    assert server.calls == [name]


async def test_every_tool_comes_first_for_its_own_name():
    # Names share their words (scene_assets, scene_frames, get_assets), so each
    # is searched; a description or argument word is indexed alike for all.
    misses = [
        listed["name"]
        for listed in CATALOG
        if _first_hit(await _discover(query=listed["name"])) != listed["name"]
    ]

    assert misses == []


async def test_every_tool_is_described_whole_or_said_to_be_shortened():
    for index, listed in enumerate(CATALOG):
        _assert_described(await _discover(name=listed["name"]), index)


@pytest.mark.parametrize("era", ERAS)
async def test_expand_returns_the_largest_schema_and_description_whole(
    account: Account, era: str
):
    server = account.servers[era]
    server.serve(CATALOG)

    replies = [await _expanded(account, server.url, name) for name in SHORTENED]

    for reply, name in zip(replies, SHORTENED):
        listed = next(tool for tool in CATALOG if tool["name"] == name)
        [info] = reply["tools"]
        assert (info["description"], info["input_schema"]) == (
            listed["description"],
            listed["inputSchema"],
        )
        assert "shortened" not in reply["message"]
    assert server.calls == []


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("listed", OVER_EXPAND, ids=lambda listed: listed["name"])
async def test_a_tool_too_large_to_reach_otto_whole_stays_shortened_expanded(
    account: Account, era: str, listed: dict[str, Any]
):
    server = account.servers[era]
    server.serve(OVER_EXPAND)

    described = await DescribeCapabilityTool()._execute(
        account.user_id,
        make_session(account.user_id),
        id=server.url,
        tool=listed["name"],
    )
    reply = await _expanded(account, server.url, listed["name"])

    assert isinstance(described, MCPToolsDiscoveredResponse)
    assert described.message.endswith(
        " Part of it was shortened; describe again with expand=true for more of it."
    )
    [info] = reply["tools"]
    assert "$truncated" in info["input_schema"]
    assert reply["message"].endswith(
        " Part of it is still shortened: expand=true is the largest size "
        "describe_capability returns, so don't describe it again. Build the call "
        "from what is shown."
    )
    assert server.calls == []


@pytest.mark.parametrize("era", ERAS)
async def test_every_tool_is_gated_by_its_own_name(account: Account, era: str):
    server = account.servers[era]
    session = make_session(account.user_id)
    port = urlsplit(server.url).port

    subjects = [
        await RunCapabilityTool().gate_subject(
            account.user_id,
            session,
            {"id": server.url, "input": {"tool": tool["name"], "arguments": {}}},
        )
        for tool in CATALOG
    ]

    assert NO_OP not in subjects
    assert [subject.key if subject else None for subject in subjects] == [
        f"mcp:127.0.0.1:{port}/mcp::{tool['name']}" for tool in CATALOG
    ]


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("how", LOOKUPS)
async def test_no_lookup_runs_a_tool(account: Account, era: str, how: str):
    server = account.servers[era]
    server.serve(CATALOG)

    response = await look_up(account, era, how, make_session(account.user_id))

    assert isinstance(response, MCPToolsDiscoveredResponse)
    assert "tools/list" in server.methods
    assert server.calls == []


def _words(index: int) -> list[str]:
    return [CATALOG[index]["name"], description_word(index), argument_word(index)]


def _first_hit(response: ToolResponseBase) -> str | None:
    if not isinstance(response, MCPToolsDiscoveredResponse):
        return None
    return response.tools[0].name if response.listing == "search" else None


async def _discover(query: str = "", name: str = "") -> ToolResponseBase:
    lookup = MCPToolLookup(query=query, tool=name)
    return await discovery_response(TOOLS, lookup, "https://mcp.example/mcp", "s")


def _assert_described(described: ToolResponseBase, index: int) -> None:
    assert isinstance(described, MCPToolsDiscoveredResponse)
    assert described.listing == "tool"
    [info] = described.tools
    schema = CATALOG[index]["inputSchema"]
    if len(json.dumps(schema)) <= ONE_TOOL_SCHEMA_MAX_CHARS:
        assert info.input_schema == schema
    else:
        assert len(json.dumps(info.input_schema)) <= ONE_TOOL_SCHEMA_MAX_CHARS
        assert info.input_schema and "$truncated" in info.input_schema
    assert described.message.endswith(
        " Part of it was shortened; describe again with expand=true for all of it."
    ) is (CATALOG[index]["name"] in SHORTENED)


async def _expanded(account: Account, url: str, name: str) -> dict[str, Any]:
    session = make_session(account.user_id)
    received = await executed(
        DescribeCapabilityTool(), account, session, id=url, tool=name, expand=True
    )
    # Past this the tool base hands Otto a cut preview and a file instead.
    assert len(received) <= _LARGE_OUTPUT_THRESHOLD
    return json.loads(received)
