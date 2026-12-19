import json
from collections.abc import AsyncIterator
from urllib.parse import urlsplit

import pytest
import pytest_asyncio

from backend.copilot.gate.subject import NO_OP

from ._test_data import make_session
from .describe_capability import DescribeCapabilityTool
from .mcp_discovery import (
    DISCOVERY_MAX_TOOLS,
    NAME_INDEX_MAX_CHARS,
    NAME_INDEX_MAX_TOOLS,
    ONE_TOOL_SCHEMA_MAX_CHARS,
    PARAMS_SUMMARY_MAX_CHARS,
    TOOL_DESCRIPTION_MAX_CHARS,
)
from .mcp_tool_search_test_support import (
    ERAS,
    LARGE_SCHEMA_TOOL,
    LONG_DESCRIPTION_TOOL,
    LOOKUPS,
    Account,
    argument_word,
    catalog,
    connected_account,
    description_word,
    look_up,
    numbered_tools,
    run_tool,
)
from .models import MCPToolOutputResponse, MCPToolsDiscoveredResponse
from .run_capability import RunCapabilityTool

CATALOG = catalog()
SIZES = (0, 1, 100, 101, 275, 1000, 1500)
# The message and fields around the tools; generous, as it holds the ids.
ENVELOPE_CHARS = 2000
NAMES_BOUND = NAME_INDEX_MAX_CHARS + 2 * NAME_INDEX_MAX_TOOLS + ENVELOPE_CHARS


@pytest_asyncio.fixture(scope="module")
async def account() -> AsyncIterator[Account]:
    async with connected_account() as connected:
        yield connected


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("index", range(len(CATALOG)), ids=lambda i: CATALOG[i]["name"])
async def test_every_tool_is_found_by_its_name_described_and_reached(
    account: Account, era: str, index: int
):
    name = CATALOG[index]["name"]
    server = account.servers[era]
    server.serve(CATALOG)
    session = make_session(account.user_id)
    describe = DescribeCapabilityTool()._execute

    found = [
        await describe(account.user_id, session, id=server.url, query=words)
        for words in (name, description_word(index), argument_word(index))
    ]
    described = await describe(account.user_id, session, id=server.url, tool=name)
    ran = await run_tool(account, server, session, name)

    for search in found:
        assert isinstance(search, MCPToolsDiscoveredResponse)
        assert (search.listing, search.tools[0].name) == ("search", name)
    assert isinstance(described, MCPToolsDiscoveredResponse)
    assert described.listing == "tool"
    [info] = described.tools
    schema = CATALOG[index]["inputSchema"]
    if len(json.dumps(schema)) <= ONE_TOOL_SCHEMA_MAX_CHARS:
        assert info.input_schema == schema
    else:
        assert len(json.dumps(info.input_schema)) <= ONE_TOOL_SCHEMA_MAX_CHARS
        assert info.input_schema and "$truncated" in info.input_schema
    shortened = name in (LARGE_SCHEMA_TOOL, LONG_DESCRIPTION_TOOL)
    assert ("describe again with expand=true" in described.message) is shortened
    assert isinstance(ran, MCPToolOutputResponse)
    assert ran.result == f"ran {name}"
    assert server.calls == [name]


@pytest.mark.parametrize("era", ERAS)
async def test_expand_returns_the_largest_schema_and_description_whole(
    account: Account, era: str
):
    server = account.servers[era]
    server.serve(CATALOG)
    session = make_session(account.user_id)

    responses = [
        await DescribeCapabilityTool()._execute(
            account.user_id, session, id=server.url, tool=name, expand=True
        )
        for name in (LARGE_SCHEMA_TOOL, LONG_DESCRIPTION_TOOL)
    ]

    for response, name in zip(responses, (LARGE_SCHEMA_TOOL, LONG_DESCRIPTION_TOOL)):
        assert isinstance(response, MCPToolsDiscoveredResponse)
        listed = next(tool for tool in CATALOG if tool["name"] == name)
        [info] = response.tools
        assert (info.description, info.input_schema) == (
            listed["description"],
            listed["inputSchema"],
        )
        assert "shortened" not in response.message
    assert server.calls == []


@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("size", SIZES)
async def test_a_listing_shows_every_tool_up_to_100_and_every_name_past_it(
    account: Account, era: str, size: int
):
    server = account.servers[era]
    tools = numbered_tools(size)
    server.serve(tools)
    session = make_session(account.user_id)

    described = await look_up(account, era, "names", session)
    listed = await look_up(account, era, "run", session)

    names = [tool["name"] for tool in tools]
    for response in (described, listed):
        assert isinstance(response, MCPToolsDiscoveredResponse)
        sent = len(response.model_dump_json(exclude_none=True))
        if size <= DISCOVERY_MAX_TOOLS:
            assert response.listing == "all"
            assert [info.name for info in response.tools] == names
            assert response.total_tools is None and response.tool_names is None
            per_tool = TOOL_DESCRIPTION_MAX_CHARS + PARAMS_SUMMARY_MAX_CHARS + 100
            assert sent <= size * per_tool + ENVELOPE_CHARS
        else:
            assert (response.listing, response.total_tools) == ("names", size)
            assert response.tools == []
            # Numbered names are short: the count caps them before the size.
            shown = min(size, NAME_INDEX_MAX_TOOLS)
            assert response.tool_names == names[:shown]
            hidden = f" {size - shown} more name(s) are not shown"
            assert (hidden in response.message) is (shown < size)
            assert sent <= NAMES_BOUND
    assert described.message.startswith(
        f"127.0.0.1 exposes {size} tool(s);"
        if size <= DISCOVERY_MAX_TOOLS
        else f"127.0.0.1 lists {size} tools, too many to show with details"
    )
    assert listed.message.startswith(
        f"Discovered {size} tool(s) on 127.0.0.1. Full input schemas are omitted"
        if size <= DISCOVERY_MAX_TOOLS
        else f"127.0.0.1 lists {size} tools, too many to show with details"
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
