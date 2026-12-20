import json
from collections.abc import AsyncIterator
from urllib.parse import urlsplit

import pytest
import pytest_asyncio

from backend.copilot.gate.subject import NO_OP
from backend.copilot.tools.test.mcp_tool_search_catalog import (
    LARGE_SCHEMA_TOOL,
    LONG_DESCRIPTION_TOOL,
    argument_word,
    catalog,
    description_word,
)
from backend.copilot.tools.test.mcp_tool_search_test_support import (
    ERAS,
    LOOKUPS,
    Account,
    connected_account,
    look_up,
    run_tool,
)

from ._test_data import make_session
from .describe_capability import DescribeCapabilityTool
from .mcp_discovery import ONE_TOOL_SCHEMA_MAX_CHARS
from .models import MCPToolOutputResponse, MCPToolsDiscoveredResponse
from .run_capability import RunCapabilityTool

CATALOG = catalog()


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
    assert (
        described.message.endswith(
            " Part of it was shortened; describe again with expand=true for all of it."
        )
        is shortened
    )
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
