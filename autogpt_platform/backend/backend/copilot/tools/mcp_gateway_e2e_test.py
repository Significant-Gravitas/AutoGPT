"""A request to a tool behind a gateway: Otto finds the gateway, searches it,
reads the tool's schema and runs it, each call built from what the last one
returned."""

import json
import re
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio

from backend.copilot.capabilities.ranking import ConnectionState
from backend.copilot.context import set_execution_context
from backend.copilot.permissions import MCP_GATE, CopilotPermissions
from backend.copilot.tools.test.mcp_tool_search_catalog import tool as listed_tool
from backend.copilot.tools.test.mcp_tool_search_test_support import (
    ERAS,
    Account,
    connected_account,
    run_tool,
)
from backend.integrations.mcp_catalog import get_mcp_catalog_entry_for_url

from ._test_data import make_session
from .describe_capability import DescribeCapabilityTool
from .find_capability import FindCapabilityTool
from .models import (
    CapabilityListResponse,
    ErrorResponse,
    MCPToolOutputResponse,
    MCPToolsDiscoveredResponse,
)

AIMLAPI = "mcp:mcp.aimlapi.com"
AIMLAPI_URL = "https://mcp.aimlapi.com/mcp"
FOUND = "tikhub/tiktok-user-profile"
RESULTS: dict[str, dict[str, Any]] = {
    "jev_tool_search": {
        "ranking": "jev",
        "tools": [{"id": FOUND, "summary": "A TikTok user's profile."}],
    },
    "tools_inspect": {
        "id": FOUND,
        "inputSchema": {
            "type": "object",
            "properties": {"username": {"type": "string"}},
            "required": ["username"],
        },
        "price_usd": 0.0013,
    },
    "tools_run": {
        "run_id": "run-1",
        "status": "completed",
        "cost": {"actual_usd": 0.0013},
        "result": {"output": {"followers": 42}, "untrusted": True},
    },
}
TOOLS = [
    listed_tool(name, f"{name} of the gateway.", {"type": "object", "properties": {}})
    for name in RESULTS
]


@pytest_asyncio.fixture(scope="module")
async def account() -> AsyncIterator[Account]:
    async with connected_account(results=RESULTS) as connected:
        yield connected


@pytest.fixture(autouse=True)
def _fake_server_is_the_catalogued_gateway():
    # The fake answers at its own address, so what the catalog says of AI/ML
    # API's is looked up for it.
    preset = get_mcp_catalog_entry_for_url(AIMLAPI_URL)
    with patch(
        "backend.copilot.capabilities.gateways.get_mcp_catalog_entry_for_url",
        return_value=preset,
    ):
        yield


@pytest.fixture(autouse=True)
def _no_skills():
    with patch(
        "backend.copilot.tools.session_registry.list_all_skills",
        AsyncMock(return_value=[]),
    ):
        yield
    set_execution_context(None, None)


async def _find(user_id: str, query: str, connected: bool = True):
    urls = frozenset({AIMLAPI_URL}) if connected else frozenset()
    with patch(
        "backend.copilot.tools.find_capability.load_connection_state",
        AsyncMock(return_value=ConnectionState(server_urls=urls)),
    ):
        return await FindCapabilityTool()._execute(
            user_id, make_session(user_id), query=query
        )


def _calls(how: str) -> list[dict[str, Any]]:
    """The inputs ``how`` spells out, in order, as Otto would copy them."""
    decoder = json.JSONDecoder()
    return [
        decoder.raw_decode(how, match.end())[0]
        for match in re.finditer(r"input=(?=\{)", how)
    ]


@pytest.mark.parametrize("era", ERAS)
async def test_a_request_finds_and_runs_a_tool_behind_the_gateway(
    account: Account, era: str
):
    server = account.servers[era]
    server.serve(TOOLS)
    session = make_session(account.user_id)

    async def run(call: dict[str, Any], **arguments: Any) -> Any:
        ran = await run_tool(
            account, server, session, call["tool"], {**call["arguments"], **arguments}
        )
        assert isinstance(ran, MCPToolOutputResponse), ran
        return ran.result

    found = await _find(account.user_id, "tiktok profile")
    assert isinstance(found, CapabilityListResponse)
    search, inspect, execute = _calls(found.gateways[0]["how"])
    tool_id = (await run(search, query="tiktok profile"))["tools"][0]["id"]
    schema = (await run(inspect, tool=tool_id))["inputSchema"]
    given = {name: "autogpt" for name in schema["required"]}
    result = await run(execute, tool=tool_id, input=given)

    assert result["result"]["output"] == {"followers": 42}
    sent = [
        (request["params"]["name"], request["params"]["arguments"])
        for request in server.app["requests"]
        if request["method"] == "tools/call"
    ]
    assert sent == [
        ("jev_tool_search", {"query": "tiktok profile", "limit": 8}),
        ("tools_inspect", {"tool": FOUND}),
        ("tools_run", {"tool": FOUND, "input": {"username": "autogpt"}}),
    ]


@pytest.mark.parametrize(
    "lookup", [{}, {"query": "tiktok profile"}, {"query": "tools_run"}, {"tool": FOUND}]
)
async def test_looking_at_a_gateways_own_tools_says_how_to_reach_the_rest(
    account: Account, lookup: dict[str, str]
):
    server = account.servers["modern"]
    server.serve(TOOLS)
    described = await DescribeCapabilityTool()._execute(
        account.user_id, make_session(account.user_id), id=server.url, **lookup
    )
    assert isinstance(described, (MCPToolsDiscoveredResponse, ErrorResponse))
    assert '{"tool": "jev_tool_search"' in described.message


async def test_calling_a_tool_behind_the_gateway_by_its_id_says_how_to_run_it(
    account: Account,
):
    server = account.servers["modern"]
    server.serve(TOOLS)
    ran = await run_tool(account, server, make_session(account.user_id), FOUND)
    assert isinstance(ran, ErrorResponse)
    assert '{"tool": "tools_run"' in ran.message


async def test_an_unconnected_gateway_is_offered_only_when_named(account: Account):
    unnamed = await _find(account.user_id, "tiktok profile", connected=False)
    offered = (
        unnamed.capabilities + unnamed.gateways
        if isinstance(unnamed, CapabilityListResponse)
        else []
    )
    assert AIMLAPI not in [listed["id"] for listed in offered]

    named = await _find(account.user_id, "aiml tiktok profile", connected=False)
    assert isinstance(named, CapabilityListResponse)
    first = named.capabilities[0]
    assert (first["id"], first["connected"]) == (AIMLAPI, False)
    assert named.gateways == []
    assert "run_capability returns the sign-in card" in named.message


@pytest.mark.parametrize(
    "query, connected",
    [("amazon product reviews", True), ("aiml amazon reviews", False)],
)
async def test_otto_is_told_what_a_gateway_covers_named_or_not(
    account: Account, query: str, connected: bool
):
    found = await _find(account.user_id, query, connected=connected)
    assert isinstance(found, CapabilityListResponse)
    [listed] = [g for g in found.capabilities + found.gateways if g["id"] == AIMLAPI]
    assert "Amazon and Walmart product data and reviews" in listed["covers"]


async def test_a_turn_without_mcp_servers_is_offered_no_gateway(account: Account):
    session = make_session(account.user_id)
    denied = CopilotPermissions(tools=[MCP_GATE], tools_exclude=True)
    set_execution_context(account.user_id, session, permissions=denied)
    found = await _find(account.user_id, "tiktok profile")
    assert isinstance(found, CapabilityListResponse)
    assert found.gateways == []
