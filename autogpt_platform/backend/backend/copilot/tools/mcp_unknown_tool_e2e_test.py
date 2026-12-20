import difflib
import json
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio

from backend.copilot.tools.test.mcp_tool_search_catalog import numbered_tools, tool
from backend.copilot.tools.test.mcp_tool_search_test_support import (
    ERAS,
    Account,
    connected_account,
    executed,
)

from ._test_data import make_session
from .run_capability import RunCapabilityTool

# How the server answers a call to a tool it doesn't list.
SHAPES: dict[str, dict[str, Any]] = {
    "isError result": {},
    "-32602": {"unknown_tool": "protocol", "unknown_tool_code": -32602},
    "-32601": {"unknown_tool": "protocol", "unknown_tool_code": -32601},
}
SERVERS = {"41 tools": numbered_tools(41), "3 tools": numbered_tools(3)}
# One letter off get_item_0001, and close to no listed name.
NAMES = ("get_iten_0001", "list_invoices")
SEARCH = "describe_capability and query='<what you need>'"


@pytest_asyncio.fixture(scope="module")
async def account(shape: str) -> AsyncIterator[Account]:
    async with connected_account(**SHAPES[shape]) as connected:
        yield connected


@pytest.mark.parametrize("shape", SHAPES, scope="module")
@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("size", SERVERS)
@pytest.mark.parametrize("name", NAMES)
async def test_a_call_to_an_unknown_tool_names_the_tools_to_call_instead(
    account: Account, shape: str, era: str, size: str, name: str
):
    tools = SERVERS[size]
    server = account.servers[era]
    server.serve(tools)

    received = await executed(
        RunCapabilityTool(),
        account,
        make_session(account.user_id),
        id=server.url,
        input={"tool": name, "arguments": {}},
    )

    error = f"Unknown tool: {name}"
    said = (
        f"MCP tool '{name}' returned an error: {error}"
        if shape == "isError result"
        else f"MCP server error [{shape}]: {error}"
    )
    names = [t["name"] for t in tools]
    assert json.loads(received)["message"] == said + _hint(name, names)
    assert server.calls == [name]


@pytest.mark.parametrize("shape", ["-32602"], scope="module")
@pytest.mark.parametrize("era", ERAS)
async def test_wrong_arguments_answered_as_a_protocol_error_bring_the_schema(
    account: Account, shape: str, era: str
):
    project = tool("get_project", "Reads a project.")
    server = account.servers[era]
    server.serve([project])

    received = await executed(
        RunCapabilityTool(),
        account,
        make_session(account.user_id),
        id=server.url,
        input={"tool": "get_project", "arguments": {}},
    )

    assert json.loads(received)["message"] == (
        "MCP server error [-32602]: Missing required arguments: ['workspace_id'] "
        f"Input schema for 'get_project': {json.dumps(project['inputSchema'])}"
    )
    assert server.calls == ["get_project"]


def _hint(name: str, names: list[str]) -> str:
    missing = f" No tool named '{name}' exists on this server"
    if closest := difflib.get_close_matches(name, names, n=10):
        return (
            f"{missing}. Closest names: {', '.join(closest)}. Search its tools "
            f"with {SEARCH}."
        )
    if len(names) <= 40:
        return (
            f"{missing}. Available tools: {', '.join(names)}. Search them with "
            f"{SEARCH}."
        )
    return (
        f"{missing}. Search its tools with {SEARCH}. The first 40 of its "
        f"{len(names)} tools: {', '.join(names[:40])}"
    )
