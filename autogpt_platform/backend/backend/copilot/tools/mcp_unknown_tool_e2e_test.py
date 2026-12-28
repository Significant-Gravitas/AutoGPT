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
    Server,
    connected_account,
    executed,
)

from ._test_data import make_session
from .run_capability import RunCapabilityTool

# How the server answers a call to a tool it doesn't list, or to any tool.
SHAPES: dict[str, dict[str, Any]] = {
    "isError result": {},
    "-32602": {"unknown_tool": "protocol", "unknown_tool_code": -32602},
    "-32601": {"unknown_tool": "protocol", "unknown_tool_code": -32601},
    "every call -32601": {"reject_calls": -32601},
}
UNKNOWN_TOOL_SHAPES = ["isError result", "-32602", "-32601"]
SERVERS = {"41 tools": numbered_tools(41), "3 tools": numbered_tools(3)}
# One letter off get_item_0001, and close to no listed name.
NAMES = ("get_iten_0001", "list_invoices")


@pytest_asyncio.fixture(scope="module")
async def account(shape: str) -> AsyncIterator[Account]:
    async with connected_account(**SHAPES[shape]) as connected:
        yield connected


@pytest.mark.parametrize("shape", UNKNOWN_TOOL_SHAPES, scope="module")
@pytest.mark.parametrize("era", ERAS)
@pytest.mark.parametrize("size", SERVERS)
@pytest.mark.parametrize("name", NAMES)
async def test_a_call_to_an_unknown_tool_names_the_tools_to_call_instead(
    account: Account, shape: str, era: str, size: str, name: str
):
    tools = SERVERS[size]
    server = account.servers[era]
    server.serve(tools)

    received = await _run(account, server, name)

    error = f"Unknown tool: {name}"
    said = (
        f"MCP tool '{name}' returned an error: {error}"
        if shape == "isError result"
        else f"MCP server error [{shape}]: {error}"
    )
    names = [t["name"] for t in tools]
    assert json.loads(received)["message"] == said + _hint(name, names, server.url)
    assert server.calls == [name]


@pytest.mark.parametrize("shape", ["-32602"], scope="module")
@pytest.mark.parametrize("era", ERAS)
async def test_wrong_arguments_answered_as_a_protocol_error_bring_the_schema(
    account: Account, shape: str, era: str
):
    project = tool("get_project", "Reads a project.")
    server = account.servers[era]
    server.serve([project])

    received = await _run(account, server, "get_project")

    assert json.loads(received)["message"] == (
        "MCP server error [-32602]: Missing required arguments: ['workspace_id'] "
        f"Input schema for 'get_project': {json.dumps(project['inputSchema'])}"
    )
    assert server.calls == ["get_project"]


@pytest.mark.parametrize("shape", ["every call -32601"], scope="module")
@pytest.mark.parametrize("era", ERAS)
async def test_a_listed_tool_refused_as_an_unknown_method_gets_no_schema(
    account: Account, shape: str, era: str
):
    server = account.servers[era]
    server.serve([tool("get_project", "Reads a project.")])

    message = json.loads(await _run(account, server, "get_project"))["message"]

    refusal = {
        "modern": "MCP server does not support tools/call",
        "legacy": "MCP server error [-32601]: Method not found: tools/call",
    }[era]
    assert message == (
        f"{refusal} 'get_project' is in this server's tool list, so the server "
        "rejected the call itself, not the tool name or its arguments. Don't retry "
        "with other arguments; tell the user the server did not accept the call."
    )
    assert "Input schema for" not in message
    assert server.calls == ["get_project"]


@pytest.mark.parametrize("shape", ["isError result"], scope="module")
@pytest.mark.parametrize("era", ERAS)
async def test_an_unknown_tool_on_a_server_whose_names_are_all_too_long(
    account: Account, shape: str, era: str
):
    server = account.servers[era]
    server.serve(numbered_tools(3, name_length=129))

    message = json.loads(await _run(account, server, "list_invoices"))["message"]

    assert message == (
        "MCP tool 'list_invoices' returned an error: Unknown tool: list_invoices No "
        "tool named 'list_invoices' exists on this server, and none of its 3 tools "
        "has a name that can be listed here."
    )


@pytest.mark.parametrize("shape", ["isError result"], scope="module")
@pytest.mark.parametrize("era", ERAS)
async def test_an_unknown_tool_hint_says_which_tools_it_leaves_out(
    account: Account, shape: str, era: str
):
    server = account.servers[era]
    server.serve([*numbered_tools(2), tool("get_item_".ljust(150, "x"), "Item.")])

    message = json.loads(await _run(account, server, "list_invoices"))["message"]

    assert message == (
        "MCP tool 'list_invoices' returned an error: Unknown tool: list_invoices No "
        "tool named 'list_invoices' exists on this server. Available tools: "
        "get_item_0000, get_item_0001. Search them with describe_capability("
        f"id='{server.url}', query='<what you need>'). 1 of its 3 tools are "
        "outside the names and search (past the first 1000, or a name over 128 "
        "characters); describe_capability with tool='<exact name>' and "
        "run_capability still reach them."
    )


async def _run(account: Account, server: Server, name: str) -> str:
    return await executed(
        RunCapabilityTool(),
        account,
        make_session(account.user_id),
        id=server.url,
        input={"tool": name, "arguments": {}},
    )


def _hint(name: str, names: list[str], url: str) -> str:
    missing = f" No tool named '{name}' exists on this server"
    search = f"describe_capability(id='{url}', query='<what you need>')"
    if closest := difflib.get_close_matches(name, names, n=10):
        return (
            f"{missing}. Closest names: {', '.join(closest)}. Search its tools "
            f"with {search}."
        )
    if len(names) <= 40:
        return (
            f"{missing}. Available tools: {', '.join(names)}. Search them with "
            f"{search}."
        )
    return (
        f"{missing}. Search its tools with {search}. The first 40 of its "
        f"{len(names)} tools: {', '.join(names[:40])}."
    )
