"""The MCP block reaches an MCP server on the operator's own network only when
TRUST_ENDPOINTS_FOR_REQUESTS lists its host: its client's requests go through
the URL check unpatched, to a real MCP server on 127.0.0.1."""

import pytest
import pytest_asyncio

from backend.blocks.mcp.block import MCPToolBlock
from backend.blocks.mcp.test_server import create_test_mcp_app
from backend.util import request as request_module
from backend.util.request import _trusted_endpoints
from backend.util.request_test_helpers import serve

ADD_NUMBERS_SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
    "required": ["a", "b"],
}


@pytest_asyncio.fixture
async def mcp_server():
    """A modern-era MCP server on 127.0.0.1, and the requests it was sent."""
    mcp_app = create_test_mcp_app(era="modern")
    runner, url = await serve(mcp_app)
    try:
        yield f"{url}/mcp", mcp_app["requests"]
    finally:
        await runner.cleanup()


async def run_add_numbers(server_url: str) -> list[tuple[str, object]]:
    block = MCPToolBlock()
    inputs = MCPToolBlock.Input(
        server_url=server_url,
        selected_tool="add_numbers",
        tool_input_schema=ADD_NUMBERS_SCHEMA,
        tool_arguments={"a": 19, "b": 23},
    )
    return [output async for output in block.run(inputs, user_id="test-user-id")]


@pytest.mark.asyncio
async def test_the_block_is_refused_a_private_server_nothing_trusts(
    mcp_server, monkeypatch: pytest.MonkeyPatch
):
    url, received = mcp_server
    monkeypatch.setattr(request_module, "TRUSTED_ENDPOINTS", ())

    outputs = await run_add_numbers(url)

    assert outputs == [
        (
            "error",
            "MCP tool call failed: Access to blocked or private IP address "
            "127.0.0.1 for hostname 127.0.0.1 is not allowed.",
        )
    ]
    assert received == []


@pytest.mark.asyncio
async def test_the_block_runs_a_tool_on_a_trusted_private_server(
    mcp_server, monkeypatch: pytest.MonkeyPatch
):
    url, received = mcp_server
    monkeypatch.setattr(
        request_module, "TRUSTED_ENDPOINTS", _trusted_endpoints(["127.0.0.1"])
    )

    outputs = await run_add_numbers(url)

    assert outputs == [("result", {"result": 42})]
    assert [request["method"] for request in received] == [
        "server/discover",
        "tools/call",
    ]
