"""
Tests for MCP client and MCPToolBlock.
"""

import json
from unittest.mock import AsyncMock, patch

import pytest

from backend.blocks.mcp.block import MCPToolBlock
from backend.blocks.mcp.client import MCPCallResult, MCPClient, MCPClientError
from backend.blocks.mcp.protocol import MCPProtocolEra
from backend.util.test import execute_block_test

# ── SSE parsing unit tests ───────────────────────────────────────────


class TestSSEParsing:
    """Tests for SSE (text/event-stream) response parsing."""

    def test_parse_sse_simple(self):
        sse = 'event: message\ndata: {"jsonrpc":"2.0","result":{"tools":[]},"id":1}\n\n'
        body = MCPClient._parse_sse_response(sse)
        assert body["result"] == {"tools": []}
        assert body["id"] == 1

    def test_parse_sse_with_notifications(self):
        """SSE streams can contain notifications (no id) before the response."""
        sse = (
            "event: message\n"
            'data: {"jsonrpc":"2.0","method":"some/notification"}\n'
            "\n"
            "event: message\n"
            'data: {"jsonrpc":"2.0","result":{"ok":true},"id":2}\n'
            "\n"
        )
        body = MCPClient._parse_sse_response(sse)
        assert body["result"] == {"ok": True}
        assert body["id"] == 2

    def test_parse_sse_error_response(self):
        sse = (
            "event: message\n"
            'data: {"jsonrpc":"2.0","error":{"code":-32600,"message":"Bad Request"},"id":1}\n'
        )
        body = MCPClient._parse_sse_response(sse)
        assert "error" in body
        assert body["error"]["code"] == -32600

    def test_parse_sse_no_data_raises(self):
        with pytest.raises(MCPClientError, match="No JSON-RPC response found"):
            MCPClient._parse_sse_response("event: message\n\n")

    def test_parse_sse_empty_raises(self):
        with pytest.raises(MCPClientError, match="No JSON-RPC response found"):
            MCPClient._parse_sse_response("")

    def test_parse_sse_ignores_non_data_lines(self):
        sse = (
            ": comment line\n"
            "event: message\n"
            "id: 123\n"
            'data: {"jsonrpc":"2.0","result":"ok","id":1}\n'
            "\n"
        )
        body = MCPClient._parse_sse_response(sse)
        assert body["result"] == "ok"

    def test_parse_sse_uses_last_response(self):
        """If multiple responses exist, use the last one."""
        sse = (
            'data: {"jsonrpc":"2.0","result":"first","id":1}\n'
            "\n"
            'data: {"jsonrpc":"2.0","result":"second","id":2}\n'
            "\n"
        )
        body = MCPClient._parse_sse_response(sse)
        assert body["result"] == "second"


# ── MCPClient unit tests ─────────────────────────────────────────────


class TestMCPClient:
    """Tests for the MCP HTTP client."""

    def test_build_headers_without_auth(self):
        client = MCPClient("https://mcp.example.com")
        headers = client._build_headers()
        assert "Authorization" not in headers
        assert headers["Content-Type"] == "application/json"

    def test_build_headers_with_auth(self):
        client = MCPClient("https://mcp.example.com", authorization="Bearer my-token")
        headers = client._build_headers()
        assert headers["Authorization"] == "Bearer my-token"

    def test_build_jsonrpc_request(self):
        client = MCPClient("https://mcp.example.com")
        req = client._build_jsonrpc_request("tools/list")
        assert req["jsonrpc"] == "2.0"
        assert req["method"] == "tools/list"
        assert "id" in req
        assert "params" not in req

    def test_build_jsonrpc_request_with_params(self):
        client = MCPClient("https://mcp.example.com")
        req = client._build_jsonrpc_request(
            "tools/call", {"name": "test", "arguments": {"x": 1}}
        )
        assert req["params"] == {"name": "test", "arguments": {"x": 1}}

    def test_request_id_increments(self):
        client = MCPClient("https://mcp.example.com")
        req1 = client._build_jsonrpc_request("tools/list")
        req2 = client._build_jsonrpc_request("tools/list")
        assert req2["id"] > req1["id"]

    def test_server_url_trailing_slash_stripped(self):
        client = MCPClient("https://mcp.example.com/mcp/")
        assert client.server_url == "https://mcp.example.com/mcp"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_send_request_success(self):
        client = MCPClient("https://mcp.example.com")

        mock_response = AsyncMock()
        mock_response.json.return_value = {
            "jsonrpc": "2.0",
            "result": {"tools": []},
            "id": 1,
        }

        with patch.object(client, "_send_request", return_value={"tools": []}):
            result = await client._send_request("tools/list")
            assert result == {"tools": []}

    @pytest.mark.asyncio(loop_scope="session")
    async def test_send_request_error(self):
        client = MCPClient("https://mcp.example.com")

        async def mock_send(*args, **kwargs):
            raise MCPClientError("MCP server error [-32600]: Invalid Request")

        with patch.object(client, "_send_request", side_effect=mock_send):
            with pytest.raises(MCPClientError, match="Invalid Request"):
                await client._send_request("tools/list")

    @pytest.mark.asyncio(loop_scope="session")
    async def test_list_tools(self):
        client = MCPClient("https://mcp.example.com")

        mock_result = {
            "tools": [
                {
                    "name": "get_weather",
                    "description": "Get current weather for a city",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"city": {"type": "string"}},
                        "required": ["city"],
                    },
                },
                {
                    "name": "search",
                    "description": "Search the web",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"],
                    },
                },
            ]
        }

        with patch.object(client, "_send_request", return_value=mock_result):
            tools = await client.list_tools()

        assert len(tools) == 2
        assert tools[0].name == "get_weather"
        assert tools[0].description == "Get current weather for a city"
        assert tools[0].input_schema["properties"]["city"]["type"] == "string"
        assert tools[1].name == "search"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_list_tools_empty(self):
        client = MCPClient("https://mcp.example.com")

        with patch.object(client, "_send_request", return_value={"tools": []}):
            tools = await client.list_tools()

        assert tools == []

    @pytest.mark.asyncio(loop_scope="session")
    async def test_list_tools_none_result(self):
        client = MCPClient("https://mcp.example.com")

        with patch.object(client, "_send_request", return_value=None):
            tools = await client.list_tools()

        assert tools == []

    @pytest.mark.asyncio(loop_scope="session")
    async def test_list_tools_follows_next_cursor(self):
        client = MCPClient("https://mcp.example.com")
        pages = {
            None: {"tools": [{"name": "a"}, {"name": "b"}], "nextCursor": "p2"},
            "p2": {"tools": [{"name": "c"}], "nextCursor": "p3"},
            "p3": {"tools": [{"name": "d"}]},
        }
        calls = []

        async def mock_send(method, params=None, **_):
            calls.append((method, params))
            return pages[(params or {}).get("cursor")]

        with patch.object(client, "_send_request", side_effect=mock_send):
            tools = await client.list_tools()

        assert [t.name for t in tools] == ["a", "b", "c", "d"]
        assert calls == [
            ("tools/list", None),
            ("tools/list", {"cursor": "p2"}),
            ("tools/list", {"cursor": "p3"}),
        ]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_list_tools_keeps_the_tools_of_a_server_that_ignores_the_cursor(self):
        client = MCPClient("https://mcp.example.com")
        page = {"tools": [{"name": "a"}, {"name": "b"}], "nextCursor": "same"}

        with patch.object(client, "_send_request", return_value=page) as send:
            tools = await client.list_tools()

        assert [t.name for t in tools] == ["a", "b"]
        assert send.await_count == 2

    @pytest.mark.asyncio(loop_scope="session")
    @pytest.mark.parametrize(
        "broken",
        [
            "a tool",
            None,
            ["b"],
            {},
            {"name": None},
            {"name": ["b"]},
        ],
    )
    async def test_what_is_not_a_tool_on_a_later_page_costs_no_other_tool(self, broken):
        client = MCPClient("https://mcp.example.com")
        pages = [
            {"tools": [{"name": "a"}], "nextCursor": "p2"},
            {"tools": [broken, {"name": "c"}]},
        ]

        with patch.object(client, "_send_request", side_effect=pages):
            tools = await client.list_tools()

        assert [t.name for t in tools] == ["a", "c"]

    @pytest.mark.asyncio(loop_scope="session")
    @pytest.mark.parametrize("era", MCPProtocolEra)
    @pytest.mark.parametrize("on_a_later_page", [False, True])
    @pytest.mark.parametrize(
        "field, value, read",
        [
            ("inputSchema", None, ("Bee.", {})),
            ("inputSchema", "none", ("Bee.", {})),
            ("description", None, ("", {"type": "object"})),
            ("description", {"en": "Bee."}, ("", {"type": "object"})),
        ],
    )
    async def test_a_field_that_cannot_be_read_counts_as_not_sent(
        self, era, on_a_later_page, field, value, read
    ):
        client = MCPClient("https://mcp.example.com")
        client.era = era
        tool = {"name": "b", "description": "Bee.", "inputSchema": {"type": "object"}}
        first: dict[str, object] = {"tools": [], "nextCursor": "p2"}
        pages: list[dict[str, object]] = [
            {"tools": [tool | {field: value}, {"name": "c"}]}
        ]
        if on_a_later_page:
            pages = [first, *pages]

        with patch.object(client, "_send_request", side_effect=pages):
            tools = await client.list_tools()

        assert [t.name for t in tools] == ["b", "c"]
        assert (tools[0].description, tools[0].input_schema) == read
        assert not client.tools_list_partial

    @pytest.mark.asyncio(loop_scope="session")
    async def test_a_warning_about_a_server_names_only_its_host(self, caplog):
        """An address can carry a secret, in its path as well as its query."""
        client = MCPClient("https://mcp.example.com/s3cret/mcp?key=s3cret")
        client.era = MCPProtocolEra.MODERN
        bad = {"properties": {"n": {"type": "number", "x-mcp-header": "N"}}}
        pages = [
            {"tools": [{"name": "good"}], "nextCursor": "p2"},
            {"tools": [{"name": "bad", "inputSchema": bad}], "nextCursor": "p2"},
        ]

        with patch.object(client, "_send_request", side_effect=pages):
            tools = await client.list_tools()
        with patch.object(client, "_send_request", return_value={"content": ["hi"]}):
            await client.call_tool("good", {})

        assert [t.name for t in tools] == ["good"]
        assert [r.getMessage() for r in caplog.records if r.levelname == "WARNING"] == [
            "MCP tool list of mcp.example.com cut short: a cursor came twice",
            "Dropping MCP tool 'bad' from mcp.example.com: invalid x-mcp-header "
            "(n: x-mcp-header is only allowed on string/integer/boolean parameters, "
            "got 'number')",
            "MCP server mcp.example.com returned a str content item, not an object; "
            "treating it as text",
        ]
        assert "s3cret" not in caplog.text

    @pytest.mark.asyncio(loop_scope="session")
    async def test_call_tool_success(self):
        client = MCPClient("https://mcp.example.com")

        mock_result = {
            "content": [
                {"type": "text", "text": json.dumps({"temp": 20, "city": "London"})}
            ],
            "isError": False,
        }

        with patch.object(client, "_send_request", return_value=mock_result):
            result = await client.call_tool("get_weather", {"city": "London"})

        assert not result.is_error
        assert len(result.content) == 1
        assert result.content[0]["type"] == "text"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_call_tool_error(self):
        client = MCPClient("https://mcp.example.com")

        mock_result = {
            "content": [{"type": "text", "text": "City not found"}],
            "isError": True,
        }

        with patch.object(client, "_send_request", return_value=mock_result):
            result = await client.call_tool("get_weather", {"city": "???"})

        assert result.is_error

    @pytest.mark.asyncio(loop_scope="session")
    async def test_call_tool_none_result(self):
        client = MCPClient("https://mcp.example.com")

        with patch.object(client, "_send_request", return_value=None):
            result = await client.call_tool("get_weather", {"city": "London"})

        assert result.is_error

    @pytest.mark.asyncio(loop_scope="session")
    async def test_initialize_legacy(self):
        """A server that rejects the modern probe gets the legacy handshake."""
        client = MCPClient("https://mcp.example.com")

        mock_result = {
            "protocolVersion": "2025-03-26",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "test-server", "version": "1.0.0"},
        }

        with (
            patch.object(client, "_probe_modern", return_value=None),
            patch.object(client, "_send_legacy", return_value=mock_result) as mock_req,
            patch.object(client, "_send_notification") as mock_notif,
        ):
            result = await client.initialize()

        mock_req.assert_called_once()
        assert mock_req.call_args.args[0] == "initialize"
        assert mock_req.call_args.args[1]["protocolVersion"] == "2025-03-26"
        mock_notif.assert_called_once_with("notifications/initialized")
        assert result["protocolVersion"] == "2025-03-26"
        assert client.era is MCPProtocolEra.LEGACY
        assert client.protocol_version == "2025-03-26"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_initialize_modern(self):
        """A server answering server/discover is used statelessly."""
        client = MCPClient("https://mcp.example.com")

        discover_result = {
            "resultType": "complete",
            "supportedVersions": ["2026-07-28"],
            "capabilities": {"tools": {}},
            "_meta": {
                "io.modelcontextprotocol/serverInfo": {
                    "name": "modern-server",
                    "version": "2.0.0",
                }
            },
        }

        async def fake_probe():
            client.protocol_version = "2026-07-28"
            return discover_result

        with (
            patch.object(client, "_probe_modern", side_effect=fake_probe),
            patch.object(client, "_send_legacy") as mock_legacy,
            patch.object(client, "_send_notification") as mock_notif,
        ):
            result = await client.initialize()

        mock_legacy.assert_not_called()
        mock_notif.assert_not_called()
        assert client.era is MCPProtocolEra.MODERN
        assert result["protocolVersion"] == "2026-07-28"
        assert result["serverInfo"]["name"] == "modern-server"
        assert result["capabilities"] == {"tools": {}}


# ── MCPToolBlock unit tests ──────────────────────────────────────────

MOCK_USER_ID = "test-user-123"


class TestMCPToolBlock:
    """Tests for the MCPToolBlock."""

    def test_block_instantiation(self):
        block = MCPToolBlock()
        assert block.id == "a0a4b1c2-d3e4-4f56-a7b8-c9d0e1f2a3b4"
        assert block.name == "MCPToolBlock"

    def test_input_schema_has_required_fields(self):
        block = MCPToolBlock()
        schema = block.input_schema.jsonschema()
        props = schema.get("properties", {})
        assert "server_url" in props
        assert "selected_tool" in props
        assert "tool_arguments" in props
        assert "credentials" in props

    def test_output_schema(self):
        block = MCPToolBlock()
        schema = block.output_schema.jsonschema()
        props = schema.get("properties", {})
        assert "result" in props
        assert "error" in props

    def test_get_input_schema_with_tool_schema(self):
        tool_schema = {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        }
        data = {"tool_input_schema": tool_schema}
        result = MCPToolBlock.Input.get_input_schema(data)
        assert result == tool_schema

    def test_get_input_schema_without_tool_schema(self):
        result = MCPToolBlock.Input.get_input_schema({})
        assert result == {}

    def test_get_input_defaults(self):
        data = {"tool_arguments": {"city": "London"}}
        result = MCPToolBlock.Input.get_input_defaults(data)
        assert result == {"city": "London"}

    def test_get_missing_input(self):
        data = {
            "tool_input_schema": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"},
                    "units": {"type": "string"},
                },
                "required": ["city", "units"],
            },
            "tool_arguments": {"city": "London"},
        }
        missing = MCPToolBlock.Input.get_missing_input(data)
        assert missing == {"units"}

    def test_get_missing_input_all_present(self):
        data = {
            "tool_input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
            "tool_arguments": {"city": "London"},
        }
        missing = MCPToolBlock.Input.get_missing_input(data)
        assert missing == set()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_run_with_mock(self):
        """Test the block using the built-in test infrastructure."""
        block = MCPToolBlock()
        await execute_block_test(block)

    @pytest.mark.asyncio(loop_scope="session")
    async def test_run_missing_server_url(self):
        block = MCPToolBlock()
        input_data = MCPToolBlock.Input(
            server_url="",
            selected_tool="test",
        )
        outputs = []
        async for name, data in block.run(input_data, user_id=MOCK_USER_ID):
            outputs.append((name, data))
        assert outputs == [("error", "MCP server URL is required")]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_run_missing_tool(self):
        block = MCPToolBlock()
        input_data = MCPToolBlock.Input(
            server_url="https://mcp.example.com/mcp",
            selected_tool="",
        )
        outputs = []
        async for name, data in block.run(input_data, user_id=MOCK_USER_ID):
            outputs.append((name, data))
        assert outputs == [
            ("error", "No tool selected. Please select a tool from the dropdown.")
        ]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_run_success(self):
        block = MCPToolBlock()
        input_data = MCPToolBlock.Input(
            server_url="https://mcp.example.com/mcp",
            selected_tool="get_weather",
            tool_input_schema={
                "type": "object",
                "properties": {"city": {"type": "string"}},
            },
            tool_arguments={"city": "London"},
        )

        async def mock_call(*args, **kwargs):
            return {"temp": 20, "city": "London"}

        block._call_mcp_tool = mock_call  # type: ignore

        outputs = []
        async for name, data in block.run(input_data, user_id=MOCK_USER_ID):
            outputs.append((name, data))

        assert len(outputs) == 1
        assert outputs[0][0] == "result"
        assert outputs[0][1] == {"temp": 20, "city": "London"}

    @pytest.mark.asyncio(loop_scope="session")
    async def test_run_mcp_error(self):
        block = MCPToolBlock()
        input_data = MCPToolBlock.Input(
            server_url="https://mcp.example.com/mcp",
            selected_tool="bad_tool",
        )

        async def mock_call(*args, **kwargs):
            raise MCPClientError("Tool not found")

        block._call_mcp_tool = mock_call  # type: ignore

        outputs = []
        async for name, data in block.run(input_data, user_id=MOCK_USER_ID):
            outputs.append((name, data))

        assert outputs[0][0] == "error"
        assert "Tool not found" in outputs[0][1]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_call_mcp_tool_closes_client_when_call_fails(self):
        block = MCPToolBlock()

        with (
            patch.object(MCPClient, "initialize", AsyncMock(return_value={})),
            patch.object(
                MCPClient,
                "call_tool",
                AsyncMock(side_effect=MCPClientError("boom")),
            ),
            patch.object(MCPClient, "close", AsyncMock()) as mock_close,
        ):
            with pytest.raises(MCPClientError, match="boom"):
                await block._call_mcp_tool("https://mcp.example.com", "tool", {})

        mock_close.assert_awaited_once()

    @pytest.mark.asyncio(loop_scope="session")
    async def test_call_mcp_tool_forwards_input_schema(self):
        block = MCPToolBlock()
        schema = {"type": "object", "properties": {"x": {"type": "string"}}}
        call_tool = AsyncMock(
            return_value=MCPCallResult(content=[{"type": "text", "text": "ok"}])
        )

        with (
            patch.object(MCPClient, "initialize", AsyncMock(return_value={})),
            patch.object(MCPClient, "call_tool", call_tool),
            patch.object(MCPClient, "close", AsyncMock()),
        ):
            result = await block._call_mcp_tool(
                "https://mcp.example.com", "tool", {"x": "1"}, input_schema=schema
            )

        assert result == "ok"
        call_tool.assert_awaited_once_with("tool", {"x": "1"}, input_schema=schema)

    @pytest.mark.asyncio(loop_scope="session")
    async def test_call_mcp_tool_parses_json_text(self):
        block = MCPToolBlock()

        mock_result = MCPCallResult(
            content=[
                {"type": "text", "text": '{"temp": 20}'},
            ],
            is_error=False,
        )

        async def mock_init(self):
            return {}

        async def mock_call(self, name, args, **kwargs):
            return mock_result

        with (
            patch.object(MCPClient, "initialize", mock_init),
            patch.object(MCPClient, "call_tool", mock_call),
        ):
            result = await block._call_mcp_tool(
                "https://mcp.example.com", "test_tool", {}
            )

        assert result == {"temp": 20}

    @pytest.mark.asyncio(loop_scope="session")
    async def test_call_mcp_tool_plain_text(self):
        block = MCPToolBlock()

        mock_result = MCPCallResult(
            content=[
                {"type": "text", "text": "Hello, world!"},
            ],
            is_error=False,
        )

        async def mock_init(self):
            return {}

        async def mock_call(self, name, args, **kwargs):
            return mock_result

        with (
            patch.object(MCPClient, "initialize", mock_init),
            patch.object(MCPClient, "call_tool", mock_call),
        ):
            result = await block._call_mcp_tool(
                "https://mcp.example.com", "test_tool", {}
            )

        assert result == "Hello, world!"

    @pytest.mark.asyncio(loop_scope="session")
    async def test_call_mcp_tool_multiple_content(self):
        block = MCPToolBlock()

        mock_result = MCPCallResult(
            content=[
                {"type": "text", "text": "Part 1"},
                {"type": "text", "text": '{"part": 2}'},
            ],
            is_error=False,
        )

        async def mock_init(self):
            return {}

        async def mock_call(self, name, args, **kwargs):
            return mock_result

        with (
            patch.object(MCPClient, "initialize", mock_init),
            patch.object(MCPClient, "call_tool", mock_call),
        ):
            result = await block._call_mcp_tool(
                "https://mcp.example.com", "test_tool", {}
            )

        assert result == ["Part 1", {"part": 2}]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_call_mcp_tool_error_result(self):
        block = MCPToolBlock()

        mock_result = MCPCallResult(
            content=[{"type": "text", "text": "Something went wrong"}],
            is_error=True,
        )

        async def mock_init(self):
            return {}

        async def mock_call(self, name, args, **kwargs):
            return mock_result

        with (
            patch.object(MCPClient, "initialize", mock_init),
            patch.object(MCPClient, "call_tool", mock_call),
        ):
            with pytest.raises(MCPClientError, match="returned an error"):
                await block._call_mcp_tool("https://mcp.example.com", "test_tool", {})

    @pytest.mark.asyncio(loop_scope="session")
    async def test_call_mcp_tool_image_content(self):
        block = MCPToolBlock()

        mock_result = MCPCallResult(
            content=[
                {
                    "type": "image",
                    "data": "base64data==",
                    "mimeType": "image/png",
                }
            ],
            is_error=False,
        )

        async def mock_init(self):
            return {}

        async def mock_call(self, name, args, **kwargs):
            return mock_result

        with (
            patch.object(MCPClient, "initialize", mock_init),
            patch.object(MCPClient, "call_tool", mock_call),
        ):
            result = await block._call_mcp_tool(
                "https://mcp.example.com", "test_tool", {}
            )

        assert result == {
            "type": "image",
            "data": "base64data==",
            "mimeType": "image/png",
        }

    @pytest.mark.asyncio(loop_scope="session")
    async def test_run_with_credentials(self):
        """Verify the block uses OAuth2Credentials and passes auth token."""
        from pydantic import SecretStr

        from backend.data.model import OAuth2Credentials

        block = MCPToolBlock()
        input_data = MCPToolBlock.Input(
            server_url="https://mcp.example.com/mcp",
            selected_tool="test_tool",
        )

        captured_tokens: list[str | None] = []

        async def mock_call(
            server_url, tool_name, arguments, authorization=None, input_schema=None
        ):
            captured_tokens.append(authorization)
            return "ok"

        block._call_mcp_tool = mock_call  # type: ignore

        test_creds = OAuth2Credentials(
            id="cred-123",
            provider="mcp",
            access_token=SecretStr("resolved-token"),
            refresh_token=SecretStr(""),
            scopes=[],
            title="Test MCP credential",
            metadata={"mcp_server_url": "https://mcp.example.com/mcp"},
        )

        async for _ in block.run(
            input_data, user_id=MOCK_USER_ID, credentials=test_creds
        ):
            pass

        assert captured_tokens == ["Bearer resolved-token"]

    @pytest.mark.asyncio(loop_scope="session")
    async def test_run_without_credentials(self):
        """Verify the block works without credentials (public server)."""
        block = MCPToolBlock()
        input_data = MCPToolBlock.Input(
            server_url="https://mcp.example.com/mcp",
            selected_tool="test_tool",
        )

        captured_tokens: list[str | None] = []

        async def mock_call(
            server_url, tool_name, arguments, authorization=None, input_schema=None
        ):
            captured_tokens.append(authorization)
            return "ok"

        block._call_mcp_tool = mock_call  # type: ignore

        outputs = []
        async for name, data in block.run(input_data, user_id=MOCK_USER_ID):
            outputs.append((name, data))

        assert captured_tokens == [None]
        assert outputs == [("result", "ok")]


@pytest.mark.asyncio
async def test_verification_client_does_not_follow_redirects():
    """A verification probe must not chase a redirect.

    ``Requests`` strips ``Authorization`` when a redirect crosses origins, so
    the target would answer an anonymous request — and a caller asking "was
    this credential accepted?" would read the resulting 401 as a rejection.
    """
    client = MCPClient(
        "https://mcp.example.com/mcp",
        authorization="Bearer secret",
        follow_redirects=False,
    )
    with patch("backend.blocks.mcp.client.Requests") as MockRequests:
        MockRequests.return_value.post = AsyncMock(
            side_effect=RuntimeError("stop here")
        )
        with pytest.raises(RuntimeError):
            await client._send_request("initialize")

    assert MockRequests.return_value.post.call_args.kwargs["allow_redirects"] is False


@pytest.mark.asyncio
async def test_verification_client_does_not_follow_redirects_on_close():
    """The session-closing DELETE carries the token too, so it must not redirect.

    ``close()`` builds its own ``Requests`` with ``_build_headers()`` — which
    includes ``Authorization``. A legacy server that mints an ``Mcp-Session-Id``
    and then answers the DELETE with a cross-host 307 would otherwise receive
    the freshly typed credential.
    """
    client = MCPClient(
        "https://mcp.example.com/mcp",
        authorization="Bearer secret",
        follow_redirects=False,
    )
    client._session_id = "session-abc"

    with patch("backend.blocks.mcp.client.Requests") as MockRequests:
        MockRequests.return_value.delete = AsyncMock()
        await client.close()

    assert MockRequests.return_value.delete.call_args.kwargs["allow_redirects"] is False
