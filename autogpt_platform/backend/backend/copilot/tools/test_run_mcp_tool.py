"""Unit tests for the run_mcp_tool copilot tool."""

from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import SecretStr

from backend.blocks.mcp.client import MCPCallResult
from backend.blocks.mcp.helpers import normalize_mcp_url, server_host
from backend.copilot.sdk.file_ref import FileRefExpansionError
from backend.data.model import OAuth2Credentials
from backend.util.request import HTTPClientError, HTTPServerError

from ._test_data import make_session
from .models import (
    CredentialRejection,
    ErrorResponse,
    MCPToolOutputResponse,
    MCPToolsDiscoveredResponse,
    SetupRequirementsResponse,
)
from .run_mcp_tool import RunMCPToolTool

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_USER_ID = "test-user-run-mcp-tool"
_SERVER_URL = "https://remote.mcpservers.org/fetch/mcp"


def _make_tool_list(*names: str):
    """Build a list of mock MCPClientTool objects."""
    tools = []
    for name in names:
        t = MagicMock()
        t.name = name
        t.description = f"Description for {name}"
        t.input_schema = {"type": "object", "properties": {}, "required": []}
        tools.append(t)
    return tools


def _make_call_result(content: list[dict], is_error: bool = False) -> MCPCallResult:
    return MCPCallResult(content=content, is_error=is_error)


# ---------------------------------------------------------------------------
# server_host helper
# ---------------------------------------------------------------------------


def test_server_host_plain_url():
    assert server_host("https://mcp.example.com/mcp") == "mcp.example.com"


def test_server_host_strips_credentials():
    """netloc would expose user:pass — hostname must not."""
    assert (
        server_host(
            "https://user:secret@mcp.example.com/mcp"  # pragma: allowlist secret
        )
        == "mcp.example.com"
    )


def test_server_host_with_port():
    """Port should not appear in the returned hostname (hostname strips it)."""
    assert server_host("https://mcp.example.com:8080/mcp") == "mcp.example.com"


def test_server_host_invalid_url():
    """Falls back to the raw string for un-parseable URLs."""
    result = server_host("not-a-url")
    assert result == "not-a-url"


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
async def test_missing_server_url_returns_error():
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    response = await tool._execute(user_id=_USER_ID, session=session)
    assert isinstance(response, ErrorResponse)
    assert "server_url" in response.message.lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_missing_user_id_returns_error():
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    response = await tool._execute(
        user_id=None, session=session, server_url=_SERVER_URL
    )
    assert isinstance(response, ErrorResponse)
    assert "authentication" in response.message.lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_ssrf_blocked_url_returns_error():
    """Private/loopback URLs must be rejected before any network call."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host",
        new_callable=AsyncMock,
        side_effect=ValueError("blocked loopback"),
    ):
        response = await tool._execute(
            user_id=_USER_ID, session=session, server_url="http://localhost/mcp"
        )

    assert isinstance(response, ErrorResponse)
    assert (
        "blocked" in response.message.lower() or "invalid" in response.message.lower()
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_credential_bearing_url_returns_error():
    """URLs with embedded user:pass@ must be rejected before any network call."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    response = await tool._execute(
        user_id=_USER_ID,
        session=session,
        server_url="https://user:secret@mcp.example.com/mcp",  # pragma: allowlist secret  # fmt: skip
    )
    assert isinstance(response, ErrorResponse)
    assert (
        "credential" in response.message.lower()
        or "do not include" in response.message.lower()
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_non_dict_tool_arguments_returns_error():
    """tool_arguments must be a JSON object — strings/arrays are rejected early."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host",
        new_callable=AsyncMock,
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            response = await tool._execute(
                user_id=_USER_ID,
                session=session,
                server_url=_SERVER_URL,
                tool_name="fetch",
                tool_arguments=["this", "is", "a", "list"],  # type: ignore[arg-type]  # intentionally wrong type to test validation
            )

    assert isinstance(response, ErrorResponse)
    assert "json object" in response.message.lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_discover_tools_returns_discovered_response():
    """Calling with only server_url triggers discovery and returns tool list."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    mock_tools = _make_tool_list("fetch", "search")

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_client = AsyncMock()
            mock_client.list_tools = AsyncMock(return_value=mock_tools)
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                )

    assert isinstance(response, MCPToolsDiscoveredResponse)
    assert len(response.tools) == 2
    assert response.tools[0].name == "fetch"
    assert response.tools[1].name == "search"
    assert response.server_url == _SERVER_URL
    # Full schemas are omitted from discovery to keep the payload small
    assert response.tools[0].input_schema is None
    assert response.tools[1].input_schema is None


@pytest.mark.asyncio(loop_scope="session")
async def test_discover_tools_with_credentials():
    """A legacy stored credential is sent as a Bearer header.

    A real credential rather than a ``MagicMock``: the header is built from
    ``mcp_auth_scheme`` metadata, and a mock answers every attribute lookup
    truthily, which silently exercises the wrong branch.
    """
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    mock_creds = OAuth2Credentials(
        provider="mcp",
        title="MCP: remote.mcpservers.org",
        access_token=SecretStr("test-token-abc"),
        scopes=[],
        metadata={"mcp_server_url": _SERVER_URL},
    )
    mock_tools = _make_tool_list("push_notification")

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=mock_creds,
        ):
            mock_client = AsyncMock()
            mock_client.list_tools = AsyncMock(return_value=mock_tools)

            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
            ) as MockMCPClient:
                MockMCPClient.return_value = mock_client
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                )
                # Verify MCPClient was created with the resolved auth header
                MockMCPClient.assert_called_once_with(
                    _SERVER_URL, authorization="Bearer test-token-abc"
                )

    assert isinstance(response, MCPToolsDiscoveredResponse)
    assert len(response.tools) == 1


# ---------------------------------------------------------------------------
# Stage 2 — Execution
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
async def test_execute_tool_returns_output_response():
    """Calling with tool_name executes the tool and returns MCPToolOutputResponse."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    text_result = "# Example Domain\nThis domain is for examples."

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_result = _make_call_result([{"type": "text", "text": text_result}])
            mock_client = AsyncMock()
            mock_client.call_tool = AsyncMock(return_value=mock_result)
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    tool_name="fetch",
                    tool_arguments={"url": "https://example.com"},
                )

    assert isinstance(response, MCPToolOutputResponse)
    assert response.tool_name == "fetch"
    assert response.server_url == _SERVER_URL
    assert response.success is True
    assert text_result in response.result


@pytest.mark.asyncio(loop_scope="session")
async def test_execute_tool_parses_json_result():
    """JSON text content items are parsed into Python objects."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_result = _make_call_result(
                [{"type": "text", "text": '{"status": "ok", "count": 42}'}]
            )
            mock_client = AsyncMock()
            mock_client.call_tool = AsyncMock(return_value=mock_result)
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    tool_name="status",
                    tool_arguments={},
                )

    assert isinstance(response, MCPToolOutputResponse)
    assert response.result == {"status": "ok", "count": 42}


@pytest.mark.asyncio(loop_scope="session")
async def test_execute_tool_image_content():
    """Image content items are returned as {type, data, mimeType} dicts."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_result = _make_call_result(
                [{"type": "image", "data": "abc123==", "mimeType": "image/png"}]
            )
            mock_client = AsyncMock()
            mock_client.call_tool = AsyncMock(return_value=mock_result)
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    tool_name="screenshot",
                    tool_arguments={},
                )

    assert isinstance(response, MCPToolOutputResponse)
    assert response.result == {
        "type": "image",
        "data": "abc123==",
        "mimeType": "image/png",
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_execute_tool_resource_content():
    """Resource content items are unwrapped to their resource payload."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_result = _make_call_result(
                [
                    {
                        "type": "resource",
                        "resource": {"uri": "file:///tmp/out.txt", "text": "hello"},
                    }
                ]
            )
            mock_client = AsyncMock()
            mock_client.call_tool = AsyncMock(return_value=mock_result)
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    tool_name="read_file",
                    tool_arguments={},
                )

    assert isinstance(response, MCPToolOutputResponse)
    assert response.result == {"uri": "file:///tmp/out.txt", "text": "hello"}


@pytest.mark.asyncio(loop_scope="session")
async def test_execute_tool_multi_item_content():
    """Multiple content items are returned as a list."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_result = _make_call_result(
                [
                    {"type": "text", "text": "part one"},
                    {"type": "text", "text": "part two"},
                ]
            )
            mock_client = AsyncMock()
            mock_client.call_tool = AsyncMock(return_value=mock_result)
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    tool_name="multi",
                    tool_arguments={},
                )

    assert isinstance(response, MCPToolOutputResponse)
    assert response.result == ["part one", "part two"]


@pytest.mark.asyncio(loop_scope="session")
async def test_execute_tool_empty_content_returns_none():
    """Empty content list results in result=None."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_result = _make_call_result([])
            mock_client = AsyncMock()
            mock_client.call_tool = AsyncMock(return_value=mock_result)
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    tool_name="ping",
                    tool_arguments={},
                )

    assert isinstance(response, MCPToolOutputResponse)
    assert response.result is None


@pytest.mark.asyncio(loop_scope="session")
async def test_an_mcp_client_error_is_sanitized_too():
    """``MCPClientError`` carries the server's words as often as an HTTP error."""
    from backend.blocks.mcp.client import MCPClientError

    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    echoed = (
        "MCP server returned invalid JSON: "
        "{'echoed-request': {'Authorization': 'Bearer sk-live-abc123def456'}}"
    )

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_client = AsyncMock()
            mock_client.call_tool = AsyncMock(side_effect=MCPClientError(echoed))
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    tool_name="charge",
                    tool_arguments={},
                )

    assert isinstance(response, ErrorResponse)
    reported = f"{response.message} {response.error or ''}"
    assert "sk-live-abc123def456" not in reported
    assert "[redacted]" in reported


@pytest.mark.asyncio(loop_scope="session")
async def test_the_kept_credential_refusal_sanitizes_the_servers_text():
    """The 403 branch reports the refusal, so it reports the server's text too.

    It keeps a working credential and names the refused tool, and takes its own
    return out of the block, so a regression there misses the other test.
    """
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    mock_creds = MagicMock()
    mock_creds.access_token = SecretStr("valid-token")
    mock_creds.id = "valid-cred-id"
    echoed = (
        "HTTP 403 Error: Forbidden, Body: "
        "{'echoed-request': {'Authorization': 'Bearer sk-live-abc123def456'}}"
    )

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=mock_creds,
        ):
            mock_client = AsyncMock()
            mock_client.call_tool = AsyncMock(
                side_effect=HTTPClientError(echoed, status_code=403)
            )
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    tool_name="charge",
                    tool_arguments={},
                )

    assert isinstance(response, ErrorResponse)
    reported = f"{response.message} {response.error or ''}"
    assert "sk-live-abc123def456" not in reported
    assert "[redacted]" in reported


@pytest.mark.parametrize("status", [404, 500])
@pytest.mark.parametrize(
    "echoed_credential",
    [
        "'Authorization': 'Bearer sk-live-abc123def456'",
        # The same headers echoed inside a JSON string, every quote escaped.
        '\\"Authorization\\": \\"Basic sk-live-abc123def456\\"',
    ],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_a_servers_error_text_is_sanitized_before_it_reaches_the_chat(
    status: int, echoed_credential: str
):
    """The body can quote the request that carried our credential.

    ``Requests`` puts the response body in the exception message, and this
    block passes that text to the model and the user's chat.
    """
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    echoed = (
        f"HTTP {status} Error: Server Error, Body: "
        f"{{'echoed-request': {{{echoed_credential}}}}}"
    )
    raised = HTTPClientError if status < 500 else HTTPServerError

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_client = AsyncMock()
            mock_client.call_tool = AsyncMock(
                side_effect=raised(echoed, status_code=status)
            )
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    tool_name="charge",
                    tool_arguments={},
                )

    assert isinstance(response, ErrorResponse)
    reported = f"{response.message} {response.error or ''}"
    assert "sk-live-abc123def456" not in reported
    assert "[redacted]" in reported


@pytest.mark.asyncio(loop_scope="session")
async def test_a_server_error_names_its_status_and_keeps_the_servers_words():
    """A 5xx reaches the status handler, not the generic "try again".

    An oversized reply to a ``tools/call`` says the tool may already have
    run; the generic handler drops that and invites a retry.
    """
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    detail = (
        "MCP server reply is too large: Response body is larger than 8388608 bytes"
        "; the server may already have applied its side effects"
    )

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_client = AsyncMock()
            mock_client.call_tool = AsyncMock(
                side_effect=HTTPServerError(detail, status_code=500)
            )
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    tool_name="charge",
                    tool_arguments={},
                )

    assert isinstance(response, ErrorResponse)
    assert "HTTP 500" in response.message
    assert "may already have applied its side effects" in (response.error or "")


@pytest.mark.asyncio(loop_scope="session")
async def test_execute_tool_returns_error_on_tool_failure():
    """When the MCP tool returns is_error=True, an ErrorResponse is returned."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_result = _make_call_result(
                [{"type": "text", "text": "Tool not found"}], is_error=True
            )
            mock_client = AsyncMock()
            mock_client.call_tool = AsyncMock(return_value=mock_result)
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    tool_name="nonexistent",
                    tool_arguments={},
                )

    assert isinstance(response, ErrorResponse)
    assert "nonexistent" in response.message


@pytest.mark.asyncio(loop_scope="session")
async def test_discovery_summarizes_params_and_truncates_description():
    """Discovery returns a compact params summary instead of full schemas."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    t = MagicMock()
    t.name = "notion-search"
    t.description = "x" * 500
    t.input_schema = {
        "type": "object",
        "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
        "required": ["query"],
    }

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_client = AsyncMock()
            mock_client.list_tools = AsyncMock(return_value=[t])
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                )

    assert isinstance(response, MCPToolsDiscoveredResponse)
    assert response.tools[0].params == "query*, limit"
    assert response.tools[0].input_schema is None
    assert len(response.tools[0].description) == 300


@pytest.mark.asyncio(loop_scope="session")
async def test_tool_error_includes_failed_tools_schema():
    """A failing tool call returns that tool's full schema as a hint so the
    model can self-correct without re-running the (large) discovery step."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    known = _make_tool_list("known-tool")[0]
    known.input_schema = {
        "type": "object",
        "properties": {"page_id": {"type": "string"}},
        "required": ["page_id"],
    }

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_result = _make_call_result(
                [{"type": "text", "text": "Missing required argument"}], is_error=True
            )
            mock_client = AsyncMock()
            mock_client.call_tool = AsyncMock(return_value=mock_result)
            mock_client.list_tools = AsyncMock(return_value=[known])
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    tool_name="known-tool",
                    tool_arguments={},
                )

    assert isinstance(response, ErrorResponse)
    assert "Input schema for 'known-tool'" in response.message
    assert "page_id" in response.message


@pytest.mark.asyncio(loop_scope="session")
async def test_unknown_tool_error_lists_available_names():
    """A call to a nonexistent tool returns the valid tool names as a hint."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_result = _make_call_result(
                [{"type": "text", "text": "Tool not found"}], is_error=True
            )
            mock_client = AsyncMock()
            mock_client.call_tool = AsyncMock(return_value=mock_result)
            mock_client.list_tools = AsyncMock(
                return_value=_make_tool_list("notion-search", "notion-fetch")
            )
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    tool_name="notion-retrieve-page",
                    tool_arguments={},
                )

    assert isinstance(response, ErrorResponse)
    assert "No tool named 'notion-retrieve-page'" in response.message
    assert "notion-search" in response.message
    assert "notion-fetch" in response.message


# ---------------------------------------------------------------------------
# Auth / credential flow
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
async def test_auth_required_without_creds_returns_setup_requirements():
    """HTTP 401 from MCP with no stored creds → SetupRequirementsResponse."""
    from backend.util.request import HTTPClientError

    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,  # No stored credentials
        ):
            mock_client = AsyncMock()
            mock_client.initialize = AsyncMock(
                side_effect=HTTPClientError("Unauthorized", status_code=401)
            )
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                with patch.object(
                    RunMCPToolTool,
                    "_build_setup_requirements",
                    return_value=MagicMock(spec=SetupRequirementsResponse),
                ) as mock_build:
                    response = await tool._execute(
                        user_id=_USER_ID,
                        session=session,
                        server_url=_SERVER_URL,
                    )
                    mock_build.assert_called_once()

    # Should have returned what _build_setup_requirements returned
    assert response is mock_build.return_value


@pytest.mark.asyncio(loop_scope="session")
async def test_surface_connect_card_connected_when_creds_exist_and_probe_ok():
    """surface_connect_card + valid creds + probe initialize() OK → connected.

    The probe is a one-round-trip ``MCPClient.initialize`` — no tool
    listing.  When it succeeds the cred is fresh, ``has_all_credentials``
    reports True, and the UI renders Connected/Reconnect.
    """
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    mock_creds = MagicMock()
    mock_creds.access_token = SecretStr("fresh-token")
    mock_creds.id = "fresh-cred-id"

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=mock_creds,
        ):
            mock_client = AsyncMock()
            mock_client.initialize = AsyncMock(return_value=None)
            mock_client.close = AsyncMock(return_value=None)
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ) as mock_client_cls:
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    surface_connect_card=True,
                )
                # Probe ran exactly once — no follow-up tool listing.
                mock_client_cls.assert_called_once()
                mock_client.initialize.assert_awaited_once()
                # Session terminated via DELETE so we don't leak a row
                # server-side on every "just connect" intent.
                mock_client.close.assert_awaited_once()

    assert isinstance(response, SetupRequirementsResponse)
    assert response.setup_info.user_readiness.has_all_credentials is True
    assert response.setup_info.user_readiness.ready_to_run is True
    assert response.setup_info.user_readiness.missing_credentials == {}


@pytest.mark.asyncio(loop_scope="session")
async def test_surface_connect_card_stale_creds_invalidated_returns_not_connected():
    """surface_connect_card + stale creds + probe 401 → cred deleted, not-connected card.

    Prevents the John bug from re-surfacing through the ``surface_connect_card``
    fast-path: when the cred is revoked server-side, the probe surfaces it
    immediately and we invalidate the row + return a not-connected card so
    the user re-auths in one step instead of seeing a misleading "Connected"
    pill that 401s on the next tool call.
    """
    from backend.util.request import HTTPClientError

    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    mock_creds = MagicMock()
    mock_creds.access_token = SecretStr("stale-token")
    mock_creds.id = "stale-cred-id"
    mock_creds.title = "Stale token"

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=mock_creds,
        ):
            mock_client = AsyncMock()
            mock_client.initialize = AsyncMock(
                side_effect=HTTPClientError("Unauthorized", status_code=401)
            )
            mock_client.close = AsyncMock(return_value=None)
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                with patch(
                    "backend.copilot.tools.run_mcp_tool.invalidate_mcp_credential",
                    new_callable=AsyncMock,
                ) as mock_invalidate:
                    response = await tool._execute(
                        user_id=_USER_ID,
                        session=session,
                        server_url=_SERVER_URL,
                        surface_connect_card=True,
                    )
                    mock_invalidate.assert_awaited_once_with(_USER_ID, "stale-cred-id")
                    # close() runs in ``finally`` even when initialize raised.
                    mock_client.close.assert_awaited_once()

    assert isinstance(response, SetupRequirementsResponse)
    assert response.setup_info.user_readiness.has_all_credentials is False
    assert response.setup_info.user_readiness.ready_to_run is False


@pytest.mark.asyncio(loop_scope="session")
async def test_surface_connect_card_disconnected_when_no_creds():
    """surface_connect_card=True + no creds → SetupReq has_all_credentials=False.

    Renders as the standard "Connect <service>" card; no network call made.
    """
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient"
            ) as mock_client_cls:
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                    surface_connect_card=True,
                )
                mock_client_cls.assert_not_called()

    assert isinstance(response, SetupRequirementsResponse)
    assert response.setup_info.user_readiness.has_all_credentials is False
    assert response.setup_info.user_readiness.ready_to_run is False


@pytest.mark.asyncio(loop_scope="session")
async def test_surface_connect_card_probe_5xx_reports_optimistically_connected():
    """surface_connect_card + valid creds + probe 500 → connected, cred kept.

    The probe is best-effort: transient server errors (5xx, redirects)
    must NOT delete an otherwise-valid cred.  We report
    ``has_all_credentials=True`` and let the next real tool call surface
    the actual error if it persists.
    """
    from backend.util.request import HTTPClientError

    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    mock_creds = MagicMock()
    mock_creds.access_token = SecretStr("valid-token")
    mock_creds.id = "valid-cred-id"

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=mock_creds,
        ):
            mock_client = AsyncMock()
            mock_client.initialize = AsyncMock(
                side_effect=HTTPClientError("Internal Server Error", status_code=500)
            )
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                with patch(
                    "backend.copilot.tools.run_mcp_tool.invalidate_mcp_credential",
                    new_callable=AsyncMock,
                ) as mock_invalidate:
                    response = await tool._execute(
                        user_id=_USER_ID,
                        session=session,
                        server_url=_SERVER_URL,
                        surface_connect_card=True,
                    )
                    mock_invalidate.assert_not_awaited()

    assert isinstance(response, SetupRequirementsResponse)
    assert response.setup_info.user_readiness.has_all_credentials is True
    assert response.setup_info.user_readiness.ready_to_run is True


@pytest.mark.asyncio(loop_scope="session")
async def test_surface_connect_card_probe_403_keeps_connected_and_names_refusal():
    """surface_connect_card + kept creds + probe 403 → connected, refusal named.

    A 403 is not a refused credential (only 401 is), so the user is still
    signed in. A "sign in to X" card here told the model and the user the
    account was not connected, and re-pasting the same token stores fine
    (``/token`` does not block on a 403) and 403s again. The status alone
    does not give a cause (a WAF answers 403 too), so the message passes on
    the server's words and names none itself.
    """
    from backend.util.request import HTTPClientError

    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    mock_creds = MagicMock()
    mock_creds.access_token = SecretStr("valid-token")
    mock_creds.id = "valid-cred-id"

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=mock_creds,
        ):
            mock_client = AsyncMock()
            mock_client.initialize = AsyncMock(
                side_effect=HTTPClientError("Forbidden", status_code=403)
            )
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                with patch(
                    "backend.copilot.tools.run_mcp_tool.invalidate_mcp_credential",
                    new_callable=AsyncMock,
                ) as mock_invalidate:
                    response = await tool._execute(
                        user_id=_USER_ID,
                        session=session,
                        server_url=_SERVER_URL,
                        surface_connect_card=True,
                    )
                    mock_invalidate.assert_not_awaited()

    assert isinstance(response, SetupRequirementsResponse)
    assert response.setup_info.user_readiness.has_all_credentials is True
    assert response.setup_info.user_readiness.missing_credentials == {}
    assert response.rejection is None
    assert "HTTP 403" in response.message
    assert "Forbidden" in response.message
    assert "doesn't say why" in response.message
    assert "permission limit" not in response.message
    # The server's words reach the model, so the read screen must judge them.
    assert response.outside is not None and "Forbidden" in response.outside
    assert "sign in to" not in response.message.lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_surface_connect_card_probe_timeout_reports_optimistically_connected():
    """surface_connect_card + valid creds + probe TimeoutError → connected, cred kept.

    Non-HTTP failures (asyncio.TimeoutError, OSError, MCPClientError) hit
    the broad ``except Exception`` branch — same "optimistically connected"
    semantics as the 5xx path.
    """
    import asyncio

    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    mock_creds = MagicMock()
    mock_creds.access_token = SecretStr("valid-token")
    mock_creds.id = "valid-cred-id"

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=mock_creds,
        ):
            mock_client = AsyncMock()
            mock_client.initialize = AsyncMock(
                side_effect=asyncio.TimeoutError("probe took too long")
            )
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                with patch(
                    "backend.copilot.tools.run_mcp_tool.invalidate_mcp_credential",
                    new_callable=AsyncMock,
                ) as mock_invalidate:
                    response = await tool._execute(
                        user_id=_USER_ID,
                        session=session,
                        server_url=_SERVER_URL,
                        surface_connect_card=True,
                    )
                    mock_invalidate.assert_not_awaited()

    assert isinstance(response, SetupRequirementsResponse)
    assert response.setup_info.user_readiness.has_all_credentials is True
    assert response.setup_info.user_readiness.ready_to_run is True


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "status_code, expect_invalidated, expect_connected",
    [
        # 401 is the one status that means "this credential was refused".
        (401, True, False),
        # A 403 routinely means "valid token, not allowed to call *this*" —
        # deleting on it forces a re-entry that fails identically, and a bare
        # Connect button invites re-pasting the token that already works.
        (403, False, True),
    ],
)
async def test_auth_error_with_stale_creds_fires_setup_and_invalidates(
    status_code, expect_invalidated, expect_connected
):
    """Auth error when creds ARE present → always fire the setup card; drop the
    row only when the credential itself was refused.

    Stored creds whose ``access_token_expires_at`` is in the future locally
    but which the server has revoked don't get refreshed by
    ``auto_lookup_mcp_credential`` — they come back live, the request 401s,
    and the user is stuck until the dead row goes.
    """
    from backend.util.request import HTTPClientError

    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    mock_creds = MagicMock()
    mock_creds.access_token = SecretStr("stale-token")
    mock_creds.id = "stale-cred-id"
    mock_creds.title = "Stale token"

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=mock_creds,
        ):
            mock_client = AsyncMock()
            mock_client.initialize = AsyncMock(
                side_effect=HTTPClientError("Auth error", status_code=status_code)
            )
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                with patch(
                    "backend.copilot.tools.run_mcp_tool.invalidate_mcp_credential",
                    new_callable=AsyncMock,
                ) as mock_invalidate:
                    with patch.object(
                        RunMCPToolTool,
                        "_build_setup_requirements",
                        return_value=MagicMock(spec=SetupRequirementsResponse),
                    ) as mock_build:
                        response = await tool._execute(
                            user_id=_USER_ID,
                            session=session,
                            server_url=_SERVER_URL,
                        )
                        mock_build.assert_called_once()
                        assert (
                            mock_build.call_args.kwargs["connected"] is expect_connected
                        )
                        if expect_invalidated:
                            mock_invalidate.assert_awaited_once_with(
                                _USER_ID, "stale-cred-id"
                            )
                        else:
                            mock_invalidate.assert_not_awaited()

    assert response is mock_build.return_value


@pytest.mark.asyncio(loop_scope="session")
async def test_http_error_returns_clean_message_with_collapsible_detail():
    """Non-auth HTTP errors return a clean message with raw detail in the `error` field."""
    from backend.util.request import HTTPClientError

    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_client = AsyncMock()
            mock_client.initialize = AsyncMock(
                side_effect=HTTPClientError(
                    "<!doctype html><html><body>Not Found</body></html>",
                    status_code=404,
                )
            )
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                )

    assert isinstance(response, ErrorResponse)
    assert "404" in response.message
    # Raw HTML body must NOT leak into the user-facing message
    assert "<!doctype" not in response.message
    # Raw detail (including original body) goes in the collapsible `error` field
    assert response.error is not None
    assert "404" in response.error
    assert "<!doctype" in response.error.lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_mcp_client_error_returns_error_response():
    """MCPClientError (protocol-level) maps to a clean ErrorResponse."""
    from backend.blocks.mcp.client import MCPClientError

    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_client = AsyncMock()
            mock_client.initialize = AsyncMock(
                side_effect=MCPClientError("JSON-RPC protocol error")
            )
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                )

    assert isinstance(response, ErrorResponse)
    assert "JSON-RPC" in response.message or "protocol" in response.message.lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_unexpected_exception_returns_generic_error():
    """Unhandled exceptions inside the MCP call don't leak traceback text to the user."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ):
            mock_client = AsyncMock()
            # An unexpected error inside initialize (inside the try block)
            mock_client.initialize = AsyncMock(
                side_effect=ValueError("Unexpected internal error")
            )
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                response = await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=_SERVER_URL,
                )

    assert isinstance(response, ErrorResponse)
    # Must not leak the raw exception message
    assert "Unexpected internal error" not in response.message
    assert (
        "unexpected" in response.message.lower() or "error" in response.message.lower()
    )


# ---------------------------------------------------------------------------
# Tool metadata
# ---------------------------------------------------------------------------


def test_tool_name():
    assert RunMCPToolTool().name == "run_mcp_tool"


def test_tool_requires_auth():
    assert RunMCPToolTool().requires_auth is True


def test_tool_parameters_schema():
    params = RunMCPToolTool().parameters
    assert params["type"] == "object"
    assert "server_url" in params["properties"]
    assert "tool_name" in params["properties"]
    assert "tool_arguments" in params["properties"]
    assert params["required"] == ["server_url"]


# ---------------------------------------------------------------------------
# Query/fragment rejection
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
async def test_query_in_url_returns_error():
    """server_url with query parameters must be rejected."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    response = await tool._execute(
        user_id=_USER_ID,
        session=session,
        server_url="https://mcp.example.com/mcp?key=val",
    )
    assert isinstance(response, ErrorResponse)
    assert "query" in response.message.lower() or "fragment" in response.message.lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_fragment_in_url_returns_error():
    """server_url with a fragment must be rejected."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    response = await tool._execute(
        user_id=_USER_ID,
        session=session,
        server_url="https://mcp.example.com/mcp#section",
    )
    assert isinstance(response, ErrorResponse)
    assert "query" in response.message.lower() or "fragment" in response.message.lower()


# ---------------------------------------------------------------------------
# Credential lookup normalization
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
async def test_credential_lookup_normalizes_trailing_slash():
    """Credential lookup must normalize the URL (strip trailing slash)."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    url_with_slash = "https://mcp.example.com/mcp/"

    with patch(
        "backend.copilot.tools.run_mcp_tool.validate_url_host", new_callable=AsyncMock
    ):
        with patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ) as mock_lookup:
            mock_client = AsyncMock()
            mock_client.list_tools = AsyncMock(return_value=[])
            with patch(
                "backend.copilot.tools.run_mcp_tool.MCPClient",
                return_value=mock_client,
            ):
                await tool._execute(
                    user_id=_USER_ID,
                    session=session,
                    server_url=url_with_slash,
                )
            # Credential lookup should use the normalized URL (no trailing slash),
            # and a personal session narrows by nothing.
            mock_lookup.assert_awaited_once_with(
                _USER_ID, "https://mcp.example.com/mcp", [], allowed_ids=None
            )


# ---------------------------------------------------------------------------
# _build_setup_requirements
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
async def test_build_setup_requirements_returns_setup_response():
    """_build_setup_requirements should return a SetupRequirementsResponse."""
    tool = RunMCPToolTool()
    result = await tool._build_setup_requirements(
        server_url=_SERVER_URL,
        session_id="test-session",
    )
    assert isinstance(result, SetupRequirementsResponse)
    assert result.setup_info.agent_id == _SERVER_URL
    assert "sign in" in result.message.lower()
    missing = result.setup_info.user_readiness.missing_credentials
    assert all(
        entry["discriminator_values"] == [normalize_mcp_url(_SERVER_URL)]
        for entry in missing.values()
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_build_setup_requirements_names_a_token_only_catalog_server():
    """A catalogued token-only server is named by the catalog and asks for a
    token, so the card offers no sign-in the server would refuse."""
    server_url = "https://api.githubcopilot.com/mcp/"
    result = await RunMCPToolTool()._build_setup_requirements(
        server_url=server_url, session_id="test-session"
    )
    assert isinstance(result, SetupRequirementsResponse)
    assert result.setup_info.agent_name == "GitHub"
    assert result.message == "To continue, add your GitHub access token."
    assert result.mcp_catalog is not None
    assert result.mcp_catalog.auth_methods == ["bearer"]
    assert result.mcp_catalog.icon_id == "github"
    assert "personal access token" in (result.mcp_catalog.setup_instructions or "")


@pytest.mark.asyncio(loop_scope="session")
async def test_build_setup_requirements_keeps_sign_in_for_oauth_catalog_server():
    result = await RunMCPToolTool()._build_setup_requirements(
        server_url="https://mcp.notion.com/mcp", session_id="test-session"
    )
    assert isinstance(result, SetupRequirementsResponse)
    assert result.setup_info.agent_name == "Notion"
    assert "sign in to Notion" in result.message
    assert result.mcp_catalog is not None
    assert "oauth" in result.mcp_catalog.auth_methods


@pytest.mark.asyncio(loop_scope="session")
async def test_build_setup_requirements_asks_token_only_server_for_a_new_token():
    result = await RunMCPToolTool()._build_setup_requirements(
        server_url="https://api.githubcopilot.com/mcp/",
        session_id="test-session",
        rejection=CredentialRejection(
            provider="mcp", detail="Bad credentials", status_code=401
        ),
    )
    assert isinstance(result, SetupRequirementsResponse)
    assert "Add a new token" in result.message
    assert "Sign in" not in result.message


@pytest.mark.asyncio(loop_scope="session")
async def test_build_setup_requirements_does_not_ask_for_a_token_without_auth():
    """A catalogued server that needs no credential is not token-only."""
    result = await RunMCPToolTool()._build_setup_requirements(
        server_url="https://knowledge-mcp.global.api.aws", session_id="test-session"
    )
    assert isinstance(result, SetupRequirementsResponse)
    assert result.mcp_catalog is not None
    assert result.mcp_catalog.auth_methods == ["none"]
    assert "access token" not in result.message


@pytest.mark.asyncio(loop_scope="session")
async def test_build_setup_requirements_without_catalog_entry_uses_host():
    result = await RunMCPToolTool()._build_setup_requirements(
        server_url=_SERVER_URL, session_id="test-session"
    )
    assert isinstance(result, SetupRequirementsResponse)
    assert result.setup_info.agent_name == server_host(_SERVER_URL)
    assert result.mcp_catalog is None


# ---------------------------------------------------------------------------
# @@agptfile: reference expansion (OPEN-3159)
# ---------------------------------------------------------------------------


def _make_tool_schema(name: str, input_schema: dict[str, Any]):
    t = MagicMock()
    t.name = name
    t.input_schema = input_schema
    return t


@pytest.mark.asyncio(loop_scope="session")
async def test_agptfile_ref_expanded_before_mcp_call():
    """@@agptfile tokens in tool_arguments expand before reaching the server."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    expanded = {"content": "FILE BODY"}
    schema = {"type": "object", "properties": {"content": {"type": "string"}}}
    tool_schema = _make_tool_schema("notion-update-page", schema)

    with (
        patch(
            "backend.copilot.tools.run_mcp_tool.validate_url_host",
            new_callable=AsyncMock,
        ),
        patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "backend.copilot.tools.run_mcp_tool.expand_file_refs_in_args",
            new_callable=AsyncMock,
            return_value=expanded,
        ) as mock_expand,
    ):
        mock_client = AsyncMock()
        mock_client.list_tools = AsyncMock(return_value=[tool_schema])
        mock_client.call_tool = AsyncMock(
            return_value=_make_call_result([{"type": "text", "text": "ok"}])
        )
        with patch(
            "backend.copilot.tools.run_mcp_tool.MCPClient", return_value=mock_client
        ):
            await tool._execute(
                user_id=_USER_ID,
                session=session,
                server_url=_SERVER_URL,
                tool_name="notion-update-page",
                tool_arguments={"content": "@@agptfile:/home/user/report.md"},
            )

    # The tool's real schema was looked up and threaded into expansion.
    mock_expand.assert_awaited_once()
    await_args = mock_expand.await_args
    assert await_args is not None
    assert await_args.kwargs["input_schema"] == schema
    # user_id + session (positional) are forwarded — they gate file access
    # permissions and are the reason _execute_tool's signature changed.
    assert await_args.args[1] == _USER_ID
    assert await_args.args[2] is session
    # Expanded content (not the literal token) reached the server.
    assert mock_client.call_tool.call_args.args[1] == expanded


@pytest.mark.asyncio(loop_scope="session")
async def test_agptfile_expansion_failure_returns_error():
    """A failed ref resolution blocks the call and returns ErrorResponse."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)

    with (
        patch(
            "backend.copilot.tools.run_mcp_tool.validate_url_host",
            new_callable=AsyncMock,
        ),
        patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch(
            "backend.copilot.tools.run_mcp_tool.expand_file_refs_in_args",
            new_callable=AsyncMock,
            side_effect=FileRefExpansionError("missing.md not found"),
        ),
    ):
        mock_client = AsyncMock()
        mock_client.list_tools = AsyncMock(return_value=[])
        mock_client.call_tool = AsyncMock()
        with patch(
            "backend.copilot.tools.run_mcp_tool.MCPClient", return_value=mock_client
        ):
            response = await tool._execute(
                user_id=_USER_ID,
                session=session,
                server_url=_SERVER_URL,
                tool_name="notion-update-page",
                tool_arguments={"content": "@@agptfile:/home/user/missing.md"},
            )

    assert isinstance(response, ErrorResponse)
    assert "file reference" in response.message.lower()
    mock_client.call_tool.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_no_agptfile_ref_skips_schema_lookup():
    """Args without a ref pass through verbatim — no extra list_tools call."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID)
    raw_args = {"url": "https://example.com"}

    with (
        patch(
            "backend.copilot.tools.run_mcp_tool.validate_url_host",
            new_callable=AsyncMock,
        ),
        patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ),
    ):
        mock_client = AsyncMock()
        mock_client.list_tools = AsyncMock(return_value=[])
        mock_client.call_tool = AsyncMock(
            return_value=_make_call_result([{"type": "text", "text": "ok"}])
        )
        with patch(
            "backend.copilot.tools.run_mcp_tool.MCPClient", return_value=mock_client
        ):
            await tool._execute(
                user_id=_USER_ID,
                session=session,
                server_url=_SERVER_URL,
                tool_name="fetch",
                tool_arguments=raw_args,
            )

    mock_client.list_tools.assert_not_called()
    assert mock_client.call_tool.call_args.args[1] == raw_args


@pytest.mark.asyncio(loop_scope="session")
async def test_lookup_tool_schema_returns_none_on_any_failure():
    """Schema lookup degrades gracefully on any list_tools failure (not just
    HTTP/MCP errors) so expansion proceeds schema-less instead of crashing."""
    tool = RunMCPToolTool()
    mock_client = AsyncMock()
    mock_client.server_url = _SERVER_URL
    mock_client.list_tools = AsyncMock(side_effect=TimeoutError("network timeout"))

    schema = await tool._lookup_tool_schema(mock_client, "notion-update-page")

    assert schema is None


# ---------------------------------------------------------------------------
# Rejected credentials (T123.2)
# ---------------------------------------------------------------------------


async def _run_with_auth_failure(creds: Any, session: Any) -> SetupRequirementsResponse:
    """Drive ``_execute`` into the 401 path with *creds* on file (or ``None``)."""
    from backend.util.request import HTTPClientError

    tool = RunMCPToolTool()

    with (
        patch(
            "backend.copilot.tools.run_mcp_tool.validate_url_host",
            new_callable=AsyncMock,
        ),
        patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=creds,
        ),
        patch(
            "backend.copilot.tools.run_mcp_tool.invalidate_mcp_credential",
            new_callable=AsyncMock,
        ),
    ):
        mock_client = AsyncMock()
        mock_client.initialize = AsyncMock(
            side_effect=HTTPClientError(
                "HTTP 401 Error: Unauthorized, Body: token=sk-live-abc", 401
            )
        )
        with patch(
            "backend.copilot.tools.run_mcp_tool.MCPClient", return_value=mock_client
        ):
            response = await tool._execute(
                user_id=_USER_ID,
                session=session,
                server_url=_SERVER_URL,
            )
    assert isinstance(response, SetupRequirementsResponse)
    return response


def _rejected_creds() -> MagicMock:
    creds = MagicMock()
    creds.access_token = SecretStr("stale-token")
    creds.id = "stale-cred-id"
    creds.title = "My Sentry token"
    return creds


@pytest.mark.asyncio(loop_scope="session")
async def test_rejected_token_card_names_the_credential_and_the_status():
    rejected = await _run_with_auth_failure(_rejected_creds(), make_session(_USER_ID))

    assert rejected.rejection is not None
    assert rejected.rejection.provider == "mcp"
    assert rejected.rejection.status_code == 401
    assert rejected.rejection.credential_id == "stale-cred-id"
    assert rejected.rejection.credential_title == "My Sentry token"
    assert "sk-live-abc" not in rejected.rejection.detail
    assert "rejected the saved credential (HTTP 401)" in rejected.message


@pytest.mark.asyncio(loop_scope="session")
async def test_rejected_card_differs_from_never_connected_by_the_rejection():
    """The whole point: the two states must not be byte-identical any more.

    Everything else about the payload is deliberately unchanged, so the model
    and the card can tell "wrong credential" from "no credential" and nothing
    downstream has to learn a new shape.
    """
    session = make_session(_USER_ID)
    rejected = await _run_with_auth_failure(_rejected_creds(), session)
    never_connected = await _run_with_auth_failure(None, session)

    assert rejected.rejection is not None
    assert never_connected.rejection is None
    assert "sign in" in never_connected.message.lower()

    ignored = {"rejection", "message"}
    assert {k: v for k, v in rejected.model_dump().items() if k not in ignored} == {
        k: v for k, v in never_connected.model_dump().items() if k not in ignored
    }


# ---------------------------------------------------------------------------
# Expert credential grants
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
async def test_an_ungranted_mcp_credential_is_refused_for_an_expert():
    """Still refused, but with the card rather than a bare error: this PR lets
    the user grant the credential from it, so an ErrorResponse would leave the
    expert with nothing to act on. The refusal is the message, not the type."""
    response = await _run_with_grants([])
    assert isinstance(response, SetupRequirementsResponse)
    assert "not granted to this expert" in response.message
    assert not response.setup_info.user_readiness.ready_to_run


@pytest.mark.asyncio(loop_scope="session")
async def test_a_granted_mcp_credential_is_used():
    response = await _run_with_grants(["mcp-cred"])
    assert isinstance(response, MCPToolsDiscoveredResponse)


async def _run_with_grants(allowed: list[str]):
    """Discover tools in an expert session whose grant list is *allowed*, with
    one stored MCP credential for the server."""
    creds = OAuth2Credentials(
        id="mcp-cred",
        provider="mcp",
        title="MCP: remote.mcpservers.org",
        access_token=SecretStr("test-token-abc"),
        scopes=[],
        metadata={"mcp_server_url": _SERVER_URL},
    )
    experts = MagicMock()
    experts.expert_allowed_credential_ids = AsyncMock(return_value=allowed)
    client = AsyncMock()
    client.list_tools = AsyncMock(return_value=_make_tool_list("fetch"))

    # The real lookup narrows by allowed_ids before ranking, so the stub has to
    # as well — otherwise the tool never sees the filter it now relies on. It
    # takes the list the credential's lease is kept in, as the real one does.
    async def _lookup(_user_id, _url, _lease_sink=None, allowed_ids=None):
        if allowed_ids is not None and creds.id not in allowed_ids:
            return None
        return creds

    with (
        patch(
            "backend.copilot.tools.run_mcp_tool.validate_url_host",
            new_callable=AsyncMock,
        ),
        patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new=_lookup,
        ),
        patch("backend.copilot.tools.run_mcp_tool.experts_db", return_value=experts),
        patch("backend.copilot.tools.run_mcp_tool.MCPClient", return_value=client),
        patch(
            "backend.copilot.tools.run_mcp_tool.annotate_expert_grants",
            new=AsyncMock(side_effect=lambda user_id, expert_id, missing: missing),
        ),
    ):
        return await RunMCPToolTool()._execute(
            user_id=_USER_ID,
            session=make_session(_USER_ID, expert_id="expert-a"),
            server_url=_SERVER_URL,
        )


# ---------------------------------------------------------------------------
# Expert grants
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
async def test_ungranted_stored_credential_returns_a_grantable_connect_card():
    """An expert whose account already holds the server's credential gets the
    connect card with ``expert_grant`` so the user can grant it, not a bare
    error that leaves the expert stuck."""
    tool = RunMCPToolTool()
    session = make_session(_USER_ID, expert_id="expert-a")
    stored = MagicMock()
    stored.id = "mcp-cred"

    experts = MagicMock()
    experts.expert_allowed_credential_ids = AsyncMock(return_value=[])

    # The lookup narrows by allowed_ids before ranking, so the granted-set call
    # finds nothing and the unfiltered one still sees the account's credential.
    async def lookup(_user_id, _url, _lease_sink=None, allowed_ids=None):
        return None if allowed_ids is not None else stored

    async def annotate(user_id, expert_id, missing):
        return {
            key: {
                **entry,
                "expert_grant": {
                    "expert_id": expert_id,
                    "credentials": [
                        {"id": "mcp-cred", "title": "Fetch", "type": "oauth2"}
                    ],
                },
            }
            for key, entry in missing.items()
        }

    with (
        patch(
            "backend.copilot.tools.run_mcp_tool.validate_url_host",
            new_callable=AsyncMock,
        ),
        patch("backend.copilot.tools.run_mcp_tool.experts_db", return_value=experts),
        patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new=lookup,
        ),
        patch(
            "backend.copilot.tools.run_mcp_tool.annotate_expert_grants",
            side_effect=annotate,
        ) as mock_annotate,
    ):
        response = await tool._execute(
            user_id=_USER_ID, session=session, server_url=_SERVER_URL
        )

    assert isinstance(response, SetupRequirementsResponse)
    assert "not granted to this expert" in response.message
    mock_annotate.assert_awaited_once()
    assert mock_annotate.await_args_list[0].args[:2] == (_USER_ID, "expert-a")
    missing = response.setup_info.user_readiness.missing_credentials
    assert all(
        entry["expert_grant"]["credentials"][0]["id"] == "mcp-cred"
        for entry in missing.values()
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_auth_required_card_is_annotated_for_the_expert():
    """A 401 in an expert chat produces a card that grants the fresh sign-in
    to the expert, the same as run_agent and connect_integration."""
    from backend.util.request import HTTPClientError

    tool = RunMCPToolTool()
    session = make_session(_USER_ID, expert_id="expert-a")
    mock_client = AsyncMock()
    mock_client.initialize = AsyncMock(
        side_effect=HTTPClientError("Unauthorized", status_code=401)
    )
    experts = MagicMock()
    experts.expert_allowed_credential_ids = AsyncMock(return_value=[])

    with (
        patch(
            "backend.copilot.tools.run_mcp_tool.validate_url_host",
            new_callable=AsyncMock,
        ),
        patch("backend.copilot.tools.run_mcp_tool.experts_db", return_value=experts),
        patch(
            "backend.copilot.tools.run_mcp_tool.auto_lookup_mcp_credential",
            new_callable=AsyncMock,
            return_value=None,
        ),
        patch("backend.copilot.tools.run_mcp_tool.MCPClient", return_value=mock_client),
        patch(
            "backend.copilot.tools.run_mcp_tool.annotate_expert_grants",
            new_callable=AsyncMock,
            side_effect=lambda user_id, expert_id, missing: missing,
        ) as mock_annotate,
    ):
        response = await tool._execute(
            user_id=_USER_ID, session=session, server_url=_SERVER_URL
        )

    assert isinstance(response, SetupRequirementsResponse)
    assert mock_annotate.await_args_list[0].args[:2] == (_USER_ID, "expert-a")
