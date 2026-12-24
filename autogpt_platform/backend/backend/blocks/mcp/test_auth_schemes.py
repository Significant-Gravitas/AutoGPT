"""Focused tests for MCP manual authentication schemes."""

import json
import pathlib
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock, patch

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from pydantic import SecretStr

from backend.api.credential_scope import credential_user_id
from backend.api.features.mcp.routes import router
from backend.blocks.mcp.block import TEST_CREDENTIALS_INPUT, MCPToolBlock
from backend.blocks.mcp.client import MCPClient, normalize_mcp_authorization
from backend.blocks.mcp.helpers import mcp_authorization_header
from backend.data.entitlement import enforce_payment_paywall
from backend.data.model import OAuth2Credentials
from backend.executor.utils import _validate_node_input_credentials
from backend.util.request import HTTPClientError

_AUTH_CASES = json.loads(
    (pathlib.Path(__file__).parent / "mcp_auth_cases.json").read_text()
)


@pytest.mark.parametrize(
    "case", _AUTH_CASES["accepted"], ids=lambda case: repr(case["input"])
)
def test_shared_auth_cases_are_normalized_as_the_frontend_reads_them(
    case: dict,
) -> None:
    """Same table as ``frontend/src/lib/mcp-auth.test.ts``."""
    assert normalize_mcp_authorization(case["input"]) == case["canonical"]


@pytest.mark.parametrize(
    "case", _AUTH_CASES["rejectedByBackend"], ids=lambda case: repr(case["input"])
)
def test_shared_auth_cases_that_must_be_rejected(case: dict) -> None:
    with pytest.raises(ValueError):
        normalize_mcp_authorization(case["input"])


def test_mcp_client_sends_the_authorization_it_was_given() -> None:
    for authorization in (
        "Basic cGstbGYtYWJjZA==",
        "Bearer legacy-token",
        "Bearer orgid api-key",
    ):
        client = MCPClient("https://mcp.example.com/mcp", authorization=authorization)
        assert client._build_headers()["Authorization"] == authorization


def test_stored_credential_round_trips_without_double_prefixing() -> None:
    stored = OAuth2Credentials(
        provider="mcp",
        title="MCP: mcp.example.com",
        access_token=SecretStr(normalize_mcp_authorization("orgid api-key")),
        scopes=[],
        metadata={
            "mcp_server_url": "https://mcp.example.com/mcp",
            "mcp_auth_scheme": "bearer",
        },
    )
    client = MCPClient(
        "https://mcp.example.com/mcp",
        authorization=mcp_authorization_header(stored),
    )
    assert client._build_headers()["Authorization"] == "Bearer orgid api-key"


def test_legacy_row_without_scheme_metadata_is_sent_as_bearer() -> None:
    legacy = OAuth2Credentials(
        provider="mcp",
        title="MCP: mcp.example.com",
        access_token=SecretStr("basic auth key"),
        scopes=[],
        metadata={"mcp_server_url": "https://mcp.example.com/mcp"},
    )
    assert mcp_authorization_header(legacy) == "Bearer basic auth key"


def test_mcp_client_omits_auth_when_not_provided() -> None:
    client = MCPClient("https://mcp.example.com/mcp")
    assert "Authorization" not in client._build_headers()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "input_default",
    [{}, {"credentials": TEST_CREDENTIALS_INPUT}],
    ids=["anonymous", "bound-credential"],
)
# A saved MCP Tool step may still carry `credentials_optional`.
@pytest.mark.parametrize(
    "credentials_optional", [False, True], ids=["required", "marked-optional"]
)
async def test_schema_optional_mcp_credentials_do_not_skip_execution(
    input_default: dict, credentials_optional: bool
) -> None:
    """MCP's optional credential must not skip the whole node: a server that
    needs none is the usual case, and the block says when one wants it."""
    node = MagicMock()
    node.id = "mcp-node"
    node.block = MCPToolBlock()
    node.credentials_optional = credentials_optional
    node.input_default = input_default
    graph = MagicMock(nodes=[node])

    errors, nodes_to_skip = await _validate_node_input_credentials(
        graph=graph,
        user_id="test-user-id",
        nodes_input_masks=None,
    )

    assert errors == {}
    assert nodes_to_skip == set()


app = fastapi.FastAPI()
app.include_router(router)
app.dependency_overrides[credential_user_id] = lambda: "test-user-id"
app.dependency_overrides[get_user_id] = lambda: "test-user-id"
# The paywall has its own tests, in backend/api/paywall_routes_test.py.
app.dependency_overrides[enforce_payment_paywall] = lambda: None


@pytest_asyncio.fixture(scope="module")
async def client() -> AsyncGenerator[httpx.AsyncClient, None]:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


@pytest.mark.asyncio(loop_scope="session")
async def test_discover_rejects_empty_explicit_auth_token(
    client: httpx.AsyncClient,
) -> None:
    with patch(
        "backend.api.features.mcp.routes.auto_lookup_mcp_credential",
        new_callable=AsyncMock,
    ) as lookup_credential:
        response = await client.post(
            "/discover-tools",
            json={
                "server_url": "https://mcp.example.com/mcp",
                "auth_token": "",
            },
        )

    assert response.status_code == 422
    lookup_credential.assert_not_awaited()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    ("token", "expected", "scheme"),
    [
        (
            "Authorization: Basic cGstbGYtYWJjZA==",
            "Basic cGstbGYtYWJjZA==",
            "basic",
        ),
        ("orgid api-key", "Bearer orgid api-key", "bearer"),
    ],
)
async def test_store_manual_credential(
    client: httpx.AsyncClient,
    token: str,
    expected: str,
    scheme: str,
) -> None:
    with (
        patch(
            "backend.api.features.mcp.routes.validate_url_host",
            new_callable=AsyncMock,
        ),
        patch("backend.api.features.mcp.routes.creds_manager") as mock_cm,
    ):
        create_credential = AsyncMock()
        mock_cm.store.get_creds_by_provider = AsyncMock(return_value=[])
        mock_cm.create = create_credential

        response = await client.post(
            "/token",
            json={
                "server_url": "https://mcp.example.com/mcp",
                "token": token,
            },
        )

    assert response.status_code == 200
    create_credential.assert_awaited_once()
    create_call = create_credential.await_args
    assert create_call is not None
    created = create_call.args[1]
    assert created.access_token.get_secret_value() == expected
    assert created.metadata["mcp_auth_scheme"] == scheme
    assert response.json()["mcp_auth_scheme"] == scheme


@pytest.mark.asyncio(loop_scope="session")
async def test_store_rejects_header_injection(client: httpx.AsyncClient) -> None:
    with patch(
        "backend.api.features.mcp.routes.validate_url_host",
        new_callable=AsyncMock,
    ) as validate_url_host:
        response = await client.post(
            "/token",
            json={
                "server_url": "https://mcp.example.com/mcp",
                "token": "Bearer token\nX-Evil: injected",
            },
        )

    assert response.status_code == 422
    assert "single line" in response.json()["detail"].lower()
    validate_url_host.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "server_url", ["https://mcp.example.com/mcp", "https://mcp.example.com/mcp/"]
)
async def test_block_uses_the_credential_it_was_given(server_url: str):
    block = MCPToolBlock()
    credentials = OAuth2Credentials(
        provider="mcp",
        title="MCP: mcp.example.com",
        access_token=SecretStr("Basic cWE6YmFzaWM="),
        scopes=[],
        metadata={
            "mcp_server_url": "https://mcp.example.com/mcp",
            "mcp_auth_scheme": "basic",
        },
    )

    with patch.object(block, "_call_mcp_tool", new_callable=AsyncMock) as call_tool:
        call_tool.return_value = "ok"
        outputs = [
            output
            async for output in block.run(
                MCPToolBlock.Input(
                    server_url=server_url,
                    selected_tool="a_tool",
                    tool_arguments={},
                ),
                user_id="test-user-id",
                credentials=credentials,
            )
        ]

    assert call_tool.await_args is not None
    assert call_tool.await_args.kwargs["authorization"] == "Basic cWE6YmFzaWM="
    assert ("result", "ok") in outputs


@pytest.mark.asyncio
async def test_block_without_a_selected_credential_sends_no_authorization():
    block = MCPToolBlock()
    stored = OAuth2Credentials(
        provider="mcp",
        title="MCP: mcp.example.com",
        access_token=SecretStr("Bearer stored-token"),
        scopes=[],
        metadata={
            "mcp_server_url": "https://mcp.example.com/mcp",
            "mcp_auth_scheme": "bearer",
        },
    )

    with (
        patch.object(block, "_call_mcp_tool", new_callable=AsyncMock) as call_tool,
        patch("backend.blocks.mcp.helpers.IntegrationCredentialsManager") as manager,
    ):
        manager.return_value.store.get_creds_by_provider = AsyncMock(
            return_value=[stored]
        )
        call_tool.return_value = "ok"
        outputs = [
            output
            async for output in block.run(
                MCPToolBlock.Input(
                    server_url="https://mcp.example.com/mcp",
                    selected_tool="a_tool",
                    tool_arguments={},
                ),
                user_id="test-user-id",
            )
        ]

    manager.assert_not_called()
    assert call_tool.await_args is not None
    assert call_tool.await_args.kwargs["authorization"] is None
    assert ("result", "ok") in outputs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "metadata",
    [
        {"mcp_server_url": "https://other.example.com/mcp"},
        {"mcp_server_url": "https://mcp.example.com/other"},
        {},
        {"mcp_server_url": None},
    ],
    ids=["other-server", "other-path", "no-server", "null-server"],
)
async def test_block_refuses_a_credential_connected_for_another_server(
    metadata: dict,
):
    block = MCPToolBlock()
    credentials = OAuth2Credentials(
        provider="mcp",
        title="MCP: other.example.com",
        access_token=SecretStr("token"),
        scopes=[],
        metadata=metadata,
    )

    with patch.object(block, "_call_mcp_tool", new_callable=AsyncMock) as call_tool:
        outputs = [
            output
            async for output in block.run(
                MCPToolBlock.Input(
                    server_url="https://mcp.example.com/mcp",
                    selected_tool="a_tool",
                    tool_arguments={},
                ),
                user_id="test-user-id",
                credentials=credentials,
            )
        ]

    call_tool.assert_not_awaited()
    assert [name for name, _ in outputs] == ["error"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, with_credentials, asks_for_credentials",
    [(401, False, True), (403, False, True), (401, True, False), (404, False, False)],
    ids=["401", "403", "401-with-credentials", "404"],
)
async def test_block_asks_for_credentials_when_the_server_requires_them(
    status: int, with_credentials: bool, asks_for_credentials: bool
):
    block = MCPToolBlock()
    credentials = (
        OAuth2Credentials(
            provider="mcp",
            title="MCP: mcp.example.com",
            access_token=SecretStr("token"),
            scopes=[],
            metadata={"mcp_server_url": "https://mcp.example.com/mcp"},
        )
        if with_credentials
        else None
    )

    with patch.object(block, "_call_mcp_tool", new_callable=AsyncMock) as call_tool:
        call_tool.side_effect = HTTPClientError(f"HTTP {status} Error", status)
        outputs = [
            output
            async for output in block.run(
                MCPToolBlock.Input(
                    server_url="https://mcp.example.com/mcp",
                    selected_tool="a_tool",
                    tool_arguments={},
                ),
                user_id="test-user-id",
                credentials=credentials,
            )
        ]

    [(name, message)] = outputs
    assert name == "error"
    assert ("Select credentials for this server" in message) is asks_for_credentials
