"""The shared revoke-and-delete path behind credential deletion.

The DELETE route and account deletion both go through
`delete_and_revoke_credentials`, so its order matters on its own. It holds a
lease on the credentials while it removes their webhooks, revokes the token
at the provider and then deletes the stored copy.
"""

import asyncio
from contextlib import asynccontextmanager, contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth import get_request_context
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pydantic import SecretStr

from backend.api.features.integrations.router import (
    delete_and_revoke_credentials,
    remove_all_webhooks_for_credentials,
    router,
)
from backend.data.model import APIKeyCredentials, Credentials, OAuth2Credentials
from backend.integrations.providers import ProviderName
from backend.util.exceptions import NeedConfirmation
from backend.util.request import HTTPClientError, HTTPServerError

ROUTER = "backend.api.features.integrations.router"
USER_ID = "user-1"

app = fastapi.FastAPI()
app.include_router(router)
client = fastapi.testclient.TestClient(app)


@pytest.fixture
def authenticated(mock_jwt_user, personal_request_context):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = personal_request_context
    yield
    app.dependency_overrides.clear()


@asynccontextmanager
async def _unlocked(*_args, **_kwargs):
    yield


@pytest.fixture(autouse=True)
def nothing_attached(mocker):
    """No webhooks unless a test adds some; a webhook's graph is locked while
    the credentials go, which these tests hold open."""
    mocker.patch(f"{ROUTER}.get_all_webhooks_by_creds", new=AsyncMock(return_value=[]))
    mocker.patch(f"{ROUTER}.agent_graph_attachment_mutation_barrier", _unlocked)


async def _never_fails() -> None:
    await asyncio.Event().wait()


def _held(manager: MagicMock, creds: Credentials) -> MagicMock:
    """The credentials under the lease the deletion takes: deleting the stored
    copy goes through it, and it is released afterwards."""
    lease = MagicMock(credentials=creds)
    lease.wait_for_failure = _never_fails
    lease.validate = AsyncMock()
    lease.delete = AsyncMock()
    lease.release = AsyncMock()
    manager.acquire_lease = AsyncMock(return_value=lease)
    return lease


def _hook(*, in_use: bool) -> MagicMock:
    """A webhook. In use, it triggers a node of one of the caller's workflows."""
    nodes = [MagicMock(id="node-1", graph_id="graph-1", graph_version=1)]
    return MagicMock(
        id="hook-1",
        organization_id=None,
        team_id=None,
        triggered_nodes=nodes if in_use else [],
        triggered_presets=[],
    )


def _oauth2_cred(provider: str = "github") -> OAuth2Credentials:
    return OAuth2Credentials(
        id="cred-oauth",
        provider=provider,
        title="GitHub",
        access_token=SecretStr("ghp_access_secret"),
        refresh_token=SecretStr("ghp_refresh_secret"),
        scopes=["repo"],
        username="octocat",
    )


@pytest.mark.asyncio
async def test_oauth2_tokens_are_revoked_before_the_stored_copy_is_deleted():
    """Under the lease, so a revocation that raises leaves the copy to retry
    with."""
    creds = _oauth2_cred()
    handler = MagicMock()
    handler.revoke_tokens = AsyncMock(return_value=True)
    with (
        patch(
            f"{ROUTER}.remove_all_webhooks_for_credentials",
            new=AsyncMock(return_value=False),
        ) as remove_webhooks,
        patch(f"{ROUTER}.creds_manager") as manager,
        patch(f"{ROUTER}._get_provider_oauth_handler", return_value=handler),
    ):
        lease = _held(manager, creds)
        order = MagicMock()
        order.attach_mock(handler.revoke_tokens, "revoke_tokens")
        order.attach_mock(lease.delete, "delete")

        done = await delete_and_revoke_credentials(
            USER_ID, creds, ProviderName.GITHUB, force=True
        )

    assert done.revoked is True
    manager.acquire_lease.assert_awaited_once_with(USER_ID, "cred-oauth", refresh=False)
    remove_webhooks.assert_awaited_once_with(USER_ID, creds, True)
    handler.revoke_tokens.assert_awaited_once_with(creds)
    assert [name for name, _, _ in order.mock_calls] == ["revoke_tokens", "delete"]
    lease.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_webhooks_in_use_need_confirmation_and_nothing_is_deleted():
    creds = _oauth2_cred()

    with (
        patch(
            f"{ROUTER}.get_all_webhooks_by_creds",
            new=AsyncMock(return_value=[_hook(in_use=True)]),
        ),
        patch(f"{ROUTER}.webhooks_have_triggers", new=AsyncMock(return_value=True)),
        patch(f"{ROUTER}.creds_manager") as manager,
        patch(f"{ROUTER}._get_provider_oauth_handler") as get_handler,
    ):
        lease = _held(manager, creds)
        with pytest.raises(NeedConfirmation):
            await delete_and_revoke_credentials(
                USER_ID, creds, ProviderName.GITHUB, force=False
            )

    lease.delete.assert_not_awaited()
    get_handler.assert_not_called()
    lease.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_webhook_attached_meanwhile_refuses_and_nothing_is_revoked():
    """Its workflow wasn't locked, as nothing used the login when that was read."""
    creds = _oauth2_cred()
    handler = MagicMock(revoke_tokens=AsyncMock(return_value=True))
    with (
        patch(
            f"{ROUTER}.get_all_webhooks_by_creds",
            new=AsyncMock(side_effect=[[], [_hook(in_use=True)]]),
        ),
        patch(
            f"{ROUTER}.remove_all_webhooks_for_credentials", new=AsyncMock()
        ) as remove_webhooks,
        patch(f"{ROUTER}.creds_manager") as manager,
        patch(f"{ROUTER}._get_provider_oauth_handler", return_value=handler),
    ):
        lease = _held(manager, creds)
        with pytest.raises(fastapi.HTTPException) as refused:
            await delete_and_revoke_credentials(
                USER_ID, creds, ProviderName.GITHUB, force=True
            )

    assert refused.value.status_code == 409
    remove_webhooks.assert_not_awaited()
    handler.revoke_tokens.assert_not_awaited()
    lease.delete.assert_not_awaited()
    lease.release.assert_awaited_once()


@pytest.mark.parametrize(
    "answers, attempts, left",
    [
        ([HTTPServerError("Down", 503), True], 2, False),
        ([TimeoutError(), True], 2, False),
        ([aiohttp.ClientConnectionError(), True], 2, False),
        ([HTTPClientError("Slow down", 429), True], 2, False),
        ([HTTPServerError("Down", 503)] * 2, 2, True),
        ([HTTPClientError("Not yours", 403)], 1, True),
        ([ValueError("Missing base_id")], 1, True),
    ],
)
@pytest.mark.asyncio
async def test_a_webhook_gets_a_second_try_only_if_the_error_may_pass(
    monkeypatch: pytest.MonkeyPatch, answers: list, attempts: int, left: bool
):
    monkeypatch.setattr(f"{ROUTER}.WEBHOOK_REMOVAL_RETRY_DELAY", 0)
    prune = AsyncMock(side_effect=answers)
    with _webhooks_pruned_by(prune, count=1):
        assert (
            await remove_all_webhooks_for_credentials(USER_ID, _oauth2_cred(), True)
            is left
        )
    assert prune.await_count == attempts


@pytest.mark.asyncio
async def test_a_provider_that_hangs_is_tried_again_once_for_all_webhooks(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(f"{ROUTER}.WEBHOOK_REMOVAL_RETRY_DELAY", 0)
    monkeypatch.setattr(f"{ROUTER}.WEBHOOK_REMOVAL_TIMEOUT", 0.01)

    async def hang(*_args: object) -> bool:
        return await asyncio.Event().wait()

    prune = AsyncMock(side_effect=hang)
    with _webhooks_pruned_by(prune, count=3):
        assert await remove_all_webhooks_for_credentials(USER_ID, _oauth2_cred(), True)
    assert prune.await_count == 4


@contextmanager
def _webhooks_pruned_by(prune: AsyncMock, *, count: int):
    hooks = [_hook(in_use=False) for _ in range(count)]
    manager = MagicMock(prune_webhook_if_dangling=prune)
    with (
        patch(f"{ROUTER}.get_all_webhooks_by_creds", new=AsyncMock(return_value=hooks)),
        patch(f"{ROUTER}.unlink_webhook_triggers", new=AsyncMock()),
        patch(f"{ROUTER}.get_webhook_manager", return_value=manager),
    ):
        yield


def _hook_the_provider_refuses_to_delete() -> MagicMock:
    """A repo webhook GitHub answers with a 404 (repo gone) or 403 (admin lost)
    on every attempt."""
    manager = MagicMock()
    manager.prune_webhook_if_dangling = AsyncMock(
        side_effect=HTTPClientError("Not Found", 404)
    )
    return manager


@pytest.mark.parametrize("force", [True, False])
@pytest.mark.asyncio
async def test_a_webhook_the_provider_wont_remove_keeps_no_login_connected(force: bool):
    creds = _oauth2_cred()
    handler = MagicMock()
    handler.revoke_tokens = AsyncMock(return_value=True)
    with (
        patch(
            f"{ROUTER}.get_all_webhooks_by_creds",
            new=AsyncMock(return_value=[_hook(in_use=False)]),
        ),
        patch(f"{ROUTER}.webhooks_have_triggers", new=AsyncMock(return_value=False)),
        patch(f"{ROUTER}.unlink_webhook_triggers", new=AsyncMock()),
        patch(
            f"{ROUTER}.get_webhook_manager",
            return_value=_hook_the_provider_refuses_to_delete(),
        ),
        patch(f"{ROUTER}.creds_manager") as manager,
        patch(f"{ROUTER}._get_provider_oauth_handler", return_value=handler),
    ):
        lease = _held(manager, creds)

        done = await delete_and_revoke_credentials(
            USER_ID, creds, ProviderName.GITHUB, force=force
        )

    assert (done.revoked, done.webhooks_left) == (True, True)
    lease.delete.assert_awaited_once()
    handler.revoke_tokens.assert_awaited_once_with(creds)


@pytest.mark.asyncio
async def test_an_api_key_is_deleted_with_nothing_to_revoke():
    creds = APIKeyCredentials(
        id="cred-key",
        provider="openai",
        title="OpenAI",
        api_key=SecretStr("sk-secret"),
    )
    with (
        patch(
            f"{ROUTER}.remove_all_webhooks_for_credentials",
            new=AsyncMock(return_value=False),
        ),
        patch(f"{ROUTER}.creds_manager") as manager,
        patch(f"{ROUTER}._get_provider_oauth_handler") as get_handler,
    ):
        lease = _held(manager, creds)

        done = await delete_and_revoke_credentials(
            USER_ID, creds, ProviderName.OPENAI, force=False
        )

    assert done.revoked is None
    manager.acquire_lease.assert_awaited_once_with(USER_ID, "cred-key", refresh=False)
    lease.delete.assert_awaited_once()
    get_handler.assert_not_called()


@pytest.mark.asyncio
async def test_device_code_credentials_are_revoked_with_the_device_handler():
    creds = _oauth2_cred(provider="stripe_link")
    device_handler_cls = MagicMock()
    device_handler_cls.return_value.revoke_tokens = AsyncMock(return_value=True)
    with (
        patch(
            f"{ROUTER}.remove_all_webhooks_for_credentials",
            new=AsyncMock(return_value=False),
        ),
        patch(f"{ROUTER}.creds_manager") as manager,
        patch(f"{ROUTER}.DEVICE_HANDLERS_BY_NAME", {"stripe_link": device_handler_cls}),
        patch(f"{ROUTER}._get_provider_oauth_handler") as get_handler,
    ):
        _held(manager, creds)

        done = await delete_and_revoke_credentials(
            USER_ID, creds, ProviderName("stripe_link"), force=True
        )

    assert done.revoked is True
    device_handler_cls.return_value.revoke_tokens.assert_awaited_once_with(creds)
    get_handler.assert_not_called()


@pytest.mark.asyncio
async def test_mcp_credentials_are_revoked_with_a_handler_from_their_metadata():
    creds = _oauth2_cred(provider="mcp")
    handler = MagicMock()
    handler.revoke_tokens = AsyncMock(return_value=False)
    with (
        patch(
            f"{ROUTER}.remove_all_webhooks_for_credentials",
            new=AsyncMock(return_value=False),
        ),
        patch(f"{ROUTER}.creds_manager") as manager,
        patch(f"{ROUTER}.create_mcp_oauth_handler", return_value=handler) as create_mcp,
        patch(f"{ROUTER}._get_provider_oauth_handler") as get_handler,
    ):
        _held(manager, creds)

        done = await delete_and_revoke_credentials(
            USER_ID, creds, ProviderName.MCP, force=True
        )

    assert done.revoked is False
    create_mcp.assert_called_once_with(creds)
    handler.revoke_tokens.assert_awaited_once_with(creds)
    get_handler.assert_not_called()


def test_route_still_asks_for_confirmation_when_webhooks_are_in_use(
    authenticated: None, test_user_id: str
):
    creds = _oauth2_cred()

    with (
        patch(
            f"{ROUTER}.get_all_webhooks_by_creds",
            new=AsyncMock(return_value=[_hook(in_use=True)]),
        ),
        patch(f"{ROUTER}.webhooks_have_triggers", new=AsyncMock(return_value=True)),
        patch(f"{ROUTER}.creds_manager") as manager,
    ):
        manager.store.get_creds_by_id = AsyncMock(return_value=creds)
        lease = _held(manager, creds)

        resp = client.delete("/github/credentials/cred-oauth")

    assert resp.status_code == 200
    assert resp.json() == {
        "deleted": False,
        "need_confirmation": True,
        "message": "Some webhooks linked to these credentials are still in use "
        "by a workflow",
    }
    lease.delete.assert_not_awaited()


def test_route_reports_the_provider_revocation_result(
    authenticated: None, test_user_id: str
):
    creds = _oauth2_cred()
    handler = MagicMock()
    handler.revoke_tokens = AsyncMock(return_value=True)
    with (
        patch(
            f"{ROUTER}.remove_all_webhooks_for_credentials",
            new=AsyncMock(return_value=False),
        ) as remove_webhooks,
        patch(f"{ROUTER}.creds_manager") as manager,
        patch(
            f"{ROUTER}._get_provider_oauth_handler", return_value=handler
        ) as get_handler,
    ):
        manager.store.get_creds_by_id = AsyncMock(return_value=creds)
        lease = _held(manager, creds)

        resp = client.delete("/github/credentials/cred-oauth?force=true")

    assert resp.status_code == 200
    assert resp.json() == {"deleted": True, "revoked": True, "webhooks_left": False}
    remove_webhooks.assert_awaited_once_with(test_user_id, creds, True)
    manager.acquire_lease.assert_awaited_once_with(
        test_user_id, "cred-oauth", refresh=False
    )
    lease.delete.assert_awaited_once()
    get_handler.assert_called_once_with(ProviderName.GITHUB)
    handler.revoke_tokens.assert_awaited_once_with(creds)


def _pasted_mcp_token(metadata: dict) -> OAuth2Credentials:
    """An MCP credential the user pasted (POST /api/mcp/token): stored like an
    OAuth grant, with no refresh token and no OAuth endpoints."""
    return OAuth2Credentials(
        id="cred-mcp",
        provider="mcp",
        title="MCP: api.example.com",
        access_token=SecretStr("Bearer pasted-secret"),
        scopes=[],
        metadata=metadata,
    )


@pytest.mark.parametrize(
    "metadata",
    [
        {"mcp_server_url": "https://api.example.com/mcp", "mcp_auth_scheme": "bearer"},
        {"mcp_server_url": "https://api.example.com/mcp", "mcp_auth_scheme": "basic"},
        # Stored before the scheme was recorded: a bare token, sent as Bearer.
        {"mcp_server_url": "https://api.example.com/mcp"},
    ],
)
def test_route_deletes_a_pasted_mcp_token_with_nothing_to_revoke(
    authenticated: None, test_user_id: str, metadata: dict
):
    # The real handler factory stays in place: it can't build an OAuth handler
    # for a pasted token, and the delete must not need one.
    creds = _pasted_mcp_token(metadata)
    with (
        patch(
            f"{ROUTER}.remove_all_webhooks_for_credentials",
            new=AsyncMock(return_value=False),
        ),
        patch(f"{ROUTER}.creds_manager") as manager,
    ):
        manager.store.get_creds_by_id = AsyncMock(return_value=creds)
        lease = _held(manager, creds)

        resp = client.delete("/mcp/credentials/cred-mcp")

    assert resp.status_code == 200
    assert resp.json() == {"deleted": True, "revoked": None, "webhooks_left": False}
    manager.acquire_lease.assert_awaited_once_with(
        test_user_id, "cred-mcp", refresh=False
    )
    lease.delete.assert_awaited_once()


@pytest.mark.parametrize(
    "oauth_metadata",
    [
        {"mcp_token_url": "https://auth.example.com/token"},
        {"mcp_client_id": "client-1"},
    ],
)
@pytest.mark.asyncio
async def test_an_mcp_oauth_grant_without_a_refresh_token_is_still_revoked(
    oauth_metadata: dict,
):
    # Some servers grant no refresh token: the OAuth metadata, not the refresh
    # token, is what tells the grant apart from a pasted token.
    creds = _pasted_mcp_token(
        {"mcp_server_url": "https://api.example.com/mcp", **oauth_metadata}
    )
    handler = MagicMock()
    handler.revoke_tokens = AsyncMock(return_value=True)
    with (
        patch(
            f"{ROUTER}.remove_all_webhooks_for_credentials",
            new=AsyncMock(return_value=False),
        ),
        patch(f"{ROUTER}.creds_manager") as manager,
        patch(f"{ROUTER}.create_mcp_oauth_handler", return_value=handler) as create_mcp,
    ):
        lease = _held(manager, creds)

        done = await delete_and_revoke_credentials(
            USER_ID, creds, ProviderName.MCP, force=True
        )

    assert done.revoked is True
    lease.delete.assert_awaited_once()
    create_mcp.assert_called_once_with(creds)
    handler.revoke_tokens.assert_awaited_once_with(creds)
