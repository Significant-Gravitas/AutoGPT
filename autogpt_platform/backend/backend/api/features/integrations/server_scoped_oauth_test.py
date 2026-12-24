"""Signing in to a provider whose OAuth lives on each account's own server.

The login takes the server, checks it with the handler's rule and binds a
copy of the handler to it; the state carries it to the callback; the
credential keeps it. Every other provider refuses a server and runs as before.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import fastapi
import fastapi.testclient
import pytest
from pydantic import SecretStr

from backend.api.credential_scope import credential_user_id
from backend.api.features.integrations.router import router
from backend.data.entitlement import enforce_payment_paywall
from backend.data.model import OAuth2Credentials, OAuthState, UserIntegrations
from backend.integrations.oauth.server_scoped import (
    SERVER_METADATA_KEY,
    ServerScopedOAuthHandler,
    bind_server,
)

app = fastapi.FastAPI()
app.include_router(router)
client = fastapi.testclient.TestClient(app, raise_server_exceptions=False)

ROUTER = "backend.api.features.integrations.router"


@pytest.fixture(autouse=True)
def setup_auth(mock_jwt_user):
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    # The user a credential route acts for, and the paywall, read the
    # request's organization from the database, which these tests don't use.
    app.dependency_overrides[credential_user_id] = lambda: mock_jwt_user["user_id"]
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    yield
    app.dependency_overrides.clear()


class _AccountHandler(ServerScopedOAuthHandler):
    """A provider with one server per account, at <name>.example.test."""

    PROVIDER_NAME = "zendesk"
    DEFAULT_SCOPES = ["read"]

    def __init__(self, client_id="id", client_secret="secret", redirect_uri="cb"):
        self.client_id = client_id
        self.client_secret = client_secret
        self.redirect_uri = redirect_uri
        # Shared by every bound copy, so a test sees where the exchange ran.
        self.exchanged_on: list[str] = []

    @classmethod
    def parse_server(cls, server: str) -> str:
        name = server.strip().lower().removesuffix(".example.test")
        if not name.isalnum():
            raise ValueError("Enter your account's name, like yourcompany")
        return f"{name}.example.test"

    def get_login_url(self, scopes, state, code_challenge):
        return f"https://{self.bound_server()}/authorize?state={state}"

    async def exchange_code_for_tokens(self, code, scopes, code_verifier):
        self.exchanged_on.append(self.bound_server())
        return OAuth2Credentials(
            provider="zendesk",
            title=None,
            access_token=SecretStr("token"),
            scopes=scopes,
            username=f"agent@example.com ({self.bound_server()})",
        )

    async def _refresh_tokens(self, credentials):
        return credentials

    async def revoke_tokens(self, credentials):
        return False


def _login(path: str, params: dict, handler=None, existing=None):
    handler = handler or _AccountHandler()
    with (
        patch(f"{ROUTER}._get_provider_oauth_handler", return_value=handler),
        patch(f"{ROUTER}.creds_manager") as manager,
        patch(
            f"{ROUTER}._prepare_scope_upgrade",
            AsyncMock(side_effect=lambda user, provider, cred, scopes: scopes),
        ),
    ):
        manager.store.store_state_token = AsyncMock(return_value=("tok", "pkce"))
        manager.store.get_creds_by_id = AsyncMock(return_value=existing)
        response = client.get(path, params=params)
    return response, manager.store.store_state_token


@pytest.mark.parametrize("typed", ["acme", "ACME.example.test", " acme "])
def test_a_login_signs_in_on_the_named_server_and_keeps_it(typed: str):
    response, store = _login("/zendesk/login", {"server": typed})

    assert response.status_code == 200, response.text
    assert (
        response.json()["login_url"] == "https://acme.example.test/authorize?state=tok"
    )
    assert store.await_args.kwargs["server"] == "acme.example.test"


@pytest.mark.parametrize(
    "params, says",
    [
        ({}, "Enter your account's name"),
        ({"server": ""}, "Enter your account's name"),
        ({"server": "evil.com/x"}, "Enter your account's name"),
    ],
    ids=["missing", "blank", "not-an-account"],
)
def test_a_login_without_a_valid_server_is_refused_before_anything_is_stored(
    params: dict, says: str
):
    response, store = _login("/zendesk/login", params)

    assert response.status_code == 400
    assert says in response.json()["detail"]
    store.assert_not_awaited()


def test_another_provider_refuses_a_server():
    handler = MagicMock()
    response, store = _login("/github/login", {"server": "acme"}, handler)

    assert response.status_code == 400
    assert response.json()["detail"] == "Signing in to github takes no server."
    store.assert_not_awaited()


def test_another_provider_signs_in_as_before():
    handler = MagicMock()
    handler.get_login_url.return_value = "https://github.com/login/oauth/authorize"
    response, store = _login("/github/login", {"scopes": "repo"}, handler)

    assert response.status_code == 200
    assert store.await_args.kwargs["server"] is None
    assert handler.get_login_url.call_args.args[:2] == (["repo"], "tok")


def _existing(server: str | None) -> OAuth2Credentials:
    return OAuth2Credentials(
        id="cred-1",
        provider="zendesk",
        title=None,
        access_token=SecretStr("old"),
        scopes=["read"],
        metadata={SERVER_METADATA_KEY: server} if server else {},
    )


def test_an_upgrade_signs_in_on_its_credentials_server():
    response, store = _login(
        "/zendesk/login",
        {"credential_id": "cred-1", "scopes": "read,write"},
        existing=_existing("acme.example.test"),
    )

    assert response.status_code == 200, response.text
    assert response.json()["login_url"].startswith("https://acme.example.test/")
    assert store.await_args.kwargs["server"] == "acme.example.test"


@pytest.mark.parametrize(
    "server, existing, says",
    [
        ("other", "acme.example.test", "This connection is for acme.example.test"),
        (None, None, "doesn't record its server"),
    ],
    ids=["another-server", "no-server-stored"],
)
def test_an_upgrade_never_moves_to_another_server(server, existing, says):
    params = {"credential_id": "cred-1", **({"server": server} if server else {})}
    response, store = _login("/zendesk/login", params, existing=_existing(existing))

    assert response.status_code == 400
    assert says in response.json()["detail"]
    store.assert_not_awaited()


def test_an_upgrade_of_a_removed_connection_is_the_404_the_connect_step_reads():
    """The scope check answers first, with the 404 the connect step turns
    into asking for the account's address (useOAuthConnect)."""
    with (
        patch(f"{ROUTER}._get_provider_oauth_handler", return_value=_AccountHandler()),
        patch(f"{ROUTER}.creds_manager") as manager,
    ):
        manager.store.store_state_token = AsyncMock(return_value=("tok", "pkce"))
        manager.store.get_creds_by_id = AsyncMock(return_value=None)
        response = client.get("/zendesk/login", params={"credential_id": "cred-1"})

    assert response.status_code == 404
    assert response.json()["detail"] == "Credential to upgrade not found"
    manager.store.store_state_token.assert_not_awaited()


def test_an_upgrade_of_a_connection_removed_after_the_scope_check_stores_nothing():
    response, store = _login("/zendesk/login", {"credential_id": "cred-1"})

    assert response.status_code == 400
    assert "doesn't record its server" in response.json()["detail"]
    store.assert_not_awaited()


def _state(server: str | None) -> OAuthState:
    return OAuthState(
        token="tok",
        provider="zendesk",
        expires_at=9999999999,
        scopes=["read"],
        server=server,
    )


def _callback(handler, state: OAuthState):
    with (
        patch(f"{ROUTER}._get_provider_oauth_handler", return_value=handler),
        patch(f"{ROUTER}.creds_manager") as manager,
        patch(
            f"{ROUTER}._merge_or_create_credential",
            AsyncMock(side_effect=lambda user, provider, creds, cred_id: creds),
        ) as merge,
        patch(f"{ROUTER}.resume_after_reconnect_in_background"),
        patch(f"{ROUTER}.trigger_inbox_discovery_in_background"),
    ):
        manager.store.verify_state_token = AsyncMock(return_value=state)
        response = client.post(
            "/zendesk/callback", json={"code": "code-1", "state_token": "tok"}
        )
    return response, merge


def test_the_callback_exchanges_on_the_states_server_and_keeps_it():
    handler = _AccountHandler()
    response, merge = _callback(handler, _state("acme.example.test"))

    assert response.status_code == 200, response.text
    assert handler.exchanged_on == ["acme.example.test"]
    stored = merge.await_args.args[2]
    assert stored.metadata[SERVER_METADATA_KEY] == "acme.example.test"


def test_a_callback_whose_state_has_no_server_exchanges_nothing():
    handler = _AccountHandler()
    response, merge = _callback(handler, _state(None))

    assert response.status_code == 400
    assert handler.exchanged_on == []
    merge.assert_not_awaited()


def test_the_server_round_trips_through_stored_state():
    stored = UserIntegrations(oauth_states=[_state("acme.example.test")])
    loaded = UserIntegrations.model_validate_json(stored.model_dump_json())
    assert loaded.oauth_states[0].server == "acme.example.test"
    # A state stored before the field existed loads without one.
    legacy = stored.model_dump(mode="json")
    del legacy["oauth_states"][0]["server"]
    assert UserIntegrations.model_validate(legacy).oauth_states[0].server is None


def test_binding_copies_the_handler_and_leaves_the_registrys_unbound():
    handler = _AccountHandler()

    bound, server = bind_server(handler, "zendesk", "acme")

    assert (bound.server, server) == ("acme.example.test", "acme.example.test")
    assert handler.server is None
    with pytest.raises(ValueError, match="takes no server"):
        bind_server(MagicMock(), "github", "acme")
    plain = MagicMock()
    assert bind_server(plain, "github", None) == (plain, None)
