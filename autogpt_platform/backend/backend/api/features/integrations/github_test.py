"""GET /github/credentials/{cred_id}/installations: where a user installs the
GitHub App and which accounts already have it, from the caller's own
credential only."""

from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pydantic import SecretStr

from backend.api.credential_scope import credential_user_id
from backend.api.features.integrations.github import install_url, router
from backend.data.entitlement import enforce_payment_paywall
from backend.data.model import APIKeyCredentials, OAuth2Credentials
from backend.integrations.oauth.github import GITHUB_CLIENT_ID_KEY
from backend.integrations.oauth.refresh_failure import OAuthTokenRequestError
from backend.util.request import HTTPClientError

app = fastapi.FastAPI()
app.include_router(router, prefix="/github")
client = fastapi.testclient.TestClient(app)

_MODULE = "backend.api.features.integrations.github"
_CREDS = f"{_MODULE}.creds_manager"
_REQUESTS = f"{_MODULE}.Requests"
_SETTINGS = f"{_MODULE}.Settings"
URL = "/github/credentials/cred-1/installations"


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[credential_user_id] = lambda: mock_jwt_user["user_id"]
    app.dependency_overrides[enforce_payment_paywall] = lambda: None
    yield
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def app_slug():
    with patch(_SETTINGS) as settings:
        settings.return_value.secrets.github_app_slug = "my-autogpt"
        settings.return_value.secrets.github_client_id = "Iv1.mine"
        yield


def _github(
    token: str = "ghu_secret", client_id: str | None = "Iv1.mine"
) -> OAuth2Credentials:
    return OAuth2Credentials(
        id="cred-1",
        provider="github",
        title="GitHub",
        access_token=SecretStr(token),
        scopes=["repo"],
        metadata={GITHUB_CLIENT_ID_KEY: client_id} if client_id else {},
    )


def _answer(
    status: int, payload: dict | None = None, headers: dict | None = None
) -> MagicMock:
    return MagicMock(
        status=status,
        ok=200 <= status < 300,
        json=MagicMock(return_value=payload),
        headers=headers or {},
    )


def _requests(response: MagicMock | Exception) -> MagicMock:
    http = MagicMock()
    if isinstance(response, Exception):
        http.get = AsyncMock(side_effect=response)
    else:
        http.get = AsyncMock(return_value=response)
    return MagicMock(return_value=http)


@pytest.mark.parametrize(
    "slug, expected",
    [
        ("my-autogpt", "https://github.com/apps/my-autogpt/installations/new"),
        ("  /my-autogpt/ ", "https://github.com/apps/my-autogpt/installations/new"),
        ("", None),
        ("  ", None),
    ],
)
def test_install_url_needs_a_slug(slug, expected):
    assert install_url(slug) == expected


def test_lists_where_the_app_is_installed_and_where_to_install_it():
    payload = {
        "installations": [
            {
                "id": 7,
                "account": {"login": "acme"},
                "repository_selection": "selected",
            },
            {"id": 8, "account": {"login": "alice"}, "repository_selection": "all"},
        ]
    }
    with (
        patch(_CREDS) as creds,
        patch(_REQUESTS, _requests(_answer(200, payload))) as r,
    ):
        creds.get = AsyncMock(return_value=_github())
        resp = client.get(URL)

    assert resp.status_code == 200
    assert resp.json() == {
        "install_url": "https://github.com/apps/my-autogpt/installations/new",
        "is_app_connection": True,
        "installations": [
            {"id": 7, "account": "acme", "repository_selection": "selected"},
            {"id": 8, "account": "alice", "repository_selection": "all"},
        ],
    }
    call = r.return_value.get.await_args
    assert call.args[0] == "https://api.github.com/user/installations"
    assert call.kwargs["headers"]["Authorization"] == "Bearer ghu_secret"
    assert "ghu_secret" not in resp.text


def test_a_new_app_user_with_no_installs_gets_the_install_link():
    with (
        patch(_CREDS) as creds,
        patch(_REQUESTS, _requests(_answer(200, {"installations": []}))),
    ):
        creds.get = AsyncMock(return_value=_github())
        resp = client.get(URL)

    assert resp.json()["installations"] == []
    assert resp.json()["install_url"].endswith("/my-autogpt/installations/new")


@pytest.mark.parametrize("token", ["gho_oauth-app-token", "ghp_personal"])
def test_other_tokens_have_no_installs_and_never_call_github(token):
    with patch(_CREDS) as creds, patch(_REQUESTS, _requests(_answer(200, {}))) as r:
        creds.get = AsyncMock(return_value=_github(token))
        resp = client.get(URL)

    assert resp.status_code == 200
    assert resp.json()["is_app_connection"] is False
    assert resp.json()["installations"] == []
    r.return_value.get.assert_not_awaited()


@pytest.mark.parametrize("client_id", ["Iv1.old", None])
def test_another_apps_connection_is_never_offered_this_apps_install_page(client_id):
    """Installing this app would change nothing that connection can reach."""
    with patch(_CREDS) as creds, patch(_REQUESTS, _requests(_answer(200, {}))) as r:
        creds.get = AsyncMock(return_value=_github(client_id=client_id))
        resp = client.get(URL)

    assert resp.status_code == 409
    assert "Connect GitHub again" in resp.json()["detail"]
    r.return_value.get.assert_not_awaited()


def test_an_api_key_is_not_an_app_connection():
    key = APIKeyCredentials(
        id="cred-1", provider="github", title="GitHub", api_key=SecretStr("ghu_x")
    )
    with patch(_CREDS) as creds, patch(_REQUESTS, _requests(_answer(200, {}))) as r:
        creds.get = AsyncMock(return_value=key)
        resp = client.get(URL)

    assert resp.json()["is_app_connection"] is False
    r.return_value.get.assert_not_awaited()


def test_a_server_without_an_app_never_looks_anything_up():
    """The card stays hidden there, so no failed lookup may put an error on it."""
    with (
        patch(_SETTINGS) as settings,
        patch(_CREDS) as creds,
        patch(_REQUESTS, _requests(_answer(502))) as r,
    ):
        settings.return_value.secrets.github_app_slug = ""
        creds.get = AsyncMock(return_value=_github())
        resp = client.get(URL)

    assert resp.status_code == 200
    assert resp.json() == {
        "install_url": None,
        "is_app_connection": False,
        "installations": [],
    }
    creds.get.assert_not_awaited()
    r.return_value.get.assert_not_awaited()


def test_someone_elses_or_another_providers_credential_is_not_found():
    airtable = OAuth2Credentials(
        id="cred-1",
        provider="airtable",
        title="Airtable",
        access_token=SecretStr("ghu_x"),
        scopes=[],
    )
    for found in (None, airtable):
        with patch(_CREDS) as creds, patch(_REQUESTS, _requests(_answer(200, {}))) as r:
            creds.get = AsyncMock(return_value=found)
            resp = client.get(URL)
        assert resp.status_code == 404
        r.return_value.get.assert_not_awaited()


@pytest.mark.parametrize("status, expected", [(401, 409), (403, 409), (500, 502)])
def test_github_errors_say_what_helps(status, expected):
    with patch(_CREDS) as creds, patch(_REQUESTS, _requests(_answer(status))):
        creds.get = AsyncMock(return_value=_github())
        resp = client.get(URL)

    assert resp.status_code == expected
    if expected == 409:
        assert "Reconnect GitHub" in resp.json()["detail"]


@pytest.mark.parametrize(
    "status, headers",
    [
        (429, {}),
        (403, {"retry-after": "30"}),
        (403, {"x-ratelimit-remaining": "0"}),
    ],
)
def test_rate_limits_are_retryable_not_a_reason_to_reconnect(status, headers):
    with (
        patch(_CREDS) as creds,
        patch(_REQUESTS, _requests(_answer(status, headers=headers))),
    ):
        creds.get = AsyncMock(return_value=_github())
        resp = client.get(URL)

    assert resp.status_code == 429
    assert "Reconnect" not in resp.json()["detail"]


@pytest.mark.parametrize("status", [403, 429])
def test_a_throttled_token_refresh_is_retryable(status):
    with patch(_CREDS) as creds:
        creds.get = AsyncMock(side_effect=HTTPClientError("slow down", status))
        resp = client.get(URL)

    assert resp.status_code == 429
    assert "Reconnect" not in resp.json()["detail"]


def test_every_page_of_installations_is_fetched():
    def install(n: int) -> dict:
        return {"id": n, "account": {"login": f"a{n}"}, "repository_selection": "all"}

    first = _answer(
        200, {"total_count": 101, "installations": [install(n) for n in range(100)]}
    )
    second = _answer(200, {"total_count": 101, "installations": [install(100)]})
    http = MagicMock()
    http.get = AsyncMock(side_effect=[first, second])
    with patch(_CREDS) as creds, patch(_REQUESTS, MagicMock(return_value=http)):
        creds.get = AsyncMock(return_value=_github())
        resp = client.get(URL)

    assert resp.status_code == 200
    assert [i["id"] for i in resp.json()["installations"]] == list(range(101))
    pages = [c.kwargs["params"]["page"] for c in http.get.await_args_list]
    assert pages == ["1", "2"]


def test_a_refused_token_refresh_says_to_reconnect():
    with patch(_CREDS) as creds:
        creds.get = AsyncMock(
            side_effect=OAuthTokenRequestError(
                "github", status_code=200, error_code="bad_refresh_token"
            )
        )
        resp = client.get(URL)

    assert resp.status_code == 409
    assert "Reconnect GitHub" in resp.json()["detail"]


def test_a_rotated_client_secret_asks_the_user_to_reconnect():
    with patch(_CREDS) as creds:
        creds.get = AsyncMock(
            side_effect=OAuthTokenRequestError(
                "github",
                status_code=200,
                error_code="incorrect_client_credentials",
            )
        )
        resp = client.get(URL)

    assert resp.status_code == 409
    assert "Reconnect GitHub" in resp.json()["detail"]


def test_github_being_down_is_not_the_users_to_fix():
    with patch(_CREDS) as creds, patch(_REQUESTS, _requests(aiohttp.ClientError())):
        creds.get = AsyncMock(return_value=_github())
        resp = client.get(URL)

    assert resp.status_code == 502
    assert "Reconnect" not in resp.json()["detail"]


def test_only_the_callers_own_connection_is_ever_loaded(test_user_id):
    """Another user's connection id must never resolve: the lookup is keyed by
    the signed-in user, so it comes back empty and GitHub is never called."""
    own = _github()

    async def only_the_owner(user_id: str, cred_id: str, **_):
        return own if user_id == "someone-else" else None

    with patch(_CREDS) as creds, patch(_REQUESTS, _requests(_answer(200, {}))) as r:
        creds.get = AsyncMock(side_effect=only_the_owner)
        resp = client.get(URL)

    assert resp.status_code == 404
    assert creds.get.await_args.args[0] == test_user_id
    assert creds.get.await_args.args[0] != "someone-else"
    r.return_value.get.assert_not_awaited()
    assert "ghu_secret" not in resp.text


def test_listing_installations_checks_the_paywall():
    route = next(r for r in router.routes if r.path.endswith("/installations"))
    assert enforce_payment_paywall in [d.call for d in route.dependant.dependencies]


def test_the_lookup_runs_in_the_callers_organization():
    """An organization-owned connection is only found under the caller's
    organization, so the route must bind it like its sibling routes do."""
    route = next(r for r in router.routes if r.path.endswith("/installations"))
    assert credential_user_id in [d.call for d in route.dependant.dependencies]
