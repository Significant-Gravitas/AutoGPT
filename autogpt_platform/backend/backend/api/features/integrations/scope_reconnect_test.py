"""A scope reconnect requests the whole set, and a narrow re-grant is not success.

2026-09-16: the GitHub credential lacked read:org, the bot prompted a
reconnect, the new grant still lacked it, and the loop repeated. These tests
walk that loop through the real login route, code exchange and credential
merge, with only the provider's side mocked.
"""

import asyncio
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import parse_qs, urlparse

import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth import get_request_context
from pydantic import SecretStr

from backend.api.features.integrations import router as router_module
from backend.api.features.integrations.router import (
    _exchange_code_for_credentials,
    _merge_or_create_credential,
    router,
)
from backend.blocks.linear._oauth import LinearOAuthHandler
from backend.copilot.tools.credential_gaps import (
    annotate_credential_gaps,
    find_credential_gap,
)
from backend.data.model import CredentialsFieldInfo, CredentialsType, OAuth2Credentials
from backend.integrations.oauth.github import (
    GITHUB_CLIENT_ID_KEY,
    GitHubOAuthHandler,
)
from backend.integrations.oauth.refresh_failure import (
    RECONNECT_REQUIRED_KEY,
    reconnect_required,
)
from backend.integrations.providers import ProviderName
from backend.util.background import _background_tasks

app = fastapi.FastAPI()
app.include_router(router)
client = fastapi.testclient.TestClient(app)

CLIENT = ("client-id", "client-secret", "https://localhost/callback")
# A token no log line holds by chance.
REPLACED = "replaced-token-5d1c7e"


@pytest.fixture(autouse=True)
def setup_auth(mock_jwt_user, personal_request_context):
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = personal_request_context
    yield
    app.dependency_overrides.clear()


class FakeCredsManager:
    """The router's credentials manager over an in-memory list."""

    def __init__(self, creds: list[OAuth2Credentials]):
        self.creds = {c.id: c for c in creds}
        self.store = MagicMock()
        self.store.get_creds_by_id = AsyncMock(
            side_effect=lambda _user, cred_id: self.creds.get(cred_id)
        )
        self.store.get_creds_by_provider = AsyncMock(
            side_effect=lambda _user, provider: [
                c for c in self.creds.values() if c.provider == provider
            ]
        )
        self.store.store_state_token = AsyncMock(return_value=("state-1", None))

    async def update(self, _user: str, updated: OAuth2Credentials) -> OAuth2Credentials:
        replaced, self.creds[updated.id] = self.creds[updated.id], updated
        return replaced

    async def create(self, _user: str, created: OAuth2Credentials) -> None:
        self.creds[created.id] = created


def github(
    scopes: list[str], *, cred_id: str = "gh-1", metadata: dict | None = None
) -> OAuth2Credentials:
    return OAuth2Credentials(
        id=cred_id,
        provider="github",
        title="alice's github",
        username="alice",
        access_token=SecretStr("at"),
        scopes=scopes,
        metadata=metadata or {},
    )


def requirement(provider: str, scopes: set[str]) -> CredentialsFieldInfo:
    return CredentialsFieldInfo[ProviderName, CredentialsType](
        credentials_provider=frozenset([ProviderName(provider)]),
        credentials_types=frozenset(["oauth2"]),
        credentials_scopes=frozenset(scopes),
    )


def card_scopes(existing: OAuth2Credentials, need: CredentialsFieldInfo) -> list[str]:
    """The scopes a setup card built for *need* asks the login to request."""
    annotated, _ = annotate_credential_gaps(
        [existing],
        {"credentials": need},
        {"credentials": {"scopes": sorted(need.required_scopes or [])}},
    )
    return annotated["credentials"]["scopes"]


def login_scopes(provider: str, handler, scopes: list[str]) -> set[str]:
    """Scopes on the provider login URL the real login route builds."""
    with patch.object(
        router_module, "_get_provider_oauth_handler", return_value=handler
    ), patch.object(router_module, "creds_manager", FakeCredsManager([])), patch(
        "backend.api.features.integrations.router.product_analytics"
    ):
        response = client.get(f"/{provider}/login", params={"scopes": ",".join(scopes)})
    assert response.status_code == 200, response.text
    scope = parse_qs(urlparse(response.json()["login_url"]).query)["scope"][0]
    return {s for s in scope.replace(",", " ").split(" ") if s}


def test_github_reconnect_login_requests_read_org_and_keeps_repo():
    scopes = card_scopes(github(["repo"]), requirement("github", {"read:org"}))

    requested = login_scopes("github", GitHubOAuthHandler(*CLIENT), scopes)

    assert requested == {"repo", "read:org"}


def test_linear_reconnect_login_requests_comments_create_and_keeps_the_grant():
    linear = github(["read", "write", "issues:create"]).model_copy(
        update={"provider": "linear", "id": "lin-1"}
    )
    scopes = card_scopes(linear, requirement("linear", {"comments:create"}))

    requested = login_scopes("linear", LinearOAuthHandler(*CLIENT), scopes)

    assert requested == {"read", "write", "issues:create", "comments:create"}


@pytest.mark.asyncio
async def test_a_reconnect_that_returns_the_same_narrow_scopes_is_not_success():
    existing = github(["repo"])
    need = requirement("github", {"repo", "read:org"})
    manager = FakeCredsManager([existing])
    state = MagicMock(scopes=card_scopes(existing, need), code_verifier=None)
    # The user approves, but the provider hands back the same narrow grant.
    handler = MagicMock()
    handler.handle_default_scopes = lambda scopes: scopes
    handler.exchange_code_for_tokens = AsyncMock(
        return_value=github(["repo"], cred_id="gh-new")
    )

    with patch.object(router_module, "creds_manager", manager), patch(
        "backend.api.features.integrations.router.report_credential_failure"
    ) as reported:
        granted = await _exchange_code_for_credentials(
            handler, ProviderName.GITHUB, "code", state
        )
        stored = await _merge_or_create_credential(
            "user-1", ProviderName.GITHUB, granted, None
        )

    reported.assert_called_once()
    assert reported.call_args.args[2] == "granted_scopes_narrower"
    # Nothing downstream may now treat the account as ready: the card built
    # from what is stored still names the missing scope.
    gap = find_credential_gap(list(manager.creds.values()), need)
    assert gap is not None and gap.missing_scopes == ["read:org"]
    assert "read:org" not in stored.scopes


@pytest.mark.asyncio
async def test_a_reconnect_that_grants_the_scope_closes_the_gap_and_clears_the_marker():
    dead = github(
        ["repo"],
        metadata={RECONNECT_REQUIRED_KEY: {"error_code": "invalid_grant"}},
    )
    need = requirement("github", {"repo", "read:org"})
    manager = FakeCredsManager([dead])

    with patch.object(router_module, "creds_manager", manager):
        stored = await _merge_or_create_credential(
            "user-1",
            ProviderName.GITHUB,
            github(["repo", "read:org"], cred_id="gh-new"),
            None,
        )

    # Merged in place into the credential the card pointed at.
    assert stored.id == "gh-1"
    assert reconnect_required(stored) is None
    assert find_credential_gap(list(manager.creds.values()), need) is None


def _with_token(value: str, provider: str = "github") -> OAuth2Credentials:
    return github(["repo"]).model_copy(
        update={"provider": provider, "access_token": SecretStr(value)}
    )


def _ended(revoke: AsyncMock) -> list[str]:
    """The tokens the provider was asked to end."""
    return [
        call.args[1].access_token.get_secret_value() for call in revoke.await_args_list
    ]


async def _revokes_done() -> None:
    """Every replaced token's revoke has run, or been cancelled."""
    tasks = [t for t in _background_tasks if t.get_name().startswith("revoke-replaced")]
    await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 5)


@pytest.fixture
def in_use(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Whether another connection holds the replaced token, asked with no wait."""
    asked = AsyncMock(return_value=False)
    monkeypatch.setattr(router_module, "token_in_use", asked)
    monkeypatch.setattr(router_module, "REVOKE_REPLACED_AFTER_SECONDS", 0)
    return asked


async def _sign_in_again(
    monkeypatch: pytest.MonkeyPatch,
    revoke: AsyncMock,
    provider: str = "github",
    given: str = "new",
) -> OAuth2Credentials:
    manager = FakeCredsManager([_with_token(REPLACED, provider)])
    monkeypatch.setattr(router_module, "creds_manager", manager)
    monkeypatch.setattr(router_module, "revoke_provider_tokens", revoke)
    await _merge_or_create_credential(
        "user-1", ProviderName(provider), _with_token(given, provider), None
    )
    return manager.creds["gh-1"]


@pytest.mark.asyncio
@pytest.mark.usefixtures("in_use")
@pytest.mark.parametrize(
    "provider, ended", [("github", [REPLACED]), ("google", []), ("linear", [])]
)
async def test_signing_in_again_ends_the_old_token_where_that_spares_the_new_one(
    monkeypatch: pytest.MonkeyPatch, provider: str, ended: list[str]
):
    """At Google, say, revoking one token ends the person's whole grant."""
    revoke = AsyncMock(return_value=True)

    stored = await _sign_in_again(monkeypatch, revoke, provider)
    await _revokes_done()

    assert stored.access_token.get_secret_value() == "new"
    assert _ended(revoke) == ended


@pytest.mark.asyncio
@pytest.mark.usefixtures("in_use")
async def test_the_same_token_again_is_never_ended(monkeypatch: pytest.MonkeyPatch):
    """Ending "the old one" would end the new sign-in."""
    revoke = AsyncMock(return_value=True)

    stored = await _sign_in_again(monkeypatch, revoke, given=REPLACED)
    await _revokes_done()

    assert stored.access_token.get_secret_value() == REPLACED
    revoke.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_token_another_connection_holds_is_not_ended(
    monkeypatch: pytest.MonkeyPatch, in_use: AsyncMock
):
    in_use.return_value = True
    revoke = AsyncMock(return_value=True)

    await _sign_in_again(monkeypatch, revoke)
    await _revokes_done()

    in_use.assert_awaited_once_with("user-1", "github", REPLACED)
    revoke.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_token_is_not_ended_when_nobody_can_say_who_holds_it(
    monkeypatch: pytest.MonkeyPatch, in_use: AsyncMock
):
    in_use.side_effect = ConnectionError()
    revoke = AsyncMock(return_value=True)

    await _sign_in_again(monkeypatch, revoke)
    await _revokes_done()

    revoke.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_replaced_token_works_on_for_a_while_and_a_restart_says_so(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    """The sign-in doesn't wait for it, and what read the old token goes on."""
    revoke = AsyncMock(return_value=True)

    await _sign_in_again(monkeypatch, revoke)
    [task] = [t for t in _background_tasks if t.get_name() == "revoke-replaced-gh-1"]
    await asyncio.sleep(0)
    task.cancel()
    await _revokes_done()

    assert router_module.REVOKE_REPLACED_AFTER_SECONDS >= 600
    revoke.assert_not_awaited()
    assert "Did not revoke the github token" in caplog.text
    assert REPLACED not in caplog.text


@pytest.mark.asyncio
@pytest.mark.usefixtures("in_use")
async def test_two_sign_ins_at_once_end_every_token_but_the_last(
    monkeypatch: pytest.MonkeyPatch,
):
    """Both have read the old login before either one saves."""
    manager = FakeCredsManager([_with_token(REPLACED)])
    both_have_read = asyncio.Barrier(2)

    async def read(_user: str, cred_id: str) -> OAuth2Credentials:
        found = manager.creds[cred_id]
        await both_have_read.wait()
        return found

    manager.store.get_creds_by_id = AsyncMock(side_effect=read)
    revoke = AsyncMock(return_value=True)
    monkeypatch.setattr(router_module, "creds_manager", manager)
    monkeypatch.setattr(router_module, "revoke_provider_tokens", revoke)

    async with asyncio.timeout(5):
        await asyncio.gather(
            *(
                _merge_or_create_credential(
                    "user-1", ProviderName.GITHUB, _with_token(value), None
                )
                for value in ("first", "second")
            )
        )
    await _revokes_done()

    kept = manager.creds["gh-1"].access_token.get_secret_value()
    assert sorted([*_ended(revoke), kept]) == sorted(["first", REPLACED, "second"])


@pytest.mark.asyncio
@pytest.mark.usefixtures("in_use")
@pytest.mark.parametrize("how", ["refuses", "never answers"])
async def test_signing_in_again_counts_when_the_old_token_cant_be_ended(
    monkeypatch: pytest.MonkeyPatch, how: str
):
    async def revoke(*_: object) -> bool:
        if how == "refuses":
            raise ConnectionError()
        await asyncio.Event().wait()
        return True

    monkeypatch.setattr(router_module, "REVOKE_REPLACED_SECONDS", 0.01)

    stored = await _sign_in_again(monkeypatch, AsyncMock(side_effect=revoke))
    await _revokes_done()

    assert stored.access_token.get_secret_value() == "new"


@pytest.mark.asyncio
async def test_githubs_revoke_ends_one_token_and_not_the_grant():
    """``DELETE /applications/{id}/grant`` would end the new sign-in too."""
    requests = MagicMock(delete=AsyncMock())
    with patch(
        "backend.integrations.oauth.github.Requests", MagicMock(return_value=requests)
    ):
        await GitHubOAuthHandler(*CLIENT).revoke_tokens(github(["repo"]))

    asked = requests.delete.await_args.kwargs
    assert asked["url"] == "https://api.github.com/applications/client-id/token"
    assert asked["json"] == {"access_token": "at"}


def app_token(
    *,
    cred_id: str = "gh-new",
    app: str | None = "app-1",
    scopes: list[str] | None = None,
) -> OAuth2Credentials:
    """A GitHub App sign-in (`ghu_`), which reaches only its app's installs."""
    return github(
        ["repo"] if scopes is None else scopes,
        cred_id=cred_id,
        metadata={GITHUB_CLIENT_ID_KEY: app} if app else {},
    ).model_copy(update={"access_token": SecretStr(f"ghu_{cred_id}")})


async def sign_in(
    *existing: OAuth2Credentials, credential_id: str | None = None
) -> tuple[OAuth2Credentials, FakeCredsManager]:
    manager = FakeCredsManager(list(existing))
    with patch.object(router_module, "creds_manager", manager), patch.object(
        router_module, "_revoke_replaced_later"
    ):
        stored = await _merge_or_create_credential(
            "user-1", ProviderName.GITHUB, app_token(), credential_id
        )
    return stored, manager


@pytest.mark.parametrize("credential_id", [None, "gh-1"])
@pytest.mark.parametrize(
    "existing",
    [github(["repo"]), app_token(cred_id="gh-1", app="app-2")],
    ids=["oauth-app", "another-github-app"],
)
async def test_an_app_sign_in_never_takes_over_another_apps_connection(
    existing: OAuth2Credentials, credential_id: str | None
):
    """Same scopes, but it may reach none of the repos the old token does."""
    stored, manager = await sign_in(existing, credential_id=credential_id)

    assert stored.id == "gh-new"
    assert manager.creds["gh-1"] == existing


@pytest.mark.parametrize("credential_id", [None, "gh-1"])
@pytest.mark.parametrize(
    "existing",
    [app_token(cred_id="gh-1"), app_token(cred_id="gh-1", app=None, scopes=[])],
    ids=["same-app", "saved-with-no-scopes-or-app"],
)
async def test_an_app_sign_in_replaces_a_connection_it_takes_nothing_from(
    existing: OAuth2Credentials, credential_id: str | None
):
    stored, manager = await sign_in(existing, credential_id=credential_id)

    assert stored.id == "gh-1"
    assert list(manager.creds) == ["gh-1"]


async def test_reconnecting_a_dead_connection_replaces_it_across_apps():
    dead = github(
        ["repo"],
        metadata={RECONNECT_REQUIRED_KEY: {"error_code": "bad_refresh_token"}},
    )

    stored, _ = await sign_in(dead, credential_id="gh-1")

    assert stored.id == "gh-1"
    assert reconnect_required(stored) is None


async def test_a_second_app_sign_in_finds_its_own_connection_past_the_old_one():
    stored, manager = await sign_in(github(["repo"]), app_token(cred_id="gh-2"))

    assert stored.id == "gh-2"
    assert sorted(manager.creds) == ["gh-1", "gh-2"]


@pytest.mark.parametrize("credential_id", [None, "gh-1"])
@pytest.mark.parametrize("first, second", [([], ["repo"]), (["repo"], ["read:user"])])
async def test_signing_in_again_with_the_same_app_refreshes_its_connection(
    first: list[str], second: list[str], credential_id: str | None
):
    """What a sign-in asks for says nothing about what an App token reaches."""
    old, new = await _app_sign_ins(first, second)
    old.id = "gh-1"
    manager = FakeCredsManager([old])

    with patch.object(router_module, "creds_manager", manager), patch.object(
        router_module, "_revoke_replaced_later"
    ):
        stored = await _merge_or_create_credential(
            "user-1", ProviderName.GITHUB, new, credential_id
        )

    assert stored.id == "gh-1"
    assert list(manager.creds) == ["gh-1"]
    assert stored.access_token == new.access_token


async def _app_sign_ins(*requested: list[str]) -> list[OAuth2Credentials]:
    """What the real handler stores for GitHub App sign-ins asking for each."""
    answers = [{"access_token": f"ghu_{n}", "scope": ""} for n in range(len(requested))]
    http = MagicMock(
        post=AsyncMock(
            side_effect=[MagicMock(json=MagicMock(return_value=a)) for a in answers]
        ),
        get=AsyncMock(
            return_value=MagicMock(
                ok=True, json=MagicMock(return_value={"login": "alice"})
            )
        ),
    )
    handler = GitHubOAuthHandler(*CLIENT)
    with patch(
        "backend.integrations.oauth.github.Requests", MagicMock(return_value=http)
    ):
        return [
            await handler.exchange_code_for_tokens("code", scopes, None)
            for scopes in requested
        ]
