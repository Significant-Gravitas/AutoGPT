"""What the credential swap service answers for a box that was given two of a person's
logins for one service, when one of them stops giving a token or is taken away: what may
go into the box's requests, and what is only removed from what comes back. End to end
through the web app's routes, the service's own app, Postgres and Redis; only the
provider is faked."""

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncIterator, Coroutine
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import CredentialOwnerType
from pydantic import BaseModel, SecretStr

from backend.api.features.integrations import router
from backend.api.request_path.conftest import Account, Accounts
from backend.copilot import integration_creds, swap_credentials
from backend.copilot.swap_service import SwapCredentialService
from backend.data import last_saved_tokens
from backend.data import user as user_db
from backend.data.db import prisma
from backend.data.model import APIKeyCredentials, OAuth2Credentials
from backend.data.redis_client import get_redis_async
from backend.integrations import creds_manager
from backend.integrations.credential_scope import credential_scope
from backend.util import e2b_network, service_auth
from backend.util.background import spawn_background_task
from backend.util.settings import Settings

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Box(BaseModel):
    """One of the person's boxes: their sign-in and their key were given to it."""

    person: Account
    org_id: str
    team_id: str
    sandbox_id: str
    name: str
    sign_in: str
    key: str

    @property
    def user_id(self) -> str:
        return self.person.user_id

    def headers(self) -> dict[str, str]:
        return self.person.headers(self.org_id, self.team_id)


class Provider(BaseModel):
    """GitHub, as far as signing in, refreshing and revoking go."""

    model_config = {"arbitrary_types_allowed": True}

    refresh: AsyncMock
    exchange: AsyncMock
    revoke: AsyncMock

    def revoked(self) -> list[str]:
        return [
            call.args[0].access_token.get_secret_value()
            for call in self.revoke.await_args_list
        ]


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Provider:
    refresh = AsyncMock(side_effect=ConnectionError("GitHub doesn't answer"))
    handler = MagicMock(
        ROTATES_REFRESH_TOKEN=False,
        needs_refresh=lambda login: login.access_token_expires_at < time.time(),
        refresh_tokens=refresh,
        get_login_url=MagicMock(return_value="https://github.com/login"),
        handle_default_scopes=lambda scopes: scopes,
        exchange_code_for_tokens=AsyncMock(),
        revoke_tokens=AsyncMock(return_value=True),
    )
    monkeypatch.setattr(
        creds_manager, "_get_provider_oauth_handler", AsyncMock(return_value=handler)
    )
    monkeypatch.setattr(
        router, "_get_provider_oauth_handler", MagicMock(return_value=handler)
    )
    return Provider(
        refresh=refresh,
        exchange=handler.exchange_code_for_tokens,
        revoke=handler.revoke_tokens,
    )


@pytest_asyncio.fixture(loop_scope="session")
async def box(
    accounts: Accounts, provider: Provider, monkeypatch: pytest.MonkeyPatch
) -> Box:
    """In an organization the person owns, with a team in it."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    person = await accounts.personal()
    org_id, team_id = await accounts.team_org(person)
    sign_in = OAuth2Credentials(
        provider="github",
        title="Signed in",
        username="octocat",
        access_token=SecretStr("SECRET-SIGN-IN"),
        refresh_token=SecretStr("SECRET-REFRESH"),
        access_token_expires_at=int(time.time()) + 3600,
        scopes=["repo"],
    )
    key = APIKeyCredentials(
        provider="github", title="Key", api_key=SecretStr("SECRET-KEY")
    )
    credential = e2b_network.ProxyCredential(username=uuid.uuid4().hex, secret="s")
    sandbox_id = f"sb-{uuid.uuid4()}"
    owner = e2b_network.EgressOwner(
        kind="session", id=str(uuid.uuid4()), user_id=person.user_id
    )
    with credential_scope(org_id):
        for login in (sign_in, key):
            await creds_manager.IntegrationCredentialsManager().create(
                person.user_id, login
            )
            await integration_creds.grant_to_box(sandbox_id, {"github": login.id})
        await e2b_network._remember(credential, owner, sandbox_id=sandbox_id)
    return Box(
        person=person,
        org_id=org_id,
        team_id=team_id,
        sandbox_id=sandbox_id,
        name=credential.username,
        sign_in=sign_in.id,
        key=key.id,
    )


@pytest_asyncio.fixture(loop_scope="session")
async def service(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[httpx.AsyncClient]:
    settings = Settings()
    settings.secrets.internal_api_key = "swap-answer-test-key-0123456789abcdef"
    monkeypatch.setattr(service_auth, "Settings", lambda: settings)
    app = SwapCredentialService().build_fastapi_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://swap",
        headers=service_auth.internal_auth_headers(),
    ) as client:
        yield client


async def test_a_login_that_stops_working_is_still_named_beside_the_one_that_works(
    service: httpx.AsyncClient, box: Box, provider: Provider
) -> None:
    before = await _answer(service, box)
    assert before["values"] == {box.sign_in: "SECRET-SIGN-IN", box.key: "SECRET-KEY"}
    assert (before["scrub_only"], before["incomplete"]) == ({}, False)

    await _runs_out(box, box.sign_in)

    since = await _answer(service, box)
    provider.refresh.assert_awaited()
    assert since["values"] == {box.key: "SECRET-KEY"}
    assert since["scrub_only"] == {box.sign_in: "SECRET-SIGN-IN"}
    assert since["incomplete"] is False
    assert since["allowed_hosts"] == before["allowed_hosts"]


async def test_a_key_past_its_date_is_still_named_too(
    service: httpx.AsyncClient, box: Box
) -> None:
    await _runs_out(box, box.key)

    answer = await _answer(service, box)

    assert answer["values"] == {box.sign_in: "SECRET-SIGN-IN"}
    assert answer["scrub_only"] == {box.key: "SECRET-KEY"}
    assert answer["incomplete"] is False


async def test_with_no_login_that_works_the_saved_ones_are_still_removed(
    service: httpx.AsyncClient, box: Box, provider: Provider
) -> None:
    """One can't be refreshed, the other is past its date. Nothing goes in, and what
    comes back can be cleaned, so it isn't refused."""
    await _runs_out(box, box.sign_in)
    await _runs_out(box, box.key)

    answer = await _answer(service, box)

    provider.refresh.assert_awaited()
    assert answer["values"] == {}
    assert answer["scrub_only"] == {
        box.sign_in: "SECRET-SIGN-IN",
        box.key: "SECRET-KEY",
    }
    assert answer["incomplete"] is False


async def test_a_login_that_works_again_is_swapped_in_again(
    service: httpx.AsyncClient, box: Box, provider: Provider
) -> None:
    await _runs_out(box, box.sign_in)
    assert box.sign_in not in (await _answer(service, box))["values"]

    async def refreshed(login: OAuth2Credentials) -> OAuth2Credentials:
        return login.model_copy(
            update={
                "access_token": SecretStr("SECRET-NEW"),
                "access_token_expires_at": int(time.time()) + 3600,
            }
        )

    provider.refresh.side_effect = refreshed
    answer = await _answer(service, box)

    assert answer["values"] == {box.sign_in: "SECRET-NEW", box.key: "SECRET-KEY"}
    assert (answer["scrub_only"], answer["incomplete"]) == ({}, False)


async def test_the_answer_says_when_it_doesnt_know_every_login(
    service: httpx.AsyncClient,
    box: Box,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The key is still known from the answer before. The sign-in isn't, and now none
    can be read."""
    await _runs_out(box, box.sign_in)
    with monkeypatch.context() as no_database:
        # The change just made is announced to every process, this one included, and
        # may arrive at any moment: it must not take the key out of the cache here.
        for forget in (
            "invalidate_user_provider_cache",
            "_invalidate_all_provider_caches",
        ):
            no_database.setattr(integration_creds, forget, MagicMock())
        await _answer(service, box)
        down = AsyncMock(side_effect=ConnectionError())
        no_database.setattr(user_db, "get_user_credentials", down)
        no_database.setattr(
            last_saved_tokens,
            "prisma",
            MagicMock(integrationcredential=MagicMock(find_many=down)),
        )
        answer = await _answer(service, box)
        assert answer["values"] == {box.key: "SECRET-KEY"}
        assert (answer["scrub_only"], answer["incomplete"]) == ({}, True)
    [warned] = [r for r in caplog.records if r.name == swap_credentials.__name__]
    assert warned.levelno == logging.WARNING
    assert "github" in warned.message and box.user_id in warned.message
    assert "SECRET" not in warned.message

    answer = await _answer(service, box)
    assert answer["scrub_only"] == {box.sign_in: "SECRET-SIGN-IN"}
    assert answer["incomplete"] is False


@pytest.mark.parametrize("which", ["key", "sign_in"])
async def test_a_disconnected_login_is_removed_and_not_put_in(
    api: httpx.AsyncClient,
    service: httpx.AsyncClient,
    box: Box,
    provider: Provider,
    which: str,
) -> None:
    before = await _answer(service, box)
    gone = {"key": box.key, "sign_in": box.sign_in}[which]

    answer = await api.delete(
        f"/api/integrations/github/credentials/{gone}", headers=box.headers()
    )
    assert answer.status_code == 200, answer.text

    since = await _answer(service, box)
    assert since["values"] == {
        id: value for id, value in before["values"].items() if id != gone
    }
    assert since["scrub_only"] == {gone: before["values"][gone]}
    assert since["incomplete"] is False
    assert provider.revoked() == ([] if which == "key" else ["SECRET-SIGN-IN"])


async def test_with_every_login_disconnected_all_are_removed_and_none_put_in(
    api: httpx.AsyncClient, service: httpx.AsyncClient, box: Box
) -> None:
    for login in (box.key, box.sign_in):
        await api.delete(
            f"/api/integrations/github/credentials/{login}", headers=box.headers()
        )

    answer = await _answer(service, box)

    assert answer["values"] == {}
    assert answer["scrub_only"] == {
        box.sign_in: "SECRET-SIGN-IN",
        box.key: "SECRET-KEY",
    }


async def test_what_one_box_was_given_says_nothing_about_another(box: Box) -> None:
    both, other = {box.sign_in, box.key}, f"sb-{uuid.uuid4()}"
    for asked in (integration_creds.granted_to_box, integration_creds.given_to_box):
        assert await asked(box.sandbox_id, "github") == both
        assert await asked(box.sandbox_id, "linear") == set()
        assert await asked(other, "github") == set()


async def test_a_login_given_to_a_team_is_removed_from_the_persons_box(
    api: httpx.AsyncClient, service: httpx.AsyncClient, box: Box
) -> None:
    given = await api.post(
        f"/api/integrations/credentials/{box.key}/give",
        json={"team_id": box.team_id},
        headers=box.headers(),
    )
    assert given.status_code == 200, given.text

    answer = await _answer(service, box)

    assert answer["values"] == {box.sign_in: "SECRET-SIGN-IN"}
    assert answer["scrub_only"] == {box.key: "SECRET-KEY"}


@pytest.mark.parametrize("given_before_the_list", [False, True])
async def test_a_box_that_was_paused_for_days_still_has_it_removed(
    api: httpx.AsyncClient,
    service: httpx.AsyncClient,
    box: Box,
    given_before_the_list: bool,
) -> None:
    """Its grants ran out meanwhile, so nothing goes in until it's given one again."""
    redis = await get_redis_async()
    granted = integration_creds._grant_key(box.sandbox_id, "github")
    given = integration_creds._given_key(box.sandbox_id, "github")
    if given_before_the_list:
        # Any box from before there was one, at its next reconnect.
        await redis.delete(given)
        await integration_creds.renew_box_grants(box.sandbox_id)
    assert 29 * 86400 < await redis.ttl(given) <= 30 * 86400
    assert 47 * 3600 < await redis.ttl(granted) <= 48 * 3600

    await redis.delete(granted)
    await redis.expire(given, 27 * 86400)
    await api.delete(
        f"/api/integrations/github/credentials/{box.key}", headers=box.headers()
    )
    await integration_creds.renew_box_grants(box.sandbox_id)
    assert await redis.ttl(given) > 29 * 86400
    answer = await _answer(service, box)
    assert answer["values"] == {}
    assert answer["scrub_only"] == {
        box.sign_in: "SECRET-SIGN-IN",
        box.key: "SECRET-KEY",
    }

    await integration_creds.grant_to_box(box.sandbox_id, {"github": box.sign_in})
    answer = await _answer(service, box)
    assert answer["values"] == {box.sign_in: "SECRET-SIGN-IN"}
    assert answer["scrub_only"] == {box.key: "SECRET-KEY"}


async def test_nothing_of_another_organization_or_service_is_named(
    service: httpx.AsyncClient, box: Box
) -> None:
    """Whatever ended up on the box's list."""
    elsewhere = APIKeyCredentials(
        provider="github", title="Elsewhere", api_key=SecretStr("SECRET-ELSEWHERE")
    )
    other_service = APIKeyCredentials(
        provider="linear", title="Linear", api_key=SecretStr("SECRET-LINEAR")
    )
    manager = creds_manager.IntegrationCredentialsManager()
    for org_id, login in (
        (box.person.org_id, elsewhere),
        (box.org_id, other_service),
    ):
        with credential_scope(org_id):
            await manager.create(box.user_id, login)
        await integration_creds.grant_to_box(box.sandbox_id, {"github": login.id})

    answer = await _answer(service, box)

    assert answer["values"].keys() == {box.sign_in, box.key}
    assert (answer["scrub_only"], answer["incomplete"]) == ({}, False)


async def test_a_box_recorded_with_no_organization_has_the_personal_ones_removed(
    api: httpx.AsyncClient, service: httpx.AsyncClient, box: Box
) -> None:
    login = APIKeyCredentials(
        provider="github", title="Personal", api_key=SecretStr("SECRET-PERSONAL")
    )
    credential = e2b_network.ProxyCredential(username=uuid.uuid4().hex, secret="s")
    owner = e2b_network.EgressOwner(
        kind="session", id=str(uuid.uuid4()), user_id=box.user_id
    )
    with credential_scope(None):
        await creds_manager.IntegrationCredentialsManager().create(box.user_id, login)
        await e2b_network._remember(credential, owner, sandbox_id=box.sandbox_id)
    await integration_creds.grant_to_box(box.sandbox_id, {"github": login.id})
    personal = box.model_copy(update={"name": credential.username})
    assert (await _answer(service, personal))["values"] == {login.id: "SECRET-PERSONAL"}

    await api.delete(
        f"/api/integrations/github/credentials/{login.id}",
        headers=box.person.headers(),
    )

    answer = await _answer(service, personal)
    assert answer["values"] == {}
    assert answer["scrub_only"] == {login.id: "SECRET-PERSONAL"}


@pytest.mark.parametrize("saved", ["damaged", ""])
async def test_a_login_nobody_can_read_doesnt_stop_the_other(
    service: httpx.AsyncClient,
    box: Box,
    caplog: pytest.LogCaptureFixture,
    saved: str,
) -> None:
    """A damaged one is reported. One that was emptied has nothing left to remove."""
    await prisma.integrationcredential.update(
        where={"id": box.key}, data={"encryptedPayload": saved}
    )

    with caplog.at_level(logging.ERROR, logger=last_saved_tokens.__name__):
        answer = await _answer(service, box)

    assert answer["values"] == {box.sign_in: "SECRET-SIGN-IN"}
    assert (answer["scrub_only"], answer["incomplete"]) == ({}, False)
    reported = [r for r in caplog.records if r.name == last_saved_tokens.__name__]
    assert len(reported) == (1 if saved else 0)


@pytest.mark.parametrize("other", ["disconnected", "damaged too"])
async def test_with_no_login_that_works_one_nobody_can_read_is_not_passed_over(
    service: httpx.AsyncClient, box: Box, other: str
) -> None:
    """Nothing is left to keep working, so what comes back isn't vouched for."""
    await prisma.integrationcredential.update(
        where={"id": box.key}, data={"encryptedPayload": "damaged"}
    )
    await prisma.integrationcredential.update(
        where={"id": box.sign_in},
        data=(
            {"status": "revoked"}
            if other == "disconnected"
            else {"encryptedPayload": "damaged"}
        ),
    )
    integration_creds._invalidate_all_provider_caches()

    answer = await _answer(service, box)

    assert answer["values"] == {}
    assert answer["scrub_only"] == (
        {box.sign_in: "SECRET-SIGN-IN"} if other == "disconnected" else {}
    )
    assert answer["incomplete"] is True


async def _same_token_in(box: Box, place: str) -> None:
    """Another login of the person's with the sign-in's token."""
    if place == "no other login":
        return
    other = OAuth2Credentials(
        provider="github",
        username="another",
        access_token=SecretStr("SECRET-SIGN-IN"),
        scopes=["repo"],
    )
    elsewhere = place != "a team" and place != "a disconnected login"
    with credential_scope(None if elsewhere else box.org_id):
        await creds_manager.IntegrationCredentialsManager().create(box.user_id, other)
    if place == "a team":
        await prisma.integrationcredential.update(
            where={"id": other.id},
            data={
                "ownerType": CredentialOwnerType.TEAM,
                "ownerId": box.team_id,
                "teamId": box.team_id,
            },
        )
    if place == "an emptied one there":
        await prisma.integrationcredential.update(
            where={"id": other.id}, data={"encryptedPayload": ""}
        )
    if place == "one there nobody can read":
        await prisma.integrationcredential.update(
            where={"id": other.id}, data={"encryptedPayload": "damaged"}
        )
    if place == "a disconnected login":
        await prisma.integrationcredential.update(
            where={"id": other.id}, data={"status": "revoked"}
        )


@pytest.mark.parametrize(
    "place, ended",
    [
        ("no other login", True),
        ("a disconnected login", True),
        ("an emptied one there", True),
        ("their own organization", False),
        ("a team", False),
        ("one there nobody can read", False),
    ],
)
async def test_signing_in_again_ends_the_token_it_replaces(
    api: httpx.AsyncClient,
    service: httpx.AsyncClient,
    box: Box,
    provider: Provider,
    monkeypatch: pytest.MonkeyPatch,
    place: str,
    ended: bool,
) -> None:
    """Unless another active login holds the same one, or may."""
    monkeypatch.setattr(router, "REVOKE_REPLACED_AFTER_SECONDS", 0)
    revokes: list[asyncio.Task] = []

    # Kept as they start: one can be over before the callback has answered.
    def spawn(revoke: Coroutine[Any, Any, None], *, name: str) -> asyncio.Task:
        revokes.append(spawn_background_task(revoke, name=name))
        return revokes[-1]

    monkeypatch.setattr(router, "spawn_background_task", spawn)
    await _same_token_in(box, place)
    provider.exchange.return_value = OAuth2Credentials(
        provider="github",
        username="octocat",
        access_token=SecretStr("SECRET-NEW"),
        refresh_token=SecretStr("SECRET-NEW-REFRESH"),
        access_token_expires_at=int(time.time()) + 3600,
        scopes=["repo"],
    )
    started = await api.get(
        "/api/integrations/github/login",
        params={"scopes": "repo"},
        headers=box.headers(),
    )
    assert started.status_code == 200, started.text
    done = await api.post(
        "/api/integrations/github/callback",
        json={"code": "code", "state_token": started.json()["state_token"]},
        headers=box.headers(),
    )
    assert done.status_code == 200, done.text
    assert done.json()["id"] == box.sign_in

    [revoke] = revokes
    await asyncio.wait_for(revoke, 5)
    assert provider.revoked() == (["SECRET-SIGN-IN"] if ended else [])
    answer = await _answer(service, box)
    assert answer["values"] == {box.sign_in: "SECRET-NEW", box.key: "SECRET-KEY"}


async def _answer(service: httpx.AsyncClient, box: Box) -> dict[str, Any]:
    """As the proxy asks."""
    answer = await service.post(
        "/resolve_swap_credential",
        json={
            "user_id": box.user_id,
            "name": "github",
            "host": "api.github.com",
            "box": box.name,
        },
    )
    assert answer.status_code == 200, answer.text
    return answer.json()


async def _runs_out(box: Box, login_id: str) -> None:
    manager = creds_manager.IntegrationCredentialsManager()
    with credential_scope(box.org_id):
        login = await manager.store.get_creds_by_id(box.user_id, login_id)
        assert login is not None
        field = "expires_at" if login.type == "api_key" else "access_token_expires_at"
        await manager.update(
            box.user_id, login.model_copy(update={field: int(time.time()) - 60})
        )
