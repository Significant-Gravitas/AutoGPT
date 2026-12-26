"""What the credential swap service answers for a box that was given two of a person's
logins for one service, when one of them stops giving a token. End to end through the
service's own app, Postgres and Redis; only the refresh at the provider is faked."""

import time
import uuid
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel, SecretStr

from backend.api.request_path.conftest import Accounts
from backend.copilot import integration_creds
from backend.copilot.swap_service import SwapCredentialService
from backend.data import user as user_db
from backend.data.model import APIKeyCredentials, OAuth2Credentials
from backend.integrations import creds_manager
from backend.integrations.credential_scope import credential_scope
from backend.util import e2b_network, service_auth
from backend.util.settings import Settings

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Box(BaseModel):
    """One of the person's boxes: their sign-in and their key were given to it."""

    user_id: str
    org_id: str
    name: str
    sign_in: str
    key: str


class Provider(BaseModel):
    """GitHub, as far as a refresh goes."""

    model_config = {"arbitrary_types_allowed": True}

    refresh: AsyncMock


@pytest.fixture
def provider(monkeypatch: pytest.MonkeyPatch) -> Provider:
    refresh = AsyncMock(side_effect=ConnectionError("GitHub doesn't answer"))
    handler = MagicMock(
        ROTATES_REFRESH_TOKEN=False,
        needs_refresh=lambda login: login.access_token_expires_at < time.time(),
        refresh_tokens=refresh,
    )
    monkeypatch.setattr(
        creds_manager, "_get_provider_oauth_handler", AsyncMock(return_value=handler)
    )
    return Provider(refresh=refresh)


@pytest_asyncio.fixture(loop_scope="session")
async def box(accounts: Accounts, provider: Provider) -> Box:
    person = await accounts.personal()
    sign_in = OAuth2Credentials(
        provider="github",
        title="Signed in",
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
    with credential_scope(person.org_id):
        for login in (sign_in, key):
            await creds_manager.IntegrationCredentialsManager().create(
                person.user_id, login
            )
            await integration_creds.grant_to_box(sandbox_id, {"github": login.id})
        await e2b_network._remember(credential, owner, sandbox_id=sandbox_id)
    return Box(
        user_id=person.user_id,
        org_id=person.org_id,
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
    service: httpx.AsyncClient, box: Box, monkeypatch: pytest.MonkeyPatch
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
        no_database.setattr(
            user_db, "get_user_credentials", AsyncMock(side_effect=ConnectionError())
        )
        answer = await _answer(service, box)
        assert answer["values"] == {box.key: "SECRET-KEY"}
        assert (answer["scrub_only"], answer["incomplete"]) == ({}, True)

    answer = await _answer(service, box)
    assert answer["scrub_only"] == {box.sign_in: "SECRET-SIGN-IN"}
    assert answer["incomplete"] is False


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
