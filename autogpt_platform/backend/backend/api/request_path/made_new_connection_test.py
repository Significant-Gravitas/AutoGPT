"""Every answer that ends a connecting says whether it is a connection of its own, or
renewed or replaced one the person had. Through the real app and Postgres; only the
services that are connected are replaced."""

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from httpx import AsyncClient
from pydantic import BaseModel, SecretStr

from backend.api.features.integrations import router
from backend.api.features.mcp import routes as mcp_routes
from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma
from backend.data.model import OAuth2Credentials
from backend.integrations.credential_scope import credential_scope
from backend.integrations.oauth.device_base import DeviceAuthPollResult
from backend.integrations.providers import ProviderName

pytestmark = pytest.mark.asyncio(loop_scope="session")

SERVER = "https://mcp.example.com/mcp"


class Login(BaseModel):
    """Who signs in at the service, and what they allow."""

    name: str = "octocat"
    scopes: list[str] = ["repo"]
    # The connection that the sign-in is to renew, if it names one.
    renews: str | None = None


class Person(BaseModel):
    model_config = {"arbitrary_types_allowed": True}

    account: Account
    api: AsyncClient
    monkeypatch: pytest.MonkeyPatch

    async def state(self, provider: str, **more: Any) -> str:
        with credential_scope(self.account.org_id):
            token, _ = await router.creds_manager.store.store_state_token(
                self.account.user_id, provider, ["repo"], **more
            )
        return token

    async def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        answer = await self.api.post(path, json=body, headers=self.account.headers())
        assert answer.is_success, answer.text
        return answer.json()

    async def ids(self) -> set[str]:
        """Of the connections they see, but for the platform's own."""
        listed = await self.api.get(
            "/api/integrations/credentials", headers=self.account.headers()
        )
        assert listed.status_code == 200, listed.text
        return {one["id"] for one in listed.json() if not one["is_system"]}


Way = Callable[[Person, Login], Awaitable[dict[str, Any]]]


def _credentials(login: Login, provider: str) -> OAuth2Credentials:
    return OAuth2Credentials(
        provider=provider,
        username=login.name,
        access_token=SecretStr("SECRET"),
        scopes=login.scopes,
    )


async def _in_a_window(person: Person, login: Login) -> dict[str, Any]:
    handler = MagicMock(
        client_secret="",
        REVOKES_ONE_TOKEN=False,
        handle_default_scopes=lambda scopes: scopes,
        exchange_code_for_tokens=AsyncMock(return_value=_credentials(login, "github")),
    )
    person.monkeypatch.setattr(
        router, "_get_provider_oauth_handler", MagicMock(return_value=handler)
    )
    return await person.post(
        "/api/integrations/github/callback",
        {
            "code": "code",
            "state_token": await person.state("github", credential_id=login.renews),
        },
    )


async def _with_a_code(person: Person, login: Login) -> dict[str, Any]:
    approved = DeviceAuthPollResult(
        status="approved", credentials=_credentials(login, "github")
    )
    person.monkeypatch.setattr(
        router,
        "_get_device_auth_handler",
        MagicMock(
            return_value=MagicMock(poll_for_tokens=AsyncMock(return_value=approved))
        ),
    )
    state = await person.state(
        "github",
        state_metadata={"device_code": "device"},
        credential_id=login.renews,
    )
    answer = await person.post(
        "/api/integrations/github/device-auth/poll", {"state_token": state}
    )
    assert answer["status"] == "approved"
    return answer["credentials"]


async def _mcp_sign_in(person: Person, login: Login) -> dict[str, Any]:
    person.monkeypatch.setattr(
        mcp_routes,
        "MCPOAuthHandler",
        MagicMock(
            return_value=MagicMock(
                exchange_code_for_tokens=AsyncMock(
                    return_value=_credentials(login, ProviderName.MCP.value)
                )
            )
        ),
    )
    state = await person.state(
        ProviderName.MCP.value,
        state_metadata={
            "client_id": "client",
            "server_url": SERVER.replace("mcp.", f"{login.name}."),
            "authorize_url": "https://mcp.example.com/authorize",
            "token_url": "https://mcp.example.com/token",
        },
    )
    return await person.post(
        "/api/mcp/oauth/callback", {"code": "code", "state_token": state}
    )


async def _mcp_token(person: Person, login: Login) -> dict[str, Any]:
    person.monkeypatch.setattr(mcp_routes, "validate_url_host", AsyncMock())
    person.monkeypatch.setattr(
        mcp_routes,
        "MCPClient",
        MagicMock(return_value=MagicMock(initialize=AsyncMock(), close=AsyncMock())),
    )
    return await person.post(
        "/api/mcp/token",
        {"server_url": SERVER.replace("mcp.", f"{login.name}."), "token": "SECRET"},
    )


@pytest_asyncio.fixture(loop_scope="session")
async def person(
    accounts: Accounts, api: AsyncClient, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Person]:
    monkeypatch.setattr(
        mcp_routes.settings.config, "frontend_base_url", "https://app.example.com"
    )
    account = await accounts.personal()
    yield Person(account=account, api=api, monkeypatch=monkeypatch)
    await prisma.integrationcredential.delete_many(
        where={"organizationId": account.org_id}
    )


@pytest.mark.parametrize("way", [_in_a_window, _with_a_code, _mcp_sign_in, _mcp_token])
async def test_a_connection_of_its_own_says_so_and_a_renewed_one_doesnt(
    person: Person, way: Way
) -> None:
    first = await way(person, Login())
    assert first["made_new"] is True
    before = await person.ids()
    assert first["id"] in before

    again = await way(person, Login())
    assert again["made_new"] is False
    # Renewed under its id, or gone for one with another.
    assert len(await person.ids()) == len(before)

    other = await way(person, Login(name="hubot"))
    assert other["made_new"] is True
    assert await person.ids() >= {again["id"], other["id"]}


@pytest.mark.parametrize("way", [_in_a_window, _with_a_code])
async def test_the_same_account_with_less_allowed_is_one_of_its_own(
    person: Person, way: Way
) -> None:
    """The one they had stays as it was, beside it."""
    first = await way(person, Login(scopes=["repo", "read:org"]))

    less = await way(person, Login())

    assert less["made_new"] is True
    assert await person.ids() >= {first["id"], less["id"]}


@pytest.mark.parametrize("way", [_in_a_window, _with_a_code])
async def test_a_sign_in_that_names_the_connection_it_renews(
    person: Person, way: Way
) -> None:
    first = await way(person, Login(scopes=["repo", "read:org"]))
    before = await person.ids()
    renews = first["id"]

    again = await way(person, Login(scopes=["repo", "read:org"], renews=renews))
    assert (again["id"], again["made_new"]) == (renews, False)
    assert await person.ids() == before

    # Allowed less, it leaves that one as it was and is another beside it.
    less = await way(person, Login(renews=renews))
    assert less["made_new"] is True
    assert await person.ids() == before | {less["id"]}


async def test_a_token_beside_a_sign_in_to_the_same_server_is_one_of_its_own(
    person: Person,
) -> None:
    signed_in = await _mcp_sign_in(person, Login())
    token = await _mcp_token(person, Login())
    assert token["made_new"] is True
    assert await person.ids() >= {signed_in["id"], token["id"]}

    # A sign-in takes the place of both.
    again = await _mcp_sign_in(person, Login())
    assert again["made_new"] is False
    assert not {signed_in["id"], token["id"]} & await person.ids()


async def test_a_sign_in_that_cant_see_what_they_had_says_no(
    person: Person, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        type(mcp_routes.creds_manager.store),
        "get_creds_by_provider",
        AsyncMock(side_effect=ConnectionError("down")),
    )

    assert (await _mcp_sign_in(person, Login()))["made_new"] is False


async def test_a_key_is_always_one_of_its_own(person: Person) -> None:
    key = {"provider": "openai", "type": "api_key", "title": "Mine", "api_key": "sk"}
    for _ in range(2):
        made = await person.post("/api/integrations/openai/credentials", key)
        assert made["made_new"] is True


async def test_the_list_doesnt_say_it(person: Person) -> None:
    await _in_a_window(person, Login())
    listed = await person.api.get(
        "/api/integrations/github/credentials", headers=person.account.headers()
    )
    assert listed.json() and all("made_new" not in one for one in listed.json())
