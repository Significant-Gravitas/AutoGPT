"""The store and sweep that keep a team's or an organization's sign-ins fresh."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import CredentialOwnerType
from pydantic import SecretStr

from backend.data.model import APIKeyCredentials, OAuth2Credentials
from backend.data.shared_credentials import parse_shared_owner_key, shared_owner_key
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.shared_credentials_store import SharedCredentialsStore
from backend.util.exceptions import InvalidInputError


def test_an_owner_key_names_a_team_or_an_organization():
    assert shared_owner_key("org-1", "team-1") == "team:team-1"
    assert shared_owner_key("org-1", None) == "org:org-1"
    assert parse_shared_owner_key("team:team-1") == (
        CredentialOwnerType.TEAM,
        "team-1",
    )
    assert parse_shared_owner_key("org:org-1") == (CredentialOwnerType.ORG, "org-1")
    for key in ("user:user-1", "team:", "org", ""):
        with pytest.raises(ValueError):
            parse_shared_owner_key(key)


@pytest.mark.asyncio
async def test_the_shared_sweep_refreshes_each_owners_sign_in_through_its_store(
    mocker, caplog
):
    first, second = _sign_in("cred-1"), _sign_in("cred-2")
    candidates = mocker.patch(
        "backend.integrations.creds_manager.get_near_expiry_shared_oauth_credentials",
        AsyncMock(
            return_value=[
                ("team:team-1", "org-1", first),
                ("org:org-2", "org-2", second),
            ]
        ),
    )
    seen: list[tuple[type, str | None, str, str]] = []

    async def refresh(manager, owner_key, credentials):
        store = manager.store
        seen.append((type(store), store.organization_id, owner_key, credentials.id))
        if credentials.id == "cred-1":
            raise RuntimeError("provider rejected secret-token")
        return credentials

    mocker.patch.object(IntegrationCredentialsManager, "refresh_if_needed", refresh)
    with patch("backend.integrations.creds_manager.time", return_value=2_000_000):
        await IntegrationCredentialsManager().refresh_idle_shared_credentials()

    candidates.assert_awaited_once_with(2_000_000 - 14 * 86_400)
    assert seen == [
        (SharedCredentialsStore, "org-1", "team:team-1", "cred-1"),
        (SharedCredentialsStore, "org-2", "org:org-2", "cred-2"),
    ]
    assert "secret-token" not in caplog.text


@pytest.mark.asyncio
async def test_the_shared_store_writes_one_row_and_never_a_whole_list(mocker):
    store = SharedCredentialsStore().scoped("org-1")
    stored = _sign_in("cred-1")
    mocker.patch.object(store, "locked_user_integrations", _no_lock)
    mocker.patch.object(
        store, "_get_persisted_user_creds_unlocked", AsyncMock(return_value=[stored])
    )
    write = mocker.patch(
        "backend.integrations.shared_credentials_store.shared_credentials"
        ".update_owner_credential",
        AsyncMock(),
    )
    mocker.patch(
        "backend.integrations.shared_credentials_store.prisma.is_connected",
        return_value=True,
    )
    refreshed = stored.model_copy(update={"access_token": SecretStr("fresh")})

    await store.update_creds("team:team-1", refreshed)

    write.assert_awaited_once_with("team:team-1", "org-1", refreshed)
    key = APIKeyCredentials(provider="openai", api_key=SecretStr("sk-1"))
    with pytest.raises(InvalidInputError):
        await store.add_creds("team:team-1", key)
    with pytest.raises(InvalidInputError):
        await store.delete_creds_by_id("team:team-1", "cred-1")
    assert await store.get_all_creds("team:team-1") == [stored]


@pytest.mark.asyncio
async def test_a_shared_store_reads_nothing_outside_an_organization(mocker):
    read = mocker.patch(
        "backend.integrations.shared_credentials_store.shared_credentials"
        ".get_owner_credentials",
        AsyncMock(),
    )
    mocker.patch(
        "backend.integrations.shared_credentials_store.prisma.is_connected",
        return_value=True,
    )

    with pytest.raises(ValueError):
        await SharedCredentialsStore().get_all_creds("team:team-1")
    read.assert_not_awaited()


async def _no_lock(_owner_key: str):
    @asynccontextmanager
    async def held():
        yield

    return held()


def _sign_in(credential_id: str) -> OAuth2Credentials:
    return OAuth2Credentials(
        id=credential_id,
        provider="github",
        access_token=SecretStr("access"),
        access_token_expires_at=1,
        refresh_token=SecretStr("refresh"),
        scopes=["repo"],
    )
