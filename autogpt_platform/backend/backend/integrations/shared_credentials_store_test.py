"""The store and sweep that keep a team's or an organization's sign-ins fresh."""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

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
async def test_a_refresh_reads_and_writes_only_its_one_row(mocker):
    """Storing a refreshed sign-in checks it against the stored copy, read on
    its own, and writes only that row back: the owner's list is never read
    or replaced."""
    store = SharedCredentialsStore().scoped("org-1")
    stored = _sign_in("cred-1")
    mocker.patch.object(store, "locked_user_integrations", _no_lock)
    data = _patch_data(mocker, connected=True, row=stored)
    refreshed = stored.model_copy(update={"access_token": SecretStr("fresh")})

    replaced = await store.update_creds("team:team-1", refreshed)

    assert replaced == stored
    data.get_owner_credential.assert_awaited_once_with("team:team-1", "org-1", "cred-1")
    data.update_owner_credential.assert_awaited_once_with(
        "team:team-1", "org-1", refreshed
    )
    data.get_owner_credentials.assert_not_awaited()


@pytest.mark.parametrize("connected", [True, False], ids=["direct", "rpc"])
@pytest.mark.asyncio
async def test_a_lease_reads_one_connection_not_the_owners_list(mocker, connected):
    stored = _sign_in("cred-1")
    data = _patch_data(mocker, connected=connected, row=stored)
    rpc = MagicMock(
        get_owner_credential=AsyncMock(return_value=stored),
        get_owner_credentials=AsyncMock(),
    )
    mocker.patch(
        "backend.integrations.shared_credentials_store"
        ".get_database_manager_async_client",
        return_value=rpc,
    )

    found = await (
        SharedCredentialsStore()
        .scoped("org-1")
        .get_creds_by_id("team:team-1", "cred-1")
    )

    assert found == stored
    data.get_owner_credentials.assert_not_awaited()
    rpc.get_owner_credentials.assert_not_awaited()
    if connected:
        data.get_owner_credential.assert_awaited_once_with(
            "team:team-1", "org-1", "cred-1"
        )
    else:
        rpc.get_owner_credential.assert_awaited_once_with(
            owner_key="team:team-1", organization_id="org-1", credential_id="cred-1"
        )


@pytest.mark.parametrize(
    "call",
    [
        lambda store: store.add_creds("team:team-1", _key()),
        lambda store: store.delete_creds_by_id("team:team-1", "cred-1"),
        lambda store: store.upsert_single_provider_creds("team:team-1", _key()),
        lambda store: store.add_managed_credential("team:team-1", _key(managed=True)),
        lambda store: store._set_user_integration_creds("team:team-1", []),
        lambda store: store.get_user_integrations("team:team-1"),
        lambda store: store.store_state_token("team:team-1", "github", ["repo"]),
        lambda store: store.verify_state_token("team:team-1", "token", "github"),
        lambda store: store.peek_state_token("team:team-1", "token", "github"),
        lambda store: store.consume_state_token("team:team-1", "token", "github"),
    ],
    ids=[
        "add",
        "delete",
        "upsert",
        "add managed",
        "replace the list",
        "integrations record",
        "store state",
        "verify state",
        "peek state",
        "consume state",
    ],
)
@pytest.mark.asyncio
async def test_a_shared_store_refuses_what_only_a_person_has(mocker, call):
    """Adding, removing and replacing a team's or the organization's
    connections go through `shared_credential_access`, where the caller's
    role is checked, and an integrations record (sign-in state, managed
    credentials) is a person's: the store refuses each before reading or
    writing anything."""
    store = SharedCredentialsStore().scoped("org-1")
    mocker.patch.object(store, "locked_user_integrations", _no_lock)
    db_manager = mocker.patch.object(
        SharedCredentialsStore, "db_manager", new_callable=PropertyMock
    )
    data = _patch_data(mocker, connected=True, row=None)

    with pytest.raises(InvalidInputError):
        await call(store)

    db_manager.assert_not_called()
    data.get_owner_credentials.assert_not_awaited()
    data.get_owner_credential.assert_not_awaited()
    data.update_owner_credential.assert_not_awaited()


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


def _patch_data(mocker, *, connected: bool, row: OAuth2Credentials | None) -> MagicMock:
    """The store's database reads and its one-row write, connected or not."""
    mocker.patch(
        "backend.integrations.shared_credentials_store.prisma.is_connected",
        return_value=connected,
    )
    data = MagicMock(
        get_owner_credential=AsyncMock(return_value=row),
        get_owner_credentials=AsyncMock(),
        update_owner_credential=AsyncMock(),
    )
    mocker.patch(
        "backend.integrations.shared_credentials_store.shared_credentials", data
    )
    return data


def _key(*, managed: bool = False) -> APIKeyCredentials:
    return APIKeyCredentials(
        provider="openai", api_key=SecretStr("sk-1"), is_managed=managed
    )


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
