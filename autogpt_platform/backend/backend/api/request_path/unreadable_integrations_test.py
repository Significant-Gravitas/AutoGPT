"""A person whose integrations record can't be read: they can still sign in to a
service, and the record stays as it is until it can be read again. End to end through
the web app's routes, Postgres and Redis; only the provider is faked."""

import asyncio
import logging
from collections.abc import AsyncIterator
from datetime import datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.utils.synchronize import AsyncRedisKeyedMutex
from cryptography.fernet import Fernet
from prisma.models import IntegrationCredential, User
from pydantic import SecretStr, ValidationError

from backend.api.features.integrations import router
from backend.api.request_path.conftest import Account, Accounts
from backend.data import org_migration, shared_credentials
from backend.data import user as user_db
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.data.model import (
    CREDENTIALS_ADAPTER,
    APIKeyCredentials,
    OAuth2Credentials,
    UserIntegrations,
)
from backend.data.redis_client import get_redis_async
from backend.integrations import credentials_store
from backend.integrations.credentials_store import IntegrationCredentialsStore
from backend.integrations.managed_credentials import ensure_managed_credential
from backend.integrations.managed_providers.ayrshare import AyrshareManagedProvider
from backend.util import service as service_module
from backend.util import service_auth
from backend.util.encryption import JSONCryptor
from backend.util.exceptions import UnreadableIntegrationsError
from backend.util.service import get_service_client
from backend.util.settings import Settings

pytestmark = pytest.mark.asyncio(loop_scope="session")

OLD_LOGIN = APIKeyCredentials(
    provider="github", title="Old", api_key=SecretStr("SECRET-OLD")
)


@pytest.fixture(autouse=True)
def provider(monkeypatch: pytest.MonkeyPatch) -> None:
    async def exchange(*_: object) -> OAuth2Credentials:
        return OAuth2Credentials(
            provider="github",
            username="octocat",
            access_token=SecretStr("SECRET-NEW"),
            scopes=["repo"],
        )

    handler = MagicMock(
        get_login_url=MagicMock(return_value="https://github.com/login"),
        handle_default_scopes=lambda scopes: scopes,
        exchange_code_for_tokens=AsyncMock(side_effect=exchange),
    )
    monkeypatch.setattr(
        router, "_get_provider_oauth_handler", MagicMock(return_value=handler)
    )


@pytest_asyncio.fixture(
    loop_scope="session", params=["under another key", "not valid any more"]
)
async def person(accounts: Accounts, request: pytest.FixtureRequest) -> Account:
    """Whose record can't be read."""
    person = await accounts.personal()
    record = UserIntegrations(credentials=[OLD_LOGIN]).model_dump(exclude_none=True)
    cryptor = JSONCryptor()
    if request.param == "under another key":
        cryptor = JSONCryptor(Fernet.generate_key().decode())
    else:
        # Short, so that the error's text quotes all of it.
        record["credentials"] = [{"api_key": "SECRET-OLD"}]
    await User.prisma().update(
        where={"id": person.user_id}, data={"integrations": cryptor.encrypt(record)}
    )
    return person


async def _record(person: Account) -> str:
    return (
        await User.prisma().find_unique_or_raise(where={"id": person.user_id})
    ).integrations


async def test_signing_in_works_and_leaves_the_record_alone(
    api: httpx.AsyncClient, person: Account, caplog: pytest.LogCaptureFixture
) -> None:
    before = await _record(person)

    started = await api.get(
        "/api/integrations/github/login",
        params={"scopes": "repo"},
        headers=person.headers(),
    )
    assert started.status_code == 200, started.text
    finish = {"code": "code", "state_token": started.json()["state_token"]}
    done = await api.post(
        "/api/integrations/github/callback", json=finish, headers=person.headers()
    )
    assert done.status_code == 200, done.text
    again = await api.post(
        "/api/integrations/github/callback", json=finish, headers=person.headers()
    )

    assert again.status_code == 400, again.text
    assert await _record(person) == before
    logins = await api.get("/api/integrations/credentials", headers=person.headers())
    assert done.json()["id"] in {login["id"] for login in logins.json()}
    assert "can't be read, so a sign-in started without it" in caplog.text
    assert "SECRET" not in caplog.text


@pytest_asyncio.fixture(loop_scope="session")
async def database_service(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[DatabaseManagerAsyncClient]:
    """The store reads and writes the record through the database service, as it does
    in a process with no database connection of its own."""
    settings = Settings()
    settings.secrets.internal_api_key = "unreadable-test-key-0123456789abcdef"
    monkeypatch.setattr(service_auth, "Settings", lambda: settings)
    client = get_service_client(DatabaseManagerAsyncClient)
    inner: Any = client
    app = DatabaseManager().build_fastapi_app()
    async with httpx.AsyncClient(
        # Raises what only the catch-all handles, which logs an error for Sentry and
        # drops the connection.
        transport=httpx.ASGITransport(app=app),
        base_url="http://database",
        headers=service_auth.internal_auth_headers(),
    ) as http:
        inner._async_clients[asyncio.get_running_loop()] = http
        monkeypatch.setattr(IntegrationCredentialsStore, "db_manager", client)
        yield client


async def test_a_sign_in_works_through_the_database_service_too(
    person: Account,
    database_service: DatabaseManagerAsyncClient,
    caplog: pytest.LogCaptureFixture,
) -> None:
    before = await _record(person)
    with pytest.raises(UnreadableIntegrationsError):
        await database_service.get_user_integrations(person.user_id)

    store = IntegrationCredentialsStore()
    token, _ = await store.store_state_token(person.user_id, "github", ["repo"])
    here = (person.user_id, token, "github")

    assert await store.peek_state_token(*here) is not None
    assert await store.verify_state_token(*here) is not None
    assert await store.verify_state_token(*here) is None
    assert await _record(person) == before
    errors = {r.name for r in caplog.records if r.levelno >= logging.ERROR}
    assert not errors & {service_module.__name__, credentials_store.__name__}


async def test_a_kept_sign_in_that_isnt_valid_any_more_reads_as_none(
    person: Account,
) -> None:
    store = IntegrationCredentialsStore()
    token, _ = await store.store_state_token(person.user_id, "github", ["repo"])
    here = (person.user_id, token, "github")
    assert await store.peek_state_token(*here) is not None
    _, kept = credentials_store._state_keys(person.user_id, token)
    redis = await get_redis_async()
    await redis.set(kept, JSONCryptor().encrypt({"token": token}), ex=60)

    assert await store.peek_state_token(*here) is None
    assert await store.verify_state_token(*here) is None


async def test_a_polled_sign_in_is_found_again_and_can_be_taken_once(
    person: Account, accounts: Accounts
) -> None:
    somebody_else = await accounts.personal()
    await User.prisma().update(
        where={"id": somebody_else.user_id},
        data={"integrations": await _record(person)},
    )
    store = IntegrationCredentialsStore()
    token, _ = await store.store_state_token(person.user_id, "github", ["repo"])
    here = (person.user_id, token, "github")

    for _ in range(2):
        found = await store.peek_state_token(*here)
        assert found is not None and found.scopes == ["repo"]
    assert await store.consume_state_token(person.user_id, token, "google") is None
    others = (somebody_else.user_id, token, "github")
    assert await store.consume_state_token(*others) is None
    assert await store.consume_state_token(*here) is not None
    assert await store.consume_state_token(*here) is None
    assert await store.peek_state_token(*here) is None


async def test_of_two_that_take_a_sign_in_at_once_one_gets_it(
    person: Account, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Also without the store's lock, which can run out."""
    store = IntegrationCredentialsStore()
    token, _ = await store.store_state_token(person.user_id, "github", ["repo"])
    redis = await get_redis_async()
    both_have_read = asyncio.Barrier(2)

    async def read(key: str) -> Any:
        stored = await redis.get(key)
        await both_have_read.wait()
        return stored

    slow = MagicMock(get=read, eval=redis.eval)
    monkeypatch.setattr(
        credentials_store, "get_redis_async", AsyncMock(return_value=slow)
    )

    async with asyncio.timeout(5):
        got = await asyncio.gather(
            *(
                store._state_kept_in_redis(person.user_id, token, "github", take=True)
                for _ in range(2)
            )
        )

    assert sorted(state is not None for state in got) == [False, True]


@pytest.mark.parametrize("read_as", ["empty", "with another sign-in"])
async def test_a_sign_in_goes_on_when_the_record_can_be_read_again(
    person: Account, read_as: str
) -> None:
    store = IntegrationCredentialsStore()
    token, _ = await store.store_state_token(person.user_id, "github", ["repo"])
    here = (person.user_id, token, "github")

    await user_db.update_user_integrations(person.user_id, UserIntegrations())
    other = None
    if read_as == "with another sign-in":
        other, _ = await store.store_state_token(person.user_id, "github", ["gist"])

    assert await store.peek_state_token(*here) is not None
    assert await store.verify_state_token(*here) is not None
    assert await store.verify_state_token(*here) is None
    pending = (await user_db.get_user_integrations(person.user_id)).oauth_states
    assert [state.token for state in pending] == ([other] if other else [])


async def test_a_sign_in_ends_at_its_own_time_and_not_when_redis_forgets_it(
    person: Account, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Redis counts from when it was kept, which can be later than its start."""
    store = IntegrationCredentialsStore()
    token, _ = await store.store_state_token(person.user_id, "github", ["repo"])
    here = (person.user_id, token, "github")
    assert await store.peek_state_token(*here) is not None

    clock = MagicMock(wraps=datetime)
    clock.now.side_effect = lambda tz: datetime.now(tz) + timedelta(seconds=601)
    monkeypatch.setattr(credentials_store, "datetime", clock)

    assert await store.peek_state_token(*here) is None
    assert await store.verify_state_token(*here) is None


async def _done(value: Any) -> Any:
    return value


def _locks_of(redis: Any) -> Any:
    return lambda _store: _done(AsyncRedisKeyedMutex(redis))


async def test_an_account_starts_no_more_sign_ins_at_once_than_it_may(
    api: httpx.AsyncClient, person: Account, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As with a record that can be read: one that is finished or has run out makes
    room for another."""
    monkeypatch.setattr(credentials_store, "MAX_PENDING_OAUTH_STATES_PER_USER", 3)
    store = IntegrationCredentialsStore()

    async def start() -> httpx.Response:
        return await api.get(
            "/api/integrations/github/login",
            params={"scopes": "repo"},
            headers=person.headers(),
        )

    assert (await start()).status_code == 200
    await store.store_state_token(
        person.user_id, "github", ["repo"], expires_in_seconds=1
    )
    await asyncio.sleep(1.1)
    # All eight have got as far as asking for a place before any of them is counted.
    redis = await get_redis_async()
    all_have_come = asyncio.Barrier(8)

    async def keep(*args: Any) -> Any:
        await all_have_come.wait()
        return await redis.eval(*args)

    together = MagicMock(wraps=redis, eval=keep)
    with monkeypatch.context() as at_once:
        at_once.setattr(credentials_store, "get_redis_async", lambda: _done(together))
        at_once.setattr(IntegrationCredentialsStore, "locks", _locks_of(redis))
        async with asyncio.timeout(20):
            answers = await asyncio.gather(*(start() for _ in range(8)))

    started = [answer for answer in answers if answer.status_code == 200]
    assert len(started) == 2
    for refused in set(answers) - set(started):
        assert refused.status_code == 400
        assert "at most 3 pending sign-ins" in refused.json()["detail"]

    done = await api.post(
        "/api/integrations/github/callback",
        json={"code": "code", "state_token": started[0].json()["state_token"]},
        headers=person.headers(),
    )
    assert done.status_code == 200, done.text
    assert [(await start()).status_code for _ in range(2)] == [200, 400]


@pytest.fixture
def ayrshare(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock(
        create_profile=AsyncMock(return_value=MagicMock(profileKey="new-profile"))
    )
    monkeypatch.setattr(
        "backend.integrations.managed_providers.ayrshare.AyrshareClient",
        MagicMock(return_value=client),
    )
    return client


async def test_setting_up_ayrshare_fails_and_makes_no_second_profile(
    person: Account, ayrshare: MagicMock
) -> None:
    """The key of the one the person has may be in the record."""
    store, setup = IntegrationCredentialsStore(), AyrshareManagedProvider()

    with pytest.raises(UnreadableIntegrationsError):
        await setup.provision(person.user_id, store)

    assert not await ensure_managed_credential(person.user_id, store, setup)
    ayrshare.create_profile.assert_not_awaited()


async def test_an_organizations_ayrshare_doesnt_need_the_persons_record(
    person: Account, accounts: Accounts, ayrshare: MagicMock
) -> None:
    org_id, _ = await accounts.team_org(person)
    store = IntegrationCredentialsStore().scoped(org_id)

    made = await AyrshareManagedProvider().provision(person.user_id, store)

    assert isinstance(made, APIKeyCredentials)
    assert made.api_key.get_secret_value() == "new-profile"


async def test_no_edit_and_no_migration_writes_over_the_record(
    person: Account, caplog: pytest.LogCaptureFixture
) -> None:
    before = await _record(person)

    with pytest.raises(UnreadableIntegrationsError) as refused:
        async with IntegrationCredentialsStore().edit_user_integrations(person.user_id):
            pytest.fail("there is nothing to edit")
    await User.prisma().update(
        where={"id": person.user_id},
        data={"metadata": user_db.SafeJson({"integration_credentials": []})},
    )
    await user_db.migrate_and_encrypt_user_integrations()
    await org_migration.migrate_credentials_to_table()

    assert await _record(person) == before
    metadata = (
        await User.prisma().find_unique_or_raise(where={"id": person.user_id})
    ).metadata
    assert metadata == {"integration_credentials": []}
    assert refused.value.__context__ is None
    assert f"cannot decrypt blob for user {person.user_id}" in caplog.text
    assert "SECRET" not in caplog.text


async def test_a_teams_login_that_isnt_valid_is_logged_without_its_value(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The error's text holds it: the login is short enough to be quoted whole."""
    payload = {"api_key": "SECRET-OLD"}
    with pytest.raises(ValidationError, match="SECRET-OLD"):
        CREDENTIALS_ADAPTER.validate_python(payload)
    row = IntegrationCredential.model_construct(
        id="cred-1", encryptedPayload=JSONCryptor().encrypt(payload)
    )

    with caplog.at_level(logging.ERROR):
        assert shared_credentials.to_shared_credential(row) is None

    assert "cred-1; skipping: ValidationError" in caplog.text
    assert "SECRET" not in caplog.text
