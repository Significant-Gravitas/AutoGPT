"""A person whose integrations record can't be read: they can still sign in to a
service, and the record stays as it is until it can be read again. End to end through
the web app's routes, Postgres and Redis; only the provider is faked."""

import asyncio
import logging
from datetime import datetime, timedelta
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from prisma.models import IntegrationCredential, User
from pydantic import SecretStr

from backend.api.features.integrations import router
from backend.api.request_path.conftest import Account, Accounts
from backend.data import org_migration, shared_credentials
from backend.data import user as user_db
from backend.data.model import APIKeyCredentials, OAuth2Credentials, UserIntegrations
from backend.integrations import credentials_store
from backend.integrations.credentials_store import IntegrationCredentialsStore
from backend.util.encryption import JSONCryptor
from backend.util.exceptions import UnreadableIntegrationsError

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
        del record["credentials"][0]["type"]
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


async def test_a_sign_in_that_is_polled_is_found_until_one_caller_takes_it(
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
    payload = OLD_LOGIN.model_dump()
    del payload["type"]
    row = IntegrationCredential.model_construct(
        id="cred-1", encryptedPayload=JSONCryptor().encrypt(payload)
    )

    with caplog.at_level(logging.ERROR):
        assert shared_credentials.to_shared_credential(row) is None

    assert "cred-1; skipping: ValidationError" in caplog.text
    assert "SECRET" not in caplog.text
