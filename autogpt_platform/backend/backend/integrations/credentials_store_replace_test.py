"""A full-list credential replace, seen by a concurrent reader, on the real database.

Credential reads take no lock (#15389), so a reader can run in the middle of a
replace. Committed row by row, the replace showed that reader the new
credential next to the one it supersedes: discovery offered both, and token
selection could pick the one about to be revoked. The reader must see the old
list or the new one, never a mix.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from typing import Literal

import pytest
import pytest_asyncio
from cryptography.fernet import Fernet
from prisma.actions import IntegrationCredentialActions
from prisma.models import IntegrationCredential
from pydantic import SecretStr

from backend.data import user as user_db
from backend.data.model import APIKeyCredentials
from backend.data.user import get_or_create_user
from backend.integrations.credentials_store import IntegrationCredentialsStore
from backend.integrations.managed_credentials import get_managed_providers
from backend.integrations.managed_providers import register_all
from backend.integrations.providers import MANAGED_PROVIDERS
from backend.util.encryption import JSONCryptor
from backend.util.exceptions import ConflictError
from backend.util.test import SpinTestServer

_STALL = 5.0


async def _user() -> str:
    suffix = uuid.uuid4().hex[:8]
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"creds-replace-{suffix}@example.com",
            "name": "Credentials Owner",
        }
    )
    return user.id


def _api_key(provider: str, *, managed: bool = False) -> APIKeyCredentials:
    return APIKeyCredentials(
        id=str(uuid.uuid4()),
        provider=provider,
        api_key=SecretStr(f"sk-{uuid.uuid4().hex}"),
        title=provider,
        is_managed=managed,
    )


async def _persisted_ids(
    store: IntegrationCredentialsStore, user_id: str, ours: set[str]
) -> set[str]:
    """The ids *user_id* is offered, out of the ones this test created."""
    return {c.id for c in await store.get_all_creds(user_id)} & ours


async def _wait_for(event: asyncio.Event, what: str) -> None:
    try:
        await asyncio.wait_for(event.wait(), timeout=_STALL)
    except TimeoutError:
        pytest.fail(f"timed out after {_STALL}s waiting for {what}")


@pytest.mark.asyncio(loop_scope="session")
async def test_readers_during_a_replace_see_the_old_list_or_the_new_one(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    store = IntegrationCredentialsStore()
    user_id = await _user()
    unrelated = _api_key("github")
    superseded = _api_key("openai", managed=True)
    replacement = _api_key("openai", managed=True)
    await store.add_creds(user_id, unrelated)
    await store.add_managed_credential(user_id, superseded)

    ours = {unrelated.id, superseded.id, replacement.id}
    before = {unrelated.id, superseded.id}
    after = {unrelated.id, replacement.id}
    assert await _persisted_ids(store, user_id, ours) == before

    # Hold the replace between creating the new row and revoking the old one.
    created = asyncio.Event()
    release = asyncio.Event()
    create = IntegrationCredentialActions.create

    async def create_then_hold(self, *args, **kwargs):
        row = await create(self, *args, **kwargs)
        created.set()
        await release.wait()
        return row

    monkeypatch.setattr(IntegrationCredentialActions, "create", create_then_hold)

    writer = asyncio.create_task(
        store.add_managed_credential(user_id, replacement),
    )
    try:
        await _wait_for(created, "the replace to create its new row")
        seen = await asyncio.wait_for(
            asyncio.gather(*(_persisted_ids(store, user_id, ours) for _ in range(5))),
            timeout=_STALL,
        )
    finally:
        release.set()
        await asyncio.wait_for(writer, timeout=_STALL)

    assert all(ids == before for ids in seen), (
        f"a reader saw a mixed list mid-replace: {seen}; "
        f"expected only {before} until the replace commits"
    )
    assert await _persisted_ids(store, user_id, ours) == after


@pytest.mark.asyncio(loop_scope="session")
async def test_a_replace_that_fails_partway_leaves_the_old_list(
    server: SpinTestServer, monkeypatch: pytest.MonkeyPatch
):
    store = IntegrationCredentialsStore()
    user_id = await _user()
    unrelated = _api_key("github")
    superseded = _api_key("openai", managed=True)
    replacement = _api_key("openai", managed=True)
    await store.add_creds(user_id, unrelated)
    await store.add_managed_credential(user_id, superseded)
    ours = {unrelated.id, superseded.id, replacement.id}

    update = IntegrationCredentialActions.update

    async def fail_to_revoke(self, *args, **kwargs):
        if kwargs.get("data") == {"status": "revoked"}:
            raise RuntimeError("revocation failed")
        return await update(self, *args, **kwargs)

    monkeypatch.setattr(IntegrationCredentialActions, "update", fail_to_revoke)

    with pytest.raises(RuntimeError, match="revocation failed"):
        await store.add_managed_credential(user_id, replacement)

    assert await _persisted_ids(store, user_id, ours) == {unrelated.id, superseded.id}


Save = Literal["add", "update", "remove", "replace a provider's", "add a managed one"]


async def _save(
    store: IntegrationCredentialsStore,
    user_id: str,
    how: Save,
    login: APIKeyCredentials,
) -> list[APIKeyCredentials]:
    """What is there afterwards, of *login* and what was saved."""
    if how == "update":
        renamed = login.model_copy(update={"title": "New"})
        await store.update_creds(user_id, renamed)
        return [renamed]
    if how == "remove":
        await store.delete_creds_by_id(user_id, login.id)
        return []
    new = _api_key("notion", managed=how == "add a managed one")
    if how == "add":
        await store.add_creds(user_id, new)
    elif how == "replace a provider's":
        await store.upsert_single_provider_creds(user_id, new)
    else:
        await store.add_managed_credential(user_id, new)
    return [login, new]


@pytest_asyncio.fixture(loop_scope="session")
async def owner(server: SpinTestServer) -> AsyncIterator[str]:
    user_id = await _user()
    yield user_id
    await IntegrationCredential.prisma().delete_many(where={"ownerId": user_id})


async def _make_unreadable(login: APIKeyCredentials) -> str:
    """Saves it under another encryption key, as after a mix-up of the keys, and
    returns what was saved before."""
    rows = IntegrationCredential.prisma()
    before = await rows.find_unique_or_raise(where={"id": login.id})
    other_key = JSONCryptor(Fernet.generate_key().decode())
    await rows.update(
        where={"id": login.id},
        data={"encryptedPayload": other_key.encrypt(login.model_dump())},
    )
    return before.encryptedPayload


async def _status(login: APIKeyCredentials) -> str:
    rows = IntegrationCredential.prisma()
    return (await rows.find_unique_or_raise(where={"id": login.id})).status


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "how", ["add", "update", "remove", "replace a provider's", "add a managed one"]
)
async def test_a_login_that_cant_be_read_is_there_again_after_a_save(
    owner: str, how: Save
):
    """Once it can be read again, it's still the person's."""
    store = IntegrationCredentialsStore()
    unread, login = _api_key("github"), _api_key("openai")
    await store.add_creds(owner, unread)
    await store.add_creds(owner, login)
    readable = await _make_unreadable(unread)
    assert await user_db.get_user_credentials(owner) == [login]

    left = await _save(store, owner, how, login)

    assert await user_db.get_user_credentials(owner) == left
    await IntegrationCredential.prisma().update(
        where={"id": unread.id}, data={"encryptedPayload": readable}
    )
    assert await user_db.get_user_credentials(owner) == [unread, *left]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("how", ["by its id", "with its service's logins"])
async def test_a_login_that_cant_be_read_goes_when_that_is_meant(owner: str, how: str):
    store = IntegrationCredentialsStore()
    unread, other, unread_too = _api_key("openai"), _api_key("github"), _api_key("exa")
    for login in (unread, other, unread_too):
        await store.add_creds(owner, login)
    await _make_unreadable(unread)
    await _make_unreadable(unread_too)

    if how == "by its id":
        await store.delete_creds_by_id(owner, unread.id)
        left = [other]
    else:
        new = _api_key("openai")
        await store.upsert_single_provider_creds(owner, new)
        left = [other, new]

    assert await _status(unread) == "revoked"
    assert await _status(unread_too) == "active"
    assert await user_db.get_user_credentials(owner) == left


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("managed", [True, False])
async def test_one_that_may_be_managed_by_autogpt_isnt_removed_unread(
    owner: str, managed: bool
):
    """Which of the two it is can't be read either."""
    store = IntegrationCredentialsStore()
    unread, other = _api_key("ayrshare", managed=managed), _api_key("github")
    await store.add_creds(owner, other)
    await (store.add_managed_credential if managed else store.add_creds)(owner, unread)
    await _make_unreadable(unread)

    with pytest.raises(ConflictError):
        await store.delete_creds_by_id(owner, unread.id)
    await store.upsert_single_provider_creds(owner, _api_key("ayrshare"))

    assert await _status(unread) == "active"
    assert other in await user_db.get_user_credentials(owner)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_login_with_nothing_saved_is_not_kept_nor_logged(
    owner: str, caplog: pytest.LogCaptureFixture
):
    """There is nothing to wait for, unlike with one that can't be read."""
    store = IntegrationCredentialsStore()
    emptied, login = _api_key("github"), _api_key("openai")
    await store.add_creds(owner, emptied)
    await store.add_creds(owner, login)
    await IntegrationCredential.prisma().update(
        where={"id": emptied.id}, data={"encryptedPayload": ""}
    )
    caplog.clear()

    assert await user_db.get_user_credentials(owner) == [login]
    new = _api_key("notion")
    await store.add_creds(owner, new)

    assert await user_db.get_user_credentials(owner) == [login, new]
    assert await _status(emptied) == "revoked"
    assert emptied.id not in caplog.text


@pytest.mark.asyncio(loop_scope="session")
async def test_a_removal_reaches_nobody_elses_login_that_cant_be_read(owner: str):
    store = IntegrationCredentialsStore()
    unread = _api_key("github")
    await store.add_creds(owner, unread)
    await _make_unreadable(unread)

    await store.delete_creds_by_id(await _user(), unread.id)

    assert await _status(unread) == "active"


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "why, said",
    [("another key", "it can't be decrypted"), ("a field is gone", "provider")],
)
async def test_the_log_says_why_a_login_was_kept_and_never_its_value(
    owner: str, caplog: pytest.LogCaptureFixture, why: str, said: str
):
    store = IntegrationCredentialsStore()
    unread = _api_key("github")
    await store.add_creds(owner, unread)
    if why == "another key":
        await _make_unreadable(unread)
    else:
        payload = unread.model_dump()
        del payload["provider"]
        await IntegrationCredential.prisma().update(
            where={"id": unread.id},
            data={"encryptedPayload": JSONCryptor().encrypt(payload)},
        )
    caplog.clear()

    await store.add_creds(owner, _api_key("notion"))

    lines = [r for r in caplog.records if unread.id in r.getMessage()]
    assert [(r.levelname, r.getMessage().split()[0]) for r in lines] == [
        ("ERROR", "Corrupt"),  # when the list was read
        ("WARNING", "Kept"),
    ]
    assert all(said in r.getMessage() for r in lines)
    assert unread.api_key.get_secret_value() not in caplog.text


def test_the_managed_services_are_the_registered_ones():
    register_all()
    assert MANAGED_PROVIDERS == set(get_managed_providers())
