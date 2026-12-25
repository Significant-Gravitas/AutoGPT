from contextlib import asynccontextmanager
from test import e2e_test_data
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import bcrypt
import pytest
from cryptography.fernet import Fernet

from backend.util.encryption import JSONCryptor


@pytest.fixture
def seeded_credentials(monkeypatch):
    old_cryptor = JSONCryptor(Fernet.generate_key().decode())
    current_cryptor = JSONCryptor(Fernet.generate_key().decode())
    users = [SimpleNamespace(id=str(uuid4())) for _ in e2e_test_data.SEEDED_TEST_EMAILS]
    rows = []
    for user in users:
        credential_id = str(uuid4())
        rows.append(
            SimpleNamespace(
                id=credential_id,
                ownerId=user.id,
                encryptedPayload=old_cryptor.encrypt(
                    e2e_test_data.make_seed_credential(credential_id).model_dump()
                ),
            )
        )

    async def update(*, where, data):
        row = next(row for row in rows if row.id == where["id"])
        row.encryptedPayload = data["encryptedPayload"]
        return row

    db = SimpleNamespace(
        user=SimpleNamespace(find_many=AsyncMock(return_value=users)),
        integrationcredential=SimpleNamespace(
            find_many=AsyncMock(return_value=rows), update=AsyncMock(side_effect=update)
        ),
    )
    monkeypatch.setattr(e2e_test_data, "prisma", db)
    monkeypatch.setattr(e2e_test_data, "JSONCryptor", lambda: current_cryptor)
    return db, rows, current_cryptor


async def test_cached_credentials_remain_readable_with_a_fresh_key(seeded_credentials):
    db, rows, cryptor = seeded_credentials
    assert all(cryptor.decrypt(row.encryptedPayload) == {} for row in rows)
    await e2e_test_data.refresh_seeded_credentials()
    assert db.integrationcredential.update.await_count == len(rows)
    for row in rows:
        assert (
            cryptor.decrypt(row.encryptedPayload)
            == e2e_test_data.make_seed_credential(row.id).model_dump()
        )
    db.user.find_many.assert_awaited_once_with(
        where={"email": {"in": e2e_test_data.SEEDED_TEST_EMAILS}}
    )
    db.integrationcredential.find_many.assert_awaited_once_with(
        where={
            "ownerType": e2e_test_data.prisma_enums.CredentialOwnerType.USER,
            "ownerId": {"in": sorted(row.ownerId for row in rows)},
            "provider": "github",
            "displayName": "Kitchen-sink GitHub",
        }
    )


async def test_missing_seeded_user_fails_before_updates(seeded_credentials):
    db, _, _ = seeded_credentials
    db.user.find_many.return_value = db.user.find_many.return_value[:-1]
    with pytest.raises(ValueError, match="owners are missing"):
        await e2e_test_data.refresh_seeded_credentials()
    db.integrationcredential.update.assert_not_awaited()


@pytest.mark.parametrize(
    "invalid_rows", ["missing", "duplicate_owner", "foreign_owner"]
)
async def test_incomplete_or_wrong_fixture_set_fails_closed(
    seeded_credentials, invalid_rows
):
    db, rows, _ = seeded_credentials
    if invalid_rows == "missing":
        db.integrationcredential.find_many.return_value = rows[:-1]
    elif invalid_rows == "duplicate_owner":
        rows[-1].ownerId = rows[0].ownerId
    else:
        rows[-1].ownerId = str(uuid4())
    with pytest.raises(ValueError, match="one marked credential per seeded user"):
        await e2e_test_data.refresh_seeded_credentials()
    db.integrationcredential.update.assert_not_awaited()


async def test_database_update_failure_is_not_swallowed(seeded_credentials):
    db, _, _ = seeded_credentials
    db.integrationcredential.update.side_effect = RuntimeError("update failed")
    with pytest.raises(RuntimeError, match="update failed"):
        await e2e_test_data.refresh_seeded_credentials()


@pytest.mark.parametrize("returned_row", ["missing", "stale"])
async def test_failed_encryption_verification_is_not_swallowed(
    seeded_credentials, returned_row
):
    db, rows, _ = seeded_credentials
    db.integrationcredential.update.side_effect = None
    db.integrationcredential.update.return_value = (
        None if returned_row == "missing" else rows[0]
    )
    with pytest.raises(ValueError, match="encryption verification"):
        await e2e_test_data.refresh_seeded_credentials()


@pytest.mark.parametrize("refresh_only", [False, True])
async def test_command_routes_without_reseeding_cached_data(monkeypatch, refresh_only):
    db = SimpleNamespace(connect=AsyncMock(), disconnect=AsyncMock())
    creator = SimpleNamespace(create_all_test_data=AsyncMock())
    factory = Mock(return_value=creator)
    refresh = AsyncMock()
    client = SimpleNamespace(timeout=600.0)
    monkeypatch.setattr(e2e_test_data, "prisma", db)
    monkeypatch.setattr(e2e_test_data, "TestDataCreator", factory)
    monkeypatch.setattr(e2e_test_data, "refresh_seeded_credentials", refresh)
    monkeypatch.setattr(e2e_test_data, "get_embedding_client", lambda: client)
    args = ["e2e_test_data.py"]
    if refresh_only:
        args.append("--refresh-credentials-only")
    monkeypatch.setattr("sys.argv", args)
    await e2e_test_data.main()
    db.connect.assert_awaited_once()
    db.disconnect.assert_awaited_once()
    if refresh_only:
        refresh.assert_awaited_once()
        factory.assert_not_called()
        assert client.timeout == 600.0
    else:
        creator.create_all_test_data.assert_awaited_once()
        refresh.assert_not_awaited()
        assert client.timeout == e2e_test_data.EMBEDDING_REQUEST_TIMEOUT_SECONDS


async def test_refresh_command_disconnects_and_propagates_failure(monkeypatch):
    db = SimpleNamespace(connect=AsyncMock(), disconnect=AsyncMock())
    monkeypatch.setattr(e2e_test_data, "prisma", db)
    monkeypatch.setattr(
        e2e_test_data,
        "refresh_seeded_credentials",
        AsyncMock(side_effect=ValueError("invalid seeded credential")),
    )
    monkeypatch.setattr("sys.argv", ["e2e_test_data.py", "--refresh-credentials-only"])
    with pytest.raises(ValueError, match="invalid seeded credential"):
        await e2e_test_data.main()
    db.disconnect.assert_awaited_once()


SEED_EMAIL = "e2e.qa.auth@example.com"
SEED_PASSWORD = "testpassword123"  # pragma: allowlist secret


@pytest.fixture
def auth_tx(monkeypatch):
    tx = SimpleNamespace(
        authuser=SimpleNamespace(
            find_unique=AsyncMock(return_value=None),
            create=AsyncMock(side_effect=lambda data: SimpleNamespace(**data)),
        ),
        authaccount=SimpleNamespace(
            find_many=AsyncMock(return_value=[]),
            create=AsyncMock(),
            update=AsyncMock(),
        ),
        exits=[],
    )

    @asynccontextmanager
    async def transaction():
        try:
            yield tx
        except BaseException as e:
            tx.exits.append(e)
            raise
        tx.exits.append(None)

    monkeypatch.setattr(e2e_test_data, "transaction", transaction)
    monkeypatch.setattr(e2e_test_data, "prisma", SimpleNamespace())
    return tx


def _signs_in(password_hash):
    return bcrypt.checkpw(SEED_PASSWORD.encode(), password_hash.encode())


async def test_new_user_and_credential_are_created_in_one_transaction(auth_tx):
    user_id = await e2e_test_data.TestDataCreator._ensure_auth_user(
        SEED_EMAIL, SEED_PASSWORD
    )
    auth_tx.authuser.find_unique.assert_awaited_once_with(where={"email": SEED_EMAIL})
    auth_tx.authuser.create.assert_awaited_once()
    account = auth_tx.authaccount.create.await_args.kwargs["data"]
    assert account["userId"] == account["accountId"] == user_id
    assert account["providerId"] == "credential"
    assert _signs_in(account["password"])
    auth_tx.authaccount.update.assert_not_awaited()
    assert auth_tx.exits == [None]


async def test_failed_credential_create_aborts_the_transaction(auth_tx):
    auth_tx.authaccount.create.side_effect = RuntimeError("insert failed")
    with pytest.raises(RuntimeError, match="insert failed"):
        await e2e_test_data.TestDataCreator._ensure_auth_user(SEED_EMAIL, SEED_PASSWORD)
    auth_tx.authuser.create.assert_awaited_once()
    assert [type(e) for e in auth_tx.exits] == [RuntimeError]


async def test_existing_user_without_credential_gets_one(auth_tx):
    auth_tx.authuser.find_unique.return_value = SimpleNamespace(id="user-1")
    assert (
        await e2e_test_data.TestDataCreator._ensure_auth_user(SEED_EMAIL, SEED_PASSWORD)
        == "user-1"
    )
    auth_tx.authuser.create.assert_not_awaited()
    auth_tx.authaccount.find_many.assert_awaited_once_with(
        where={"userId": "user-1", "providerId": "credential"}
    )
    account = auth_tx.authaccount.create.await_args.kwargs["data"]
    assert account["userId"] == account["accountId"] == "user-1"
    assert _signs_in(account["password"])


@pytest.mark.parametrize(
    "stored_password",
    [
        bcrypt.hashpw(b"another-password", bcrypt.gensalt(4)).decode(),
        "c2FsdA==:not-a-bcrypt-hash",
        None,
    ],
    ids=["other_password", "other_algorithm", "no_password"],
)
async def test_existing_stale_credential_is_reset(auth_tx, stored_password):
    auth_tx.authuser.find_unique.return_value = SimpleNamespace(id="user-1")
    auth_tx.authaccount.find_many.return_value = [
        SimpleNamespace(id="account-1", password=stored_password)
    ]
    await e2e_test_data.TestDataCreator._ensure_auth_user(SEED_EMAIL, SEED_PASSWORD)
    auth_tx.authaccount.create.assert_not_awaited()
    update = auth_tx.authaccount.update.await_args.kwargs
    assert update["where"] == {"id": "account-1"}
    assert _signs_in(update["data"]["password"])


async def test_every_stale_duplicate_credential_is_reset(auth_tx):
    matching = bcrypt.hashpw(SEED_PASSWORD.encode(), bcrypt.gensalt(4)).decode()
    auth_tx.authuser.find_unique.return_value = SimpleNamespace(id="user-1")
    auth_tx.authaccount.find_many.return_value = [
        SimpleNamespace(id="account-1", password=matching),
        SimpleNamespace(id="account-2", password=None),
        SimpleNamespace(id="account-3", password="not-a-bcrypt-hash"),
    ]
    await e2e_test_data.TestDataCreator._ensure_auth_user(SEED_EMAIL, SEED_PASSWORD)
    auth_tx.authaccount.create.assert_not_awaited()
    updates = [call.kwargs for call in auth_tx.authaccount.update.await_args_list]
    assert [u["where"] for u in updates] == [{"id": "account-2"}, {"id": "account-3"}]
    assert all(_signs_in(u["data"]["password"]) for u in updates)


async def test_existing_matching_credential_is_left_alone(auth_tx):
    auth_tx.authuser.find_unique.return_value = SimpleNamespace(id="user-1")
    auth_tx.authaccount.find_many.return_value = [
        SimpleNamespace(
            id="account-1",
            password=bcrypt.hashpw(SEED_PASSWORD.encode(), bcrypt.gensalt(4)).decode(),
        )
    ]
    await e2e_test_data.TestDataCreator._ensure_auth_user(SEED_EMAIL, SEED_PASSWORD)
    auth_tx.authuser.create.assert_not_awaited()
    auth_tx.authaccount.create.assert_not_awaited()
    auth_tx.authaccount.update.assert_not_awaited()
