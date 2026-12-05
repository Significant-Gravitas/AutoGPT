"""Tests for the mobile push device registry."""

import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from backend.data.mobile_push_device import (
    MAX_DEVICES_PER_USER,
    DeadPushToken,
    delete_mobile_push_device,
    delete_mobile_push_devices_by_token,
    get_deliverable_mobile_push_devices,
    register_mobile_push_device,
)
from backend.data.mobile_push_device_test_support import (
    FakeAuthSessions,
    FakeDevices,
    FakeTransaction,
    fake_session,
)

TOKEN = "ExponentPushToken[phone-1]"
USER_A = "user-a"
USER_B = "user-b"
SESSION_A = "session-a"
SESSION_B = "session-b"
EXPIRED_SESSION_A = "expired-session-a"
IMPERSONATED_SESSION_A = "impersonated-session-a"

MIGRATION = (
    Path(__file__).parents[2]
    / "migrations"
    / "20261204120000_add_mobile_push_device"
    / "migration.sql"
)


@pytest.fixture
def devices(mocker) -> FakeDevices:
    sessions = {
        SESSION_A: fake_session(USER_A, expires_in=timedelta(days=7)),
        SESSION_B: fake_session(USER_B, expires_in=timedelta(days=7)),
        EXPIRED_SESSION_A: fake_session(USER_A, expires_in=timedelta(days=1)),
        IMPERSONATED_SESSION_A: fake_session(
            USER_A, expires_in=timedelta(days=7), impersonated_by="admin-1"
        ),
    }
    fake_devices = FakeDevices(sessions)

    @asynccontextmanager
    async def fake_transaction():
        yield FakeTransaction(fake_devices)

    mocker.patch("backend.data.mobile_push_device.transaction", fake_transaction)
    mocker.patch(
        "backend.data.mobile_push_device.MobilePushDevice.prisma",
        return_value=fake_devices,
    )
    mocker.patch(
        "backend.data.mobile_push_device.AuthSession.prisma",
        return_value=FakeAuthSessions(sessions),
    )
    return fake_devices


@pytest.mark.asyncio
async def test_registering_a_token_moves_it_to_the_new_account(devices):
    await register_mobile_push_device(USER_A, SESSION_A, TOKEN, "ios", "0.3.0", True)
    await register_mobile_push_device(USER_B, SESSION_B, TOKEN, "ios", "0.3.0", True)

    assert await get_deliverable_mobile_push_devices(USER_A) == []
    assert [
        d.expo_push_token for d in await get_deliverable_mobile_push_devices(USER_B)
    ] == [TOKEN]
    assert devices.rows[TOKEN].authSessionId == SESSION_B


@pytest.mark.asyncio
async def test_a_token_that_moves_account_is_logged_without_the_token(devices, caplog):
    await register_mobile_push_device(USER_A, SESSION_A, TOKEN, "ios", "0.3.0", True)
    caplog.clear()

    with caplog.at_level(logging.INFO, logger="backend.data.mobile_push_device"):
        await register_mobile_push_device(
            USER_B, SESSION_B, TOKEN, "ios", "0.3.0", True
        )

    (record,) = caplog.records
    assert record.levelno == logging.INFO
    line = record.getMessage()
    assert USER_A in line and USER_B in line
    assert devices.rows[TOKEN].id in line
    assert "phone-1" not in line


@pytest.mark.asyncio
async def test_registering_again_on_the_same_account_logs_nothing(devices, caplog):
    await register_mobile_push_device(USER_A, SESSION_A, TOKEN, "ios", "0.3.0", True)

    with caplog.at_level(logging.INFO, logger="backend.data.mobile_push_device"):
        await register_mobile_push_device(
            USER_A, SESSION_A, TOKEN, "ios", "0.3.0", False
        )

    assert caplog.records == []


@pytest.mark.asyncio
async def test_an_expired_session_receives_nothing(devices):
    await register_mobile_push_device(
        USER_A, EXPIRED_SESSION_A, TOKEN, "android", None, True
    )
    devices.sessions[EXPIRED_SESSION_A].expiresAt = datetime.now(
        timezone.utc
    ) - timedelta(minutes=1)

    assert TOKEN in devices.rows
    assert await get_deliverable_mobile_push_devices(USER_A) == []


@pytest.mark.asyncio
async def test_a_session_later_marked_impersonated_receives_nothing(devices):
    await register_mobile_push_device(USER_A, SESSION_A, TOKEN, "ios", "0.3.0", True)
    devices.sessions[SESSION_A].impersonatedBy = "admin-1"

    assert TOKEN in devices.rows
    assert await get_deliverable_mobile_push_devices(USER_A) == []


@pytest.mark.asyncio
async def test_registration_locks_the_account_before_counting(devices):
    # Without the lock, parallel registrations could each count below the
    # cap and all insert.
    await register_mobile_push_device(USER_A, SESSION_A, TOKEN, "ios", "0.3.0", True)

    assert devices.events == [
        (
            "lock",
            "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
            f"mobile-push-device:{USER_A}",
        ),
        ("purge", USER_A),
        ("count", USER_A),
    ]


@pytest.mark.asyncio
async def test_an_impersonated_session_cannot_register(devices):
    with pytest.raises(ValueError):
        await register_mobile_push_device(
            USER_A, IMPERSONATED_SESSION_A, TOKEN, "ios", "0.3.0", True
        )

    assert devices.rows == {}


@pytest.mark.asyncio
async def test_another_users_session_cannot_register(devices):
    with pytest.raises(ValueError):
        await register_mobile_push_device(
            USER_A, SESSION_B, TOKEN, "ios", "0.3.0", True
        )

    assert devices.rows == {}


@pytest.mark.asyncio
async def test_an_unknown_or_ended_session_cannot_register(devices):
    devices.sessions[SESSION_A].expiresAt = datetime.now(timezone.utc) - timedelta(
        seconds=1
    )

    for session_id in (SESSION_A, "no-such-session"):
        with pytest.raises(ValueError):
            await register_mobile_push_device(
                USER_A, session_id, TOKEN, "ios", "0.3.0", True
            )

    assert devices.rows == {}


def test_deleting_the_auth_session_removes_the_device():
    # The database does this, so it is checked where it is declared: each
    # foreign key, read with its own ON DELETE action, cascades, and the
    # session one points at the auth sessions table.
    sql = MIGRATION.read_text()
    foreign_keys = re.findall(
        r'FOREIGN KEY \("(\w+)"\) REFERENCES "(\w+)"\("id"\) ON DELETE ([A-Z ]+?) ON UPDATE',
        sql,
    )

    assert sorted(foreign_keys) == [
        ("authSessionId", "UserAuthSession", "CASCADE"),
        ("userId", "User", "CASCADE"),
    ]


@pytest.mark.asyncio
async def test_the_eleventh_device_is_refused(devices):
    for i in range(MAX_DEVICES_PER_USER):
        await register_mobile_push_device(
            USER_A, SESSION_A, f"token-{i}", "ios", "0.3.0", True
        )

    with pytest.raises(ValueError, match="limit"):
        await register_mobile_push_device(
            USER_A, SESSION_A, "token-new", "ios", "0.3.0", True
        )

    # Refreshing a phone already registered is never refused.
    await register_mobile_push_device(
        USER_A, SESSION_A, "token-0", "ios", "0.3.1", False
    )
    assert len(devices.rows) == MAX_DEVICES_PER_USER


@pytest.mark.asyncio
async def test_a_phone_whose_session_ended_frees_its_place(devices):
    for i in range(MAX_DEVICES_PER_USER - 1):
        await register_mobile_push_device(
            USER_A, SESSION_A, f"token-{i}", "ios", "0.3.0", True
        )
    await register_mobile_push_device(
        USER_A, EXPIRED_SESSION_A, "token-lost", "ios", "0.3.0", True
    )
    devices.sessions[EXPIRED_SESSION_A].expiresAt = datetime.now(
        timezone.utc
    ) - timedelta(minutes=1)

    await register_mobile_push_device(
        USER_A, SESSION_A, "token-new", "ios", "0.3.0", True
    )

    assert "token-lost" not in devices.rows
    assert "token-new" in devices.rows
    assert len(devices.rows) == MAX_DEVICES_PER_USER


@pytest.mark.asyncio
async def test_registering_leaves_other_accounts_ended_phones_alone(devices):
    await register_mobile_push_device(
        USER_B, SESSION_B, "token-b", "ios", "0.3.0", True
    )
    devices.sessions[SESSION_B].expiresAt = datetime.now(timezone.utc) - timedelta(
        minutes=1
    )

    await register_mobile_push_device(USER_A, SESSION_A, TOKEN, "ios", "0.3.0", True)

    assert devices.rows["token-b"].userId == USER_B


@pytest.mark.asyncio
async def test_registering_again_updates_previews_and_clears_failures(devices):
    await register_mobile_push_device(USER_A, SESSION_A, TOKEN, "ios", "0.3.0", True)
    devices.rows[TOKEN].failCount = 3
    devices.rows[TOKEN].lastFailedAt = datetime.now(timezone.utc)

    device = await register_mobile_push_device(
        USER_A, SESSION_A, TOKEN, "ios", "0.3.1", False
    )

    assert device.show_previews is False
    row = devices.rows[TOKEN]
    assert (row.failCount, row.lastFailedAt, row.appVersion) == (0, None, "0.3.1")


@pytest.mark.asyncio
async def test_unregistering_removes_only_the_callers_device(devices):
    await register_mobile_push_device(USER_A, SESSION_A, TOKEN, "ios", "0.3.0", True)

    await delete_mobile_push_device(USER_B, TOKEN)
    assert TOKEN in devices.rows

    await delete_mobile_push_device(USER_A, TOKEN)
    assert devices.rows == {}


@pytest.mark.asyncio
async def test_dead_tokens_are_deleted_and_counted(devices):
    for token in ("token-1", "token-2", "token-3"):
        await register_mobile_push_device(
            USER_A, SESSION_A, token, "ios", "0.3.0", True
        )

    sent_at = datetime.now(timezone.utc) + timedelta(seconds=1)
    assert (
        await delete_mobile_push_devices_by_token(
            [
                DeadPushToken(expo_push_token="token-1", sent_at=sent_at),
                DeadPushToken(expo_push_token="token-3", sent_at=sent_at),
            ]
        )
        == 2
    )
    assert list(devices.rows) == ["token-2"]
    assert await delete_mobile_push_devices_by_token([]) == 0


@pytest.mark.asyncio
async def test_a_phone_registered_again_after_the_push_keeps_its_row(devices):
    """A reinstalled iPhone can get its old token back before the receipt
    of a push sent to the old install says the token is gone."""
    sent_at = datetime.now(timezone.utc) - timedelta(minutes=15)
    await register_mobile_push_device(USER_A, SESSION_A, TOKEN, "ios", "0.3.0", True)

    dead = DeadPushToken(expo_push_token=TOKEN, sent_at=sent_at)
    assert await delete_mobile_push_devices_by_token([dead]) == 0
    assert TOKEN in devices.rows
