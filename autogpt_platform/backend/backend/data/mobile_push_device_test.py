"""Tests for the mobile push device registry."""

import logging
import re
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.data.mobile_push_device import (
    MAX_DEVICES_PER_USER,
    delete_mobile_push_device,
    delete_mobile_push_devices_by_token,
    get_deliverable_mobile_push_devices,
    register_mobile_push_device,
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


class FakeAuthSessions:
    def __init__(self, sessions: dict[str, SimpleNamespace]):
        self.sessions = sessions

    async def find_unique(self, where):
        return self.sessions.get(where["id"])


class FakeDevices:
    """An in-memory MobilePushDevice table keyed by its unique token."""

    def __init__(self, sessions: dict[str, SimpleNamespace]):
        self.sessions = sessions
        self.rows: dict[str, SimpleNamespace] = {}
        # Lock and count calls in the order they ran, to check the lock
        # is held before the cap is counted.
        self.events: list[tuple] = []

    async def find_unique(self, where):
        return self.rows.get(where["expoPushToken"])

    async def count(self, where):
        self.events.append(("count", where["userId"]))
        return sum(row.userId == where["userId"] for row in self.rows.values())

    async def upsert(self, where, data):
        row = self.rows.get(where["expoPushToken"])
        if row is None:
            row = SimpleNamespace(id=f"row-{len(self.rows)}", **data["create"])
            self.rows[row.expoPushToken] = row
            return row
        update = dict(data["update"])
        row.userId = update.pop("User")["connect"]["id"]
        row.authSessionId = update.pop("AuthSession")["connect"]["id"]
        for key, value in update.items():
            setattr(row, key, value)
        return row

    async def find_many(self, where):
        session_filter = where["AuthSession"]["is"]
        return [
            row
            for row in self.rows.values()
            if row.userId == where["userId"]
            and self._session_matches(row.authSessionId, session_filter)
        ]

    @staticmethod
    def _token_matches(token: str, token_filter) -> bool:
        if token_filter is None:
            return True
        if isinstance(token_filter, dict):
            return token in token_filter["in"]
        return token == token_filter

    def _session_matches(self, session_id: str, session_filter: dict) -> bool:
        session = self.sessions[session_id]
        if session.expiresAt <= session_filter["expiresAt"]["gt"]:
            return False
        return (
            "impersonatedBy" not in session_filter
            or session.impersonatedBy == session_filter["impersonatedBy"]
        )

    async def delete_many(self, where):
        if "AuthSession" in where:
            self.events.append(("purge", where.get("userId")))
        doomed = [
            token
            for token, row in self.rows.items()
            if ("userId" not in where or row.userId == where["userId"])
            and self._token_matches(token, where.get("expoPushToken"))
            and (
                "AuthSession" not in where
                or not self._session_matches(
                    row.authSessionId, where["AuthSession"]["is_not"]
                )
            )
        ]
        for token in doomed:
            del self.rows[token]
        return len(doomed)


class FakeTransaction:
    def __init__(self, devices: FakeDevices):
        self.devices = devices

    async def execute_raw(self, query: str, *args):
        self.devices.events.append(("lock", query, *args))
        return 1


def _session(user_id: str, *, expires_in: timedelta, impersonated_by=None):
    return SimpleNamespace(
        userId=user_id,
        expiresAt=datetime.now(timezone.utc) + expires_in,
        impersonatedBy=impersonated_by,
    )


@pytest.fixture
def devices(mocker) -> FakeDevices:
    sessions = {
        SESSION_A: _session(USER_A, expires_in=timedelta(days=7)),
        SESSION_B: _session(USER_B, expires_in=timedelta(days=7)),
        EXPIRED_SESSION_A: _session(USER_A, expires_in=timedelta(days=1)),
        IMPERSONATED_SESSION_A: _session(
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

    assert await delete_mobile_push_devices_by_token(["token-1", "token-3"]) == 2
    assert list(devices.rows) == ["token-2"]
    assert await delete_mobile_push_devices_by_token([]) == 0
