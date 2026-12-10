"""In-memory stand-ins for the tables the mobile push device registry uses."""

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace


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
            row = SimpleNamespace(
                id=f"row-{len(self.rows)}",
                updatedAt=datetime.now(timezone.utc),
                **data["create"],
            )
            self.rows[row.expoPushToken] = row
            return row
        row.updatedAt = datetime.now(timezone.utc)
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

    def _session_matches(self, session_id: str, session_filter: dict) -> bool:
        session = self.sessions[session_id]
        if session.expiresAt <= session_filter["expiresAt"]["gt"]:
            return False
        return (
            "impersonatedBy" not in session_filter
            or session.impersonatedBy == session_filter["impersonatedBy"]
        )

    async def delete_many(self, where):
        """The registry's three deletes, by the shape of their filter; any
        other shape fails on a missing key."""
        if "AuthSession" in where:
            self.events.append(("purge", where["userId"]))
            doomed = [
                token
                for token, row in self.rows.items()
                if row.userId == where["userId"]
                and not self._session_matches(
                    row.authSessionId, where["AuthSession"]["is_not"]
                )
            ]
        elif "userId" in where:
            doomed = [
                token
                for token, row in self.rows.items()
                if row.userId == where["userId"] and token == where["expoPushToken"]
            ]
        else:
            doomed = [
                token
                for token, row in self.rows.items()
                if any(
                    token == dead["expoPushToken"]
                    and row.updatedAt < dead["updatedAt"]["lt"]
                    for dead in where["OR"]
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


def fake_session(user_id: str, *, expires_in: timedelta, impersonated_by=None):
    return SimpleNamespace(
        userId=user_id,
        expiresAt=datetime.now(timezone.utc) + expires_in,
        impersonatedBy=impersonated_by,
    )
