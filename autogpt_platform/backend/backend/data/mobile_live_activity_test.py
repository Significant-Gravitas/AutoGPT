"""Tests for the Live Activity registry: every read and write is one user's."""

from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace

import pytest

from backend.data.mobile_live_activity import (
    MAX_LIVE_ACTIVITIES_PER_USER,
    LiveActivityRegistration,
    delete_live_activities,
    get_live_activities,
    register_live_activity,
)
from backend.data.mobile_push_device_test_support import (
    FakeAuthSessions,
    fake_session,
)

USER_A = "user-a"
USER_B = "user-b"


class FakeActivities:
    """An in-memory MobileLiveActivity table keyed by its activity id."""

    def __init__(self) -> None:
        self.rows: dict[str, SimpleNamespace] = {}
        self.wheres: list[dict] = []

    async def delete_many(self, where):
        self.wheres.append(where)
        if "AuthSession" in where:
            return 0
        doomed = [
            key
            for key, row in self.rows.items()
            if row.userId == where["userId"] and key in where["activityId"]["in"]
        ]
        for key in doomed:
            del self.rows[key]
        return len(doomed)

    async def find_unique(self, where):
        return self.rows.get(where["activityId"])

    async def count(self, where):
        return sum(row.userId == where["userId"] for row in self.rows.values())

    async def upsert(self, where, data):
        row = self.rows.get(where["activityId"])
        if row is None:
            self.rows[where["activityId"]] = SimpleNamespace(**data["create"])
            return
        row.pushToken = data["update"]["pushToken"]
        row.authSessionId = data["update"]["AuthSession"]["connect"]["id"]

    async def find_many(self, where):
        self.wheres.append(where)
        return [
            row
            for row in self.rows.values()
            if row.userId == where["userId"]
            and row.chatSessionId == where["chatSessionId"]
        ]


class FakeChats:
    def __init__(self, owners: dict[str, str]):
        self.owners = owners

    async def find_first(self, where):
        owner = self.owners.get(where["id"])
        return SimpleNamespace(id=where["id"]) if owner == where["userId"] else None


class FakeTransaction:
    async def execute_raw(self, query: str, *args):
        return 1


@pytest.fixture
def activities(mocker) -> FakeActivities:
    table = FakeActivities()
    sessions = FakeAuthSessions(
        {
            "session-a": fake_session(USER_A, expires_in=timedelta(days=7)),
            "session-b": fake_session(USER_B, expires_in=timedelta(days=7)),
        }
    )
    chats = FakeChats({"chat-a": USER_A, "chat-b": USER_B})

    @asynccontextmanager
    async def fake_transaction():
        yield FakeTransaction()

    module = "backend.data.mobile_live_activity"
    mocker.patch(f"{module}.transaction", fake_transaction)
    mocker.patch(f"{module}.MobileLiveActivity.prisma", return_value=table)
    mocker.patch(f"{module}.ChatSession.prisma", return_value=chats)
    mocker.patch(
        "backend.data.mobile_push_device.AuthSession.prisma", return_value=sessions
    )
    return table


def registration(**change) -> LiveActivityRegistration:
    values = {
        "user_id": USER_A,
        "auth_session_id": "session-a",
        "chat_session_id": "chat-a",
        "activity_id": "activity-1",
        "push_token": "aa" * 32,
        "show_previews": True,
    }
    return LiveActivityRegistration(**{**values, **change})


@pytest.mark.asyncio
async def test_registers_and_refreshes_the_token(activities: FakeActivities):
    await register_live_activity(registration())
    await register_live_activity(registration(push_token="bb" * 32))

    assert activities.rows["activity-1"].pushToken == "bb" * 32
    assert activities.rows["activity-1"].userId == USER_A


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        {"chat_session_id": "chat-b"},
        {"chat_session_id": "chat-missing"},
        {"auth_session_id": "session-b"},
        {"auth_session_id": "session-missing"},
    ],
)
async def test_refuses_another_users_chat_or_session(
    activities: FakeActivities, change
):
    with pytest.raises(ValueError):
        await register_live_activity(registration(**change))

    assert activities.rows == {}


@pytest.mark.asyncio
async def test_refuses_an_activity_id_another_user_holds(activities: FakeActivities):
    await register_live_activity(
        registration(
            user_id=USER_B, auth_session_id="session-b", chat_session_id="chat-b"
        )
    )

    with pytest.raises(ValueError):
        await register_live_activity(registration(push_token="cc" * 32))

    assert activities.rows["activity-1"].userId == USER_B
    assert activities.rows["activity-1"].pushToken == "aa" * 32


@pytest.mark.asyncio
async def test_caps_activities_per_user(activities: FakeActivities):
    for index in range(MAX_LIVE_ACTIVITIES_PER_USER):
        await register_live_activity(registration(activity_id=f"activity-{index}"))

    with pytest.raises(ValueError):
        await register_live_activity(registration(activity_id="one-too-many"))
    # A token refresh for one already there still goes through.
    await register_live_activity(registration(activity_id="activity-0"))


@pytest.mark.asyncio
async def test_reads_only_the_users_activities(activities: FakeActivities):
    await register_live_activity(registration())
    await register_live_activity(
        registration(
            user_id=USER_B,
            auth_session_id="session-b",
            chat_session_id="chat-b",
            activity_id="activity-b",
        )
    )

    mine = await get_live_activities(USER_A, "chat-a")
    theirs_through_me = await get_live_activities(USER_A, "chat-b")

    assert [a.activity_id for a in mine] == ["activity-1"]
    assert theirs_through_me == []
    assert activities.wheres[-1]["userId"] == USER_A
    assert activities.wheres[-1]["AuthSession"]["is"]["impersonatedBy"] is None


@pytest.mark.asyncio
async def test_delete_leaves_another_users_activity(activities: FakeActivities):
    await register_live_activity(
        registration(
            user_id=USER_B, auth_session_id="session-b", chat_session_id="chat-b"
        )
    )

    assert await delete_live_activities(USER_A, ["activity-1"]) == 0
    assert "activity-1" in activities.rows
    assert await delete_live_activities(USER_B, ["activity-1"]) == 1
