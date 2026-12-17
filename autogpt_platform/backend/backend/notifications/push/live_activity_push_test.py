"""Tests for the pushes a turn's end sends, and who they reach."""

from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.data.mobile_live_activity import LiveActivityDTO
from backend.notifications.push import live_activity_push
from backend.notifications.push.apns_sender import ApnsCredentials
from backend.notifications.push.compose import ReplyContext
from backend.notifications.push.live_activity_content import ActivityContent
from backend.notifications.push.live_activity_push import (
    finish_live_activities,
    push_content,
)

CREDENTIALS = ApnsCredentials(
    key_id="k", team_id="t", auth_key="p8", topic="co.agpt.autogpt.app", sandbox=False
)


def activity(activity_id: str, *, user_id="user-a", previews=True) -> LiveActivityDTO:
    return LiveActivityDTO(
        activity_id=activity_id,
        user_id=user_id,
        chat_session_id="chat-a",
        push_token=activity_id * 32,
        show_previews=previews,
    )


@pytest.fixture
def db(mocker) -> MagicMock:
    client = MagicMock()
    client.get_live_activities = AsyncMock(return_value=[activity("aa")])
    client.get_pending_reviews_for_chat_session = AsyncMock(return_value=[])
    client.delete_live_activities = AsyncMock(return_value=1)
    mocker.patch.object(
        live_activity_push, "get_database_manager_async_client", return_value=client
    )
    return client


@pytest.fixture
def apns(mocker) -> AsyncMock:
    mocker.patch.object(
        live_activity_push, "apns_credentials", return_value=CREDENTIALS
    )
    return mocker.patch.object(
        live_activity_push, "send_live_activity_pushes", AsyncMock(return_value=[])
    )


@pytest.fixture
def reply(mocker) -> AsyncMock:
    return mocker.patch.object(
        live_activity_push,
        "load_reply_context",
        AsyncMock(
            return_value=ReplyContext(
                session_id="chat-a",
                sender_name="Mina",
                status="completed",
                reply_text="## Sent the **draft**\n\nThe rest of it.",
                question_text=None,
            )
        ),
    )


def last_pushes(apns: AsyncMock) -> list:
    call = apns.await_args
    assert call is not None
    return call.args[1]


def sent(apns: AsyncMock) -> list[dict]:
    return [push.payload["aps"] for push in last_pushes(apns)]


@pytest.mark.asyncio
async def test_a_finished_turn_ends_with_the_first_line(db, apns, reply):
    await finish_live_activities("user-a", "chat-a", "completed", False, "chat")

    [aps] = sent(apns)
    assert aps["event"] == "end"
    assert aps["content-state"]["phase"] == "done"
    assert aps["content-state"]["text"] == "Sent the draft"
    assert "endedAt" in aps["content-state"]
    db.delete_live_activities.assert_awaited_once_with("user-a", ["aa"])


@pytest.mark.asyncio
async def test_a_waiting_approval_shows_needs_you_and_keeps_the_activity(
    db, apns, reply
):
    db.get_pending_reviews_for_chat_session.return_value = [MagicMock()]

    await finish_live_activities("user-a", "chat-a", "completed", False, "chat")

    [aps] = sent(apns)
    assert aps["event"] == "update"
    assert aps["content-state"] == {"phase": "needs_you"}
    db.get_pending_reviews_for_chat_session.assert_awaited_once_with("chat-a", "user-a")
    db.delete_live_activities.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_open_question_shows_needs_you(db, apns, reply):
    reply.return_value = reply.return_value.model_copy(
        update={"question_text": "Which inbox?"}
    )

    await finish_live_activities("user-a", "chat-a", "completed", False, "system")

    [aps] = sent(apns)
    assert aps["content-state"] == {"phase": "needs_you", "text": "Which inbox?"}
    db.delete_live_activities.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,cancelled,phase",
    [("failed", False, "failed"), ("failed", True, "stopped")],
)
async def test_a_failed_or_stopped_turn_ends_without_text(
    db, apns, reply, status, cancelled, phase
):
    await finish_live_activities("user-a", "chat-a", status, cancelled, "chat")

    [aps] = sent(apns)
    assert aps["event"] == "end"
    assert aps["content-state"]["phase"] == phase
    assert "text" not in aps["content-state"]


@pytest.mark.asyncio
async def test_previews_off_keeps_the_result_off_the_lock_screen(db, apns, reply):
    db.get_live_activities.return_value = [activity("aa", previews=False)]

    await finish_live_activities("user-a", "chat-a", "completed", False, "chat")

    [aps] = sent(apns)
    assert aps["content-state"]["phase"] == "done"
    assert "text" not in aps["content-state"]


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["scheduled", "spawned", "automation"])
async def test_turns_nobody_started_leave_the_activity_alone(db, apns, reply, origin):
    await finish_live_activities("user-a", "chat-a", "completed", False, origin)

    db.get_live_activities.assert_not_awaited()
    apns.assert_not_awaited()


@pytest.mark.asyncio
async def test_off_when_apns_is_not_set_up(db, apns, reply, mocker):
    mocker.patch.object(live_activity_push, "apns_credentials", return_value=None)

    await finish_live_activities("user-a", "chat-a", "completed", False, "chat")

    db.get_live_activities.assert_not_awaited()
    apns.assert_not_awaited()


@pytest.mark.asyncio
async def test_never_pushes_to_another_users_activity(db, apns):
    activities = [activity("aa"), activity("bb", user_id="user-b")]

    await push_content(
        CREDENTIALS, "user-a", activities, ActivityContent(text="Hi"), "update"
    )

    pushes = last_pushes(apns)
    assert [push.push_token for push in pushes] == ["aa" * 32]
    assert pushes[0].priority == 5


@pytest.mark.asyncio
async def test_gone_tokens_are_forgotten_for_that_user(db, apns):
    apns.return_value = ["aa" * 32]

    await push_content(
        CREDENTIALS,
        "user-a",
        [activity("aa"), activity("cc")],
        ActivityContent(phase="needs_you"),
        "update",
    )

    assert last_pushes(apns)[0].priority == 10
    db.delete_live_activities.assert_awaited_once_with("user-a", ["aa"])
