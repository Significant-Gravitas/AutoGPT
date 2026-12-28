"""Tests for the pushes a turn's end sends, and who they reach."""

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest

from backend.data.mobile_live_activity import LiveActivityDTO
from backend.notifications.push import live_activity_push
from backend.notifications.push.apns_sender import ApnsCredentials, PushOutcome
from backend.notifications.push.compose import ReplyContext
from backend.notifications.push.live_activity_content import ActivityContent
from backend.notifications.push.live_activity_push import (
    finish_live_activities,
    push_content,
)
from backend.notifications.push.triggers_test import EXPERT, _chat, chat

__all__ = ["chat"]

CREDENTIALS = ApnsCredentials(
    key_id="k", team_id="t", auth_key="p8", topic="co.agpt.autogpt.app", sandbox=False
)


REGISTERED_AT = 1_800_000_000.0


def activity(
    activity_id: str, *, user_id="user-a", previews=True, registered_at=REGISTERED_AT
) -> LiveActivityDTO:
    return LiveActivityDTO(
        activity_id=activity_id,
        user_id=user_id,
        chat_session_id="chat-a",
        push_token=activity_id * 32,
        show_previews=previews,
        registered_at=datetime.fromtimestamp(registered_at, timezone.utc),
    )


@pytest.fixture
def db(mocker) -> MagicMock:
    client = MagicMock()
    client.get_live_activities = AsyncMock(return_value=[activity("aa")])
    client.get_pending_reviews_for_chat_session = AsyncMock(return_value=[])
    client.delete_live_activities = AsyncMock(return_value=1)
    client.delete_gone_live_activities = AsyncMock(return_value=1)
    mocker.patch.object(
        live_activity_push, "get_database_manager_async_client", return_value=client
    )
    return client


@pytest.fixture
def apns(mocker) -> AsyncMock:
    mocker.patch.object(
        live_activity_push, "apns_credentials", return_value=CREDENTIALS
    )

    async def deliver_all(credentials, pushes, *, retry=False) -> PushOutcome:
        return PushOutcome(delivered=[push.push_token for push in pushes])

    return mocker.patch.object(
        live_activity_push,
        "send_live_activity_pushes",
        AsyncMock(side_effect=deliver_all),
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
    # The end is worth retrying: nothing else would take the activity off.
    call = apns.await_args
    assert call is not None and call.kwargs["retry"] is True
    db.delete_live_activities.assert_awaited_once_with("user-a", ["aa"])


@pytest.mark.asyncio
async def test_an_end_apple_did_not_take_keeps_its_activity(db, apns, reply):
    db.get_live_activities.return_value = [activity("aa"), activity("bb")]
    apns.side_effect = None
    apns.return_value = PushOutcome(delivered=["bb" * 32])

    await finish_live_activities("user-a", "chat-a", "completed", False, "chat")

    db.delete_live_activities.assert_awaited_once_with("user-a", ["bb"])


@pytest.mark.asyncio
async def test_an_activity_registered_after_the_turn_ended_is_left_alone(
    db, apns, reply
):
    # The chat's next task, sent while this turn's end was on its way.
    db.get_live_activities.return_value = [
        activity("aa"),
        activity("bb", registered_at=REGISTERED_AT + 20),
    ]

    await finish_live_activities(
        "user-a", "chat-a", "completed", False, "chat", ended_at=REGISTERED_AT + 10
    )

    assert [push.push_token for push in last_pushes(apns)] == ["aa" * 32]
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
    call = apns.await_args
    assert call is not None and call.kwargs["retry"] is True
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
    apns.side_effect = None
    apns.return_value = PushOutcome(delivered=["cc" * 32], gone=["aa" * 32])

    await push_content(
        CREDENTIALS,
        "user-a",
        [activity("aa"), activity("cc")],
        ActivityContent(phase="needs_you"),
        "update",
    )

    assert last_pushes(apns)[0].priority == 10
    # By token: an activity that sent a new one since keeps it.
    db.delete_gone_live_activities.assert_awaited_once_with("user-a", ["aa" * 32])
    db.delete_live_activities.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_question_with_no_text_line_still_needs_you(db, apns, reply):
    reply.return_value = reply.return_value.model_copy(
        update={"question_text": "```\nmain or dev?\n```"}
    )

    await finish_live_activities("user-a", "chat-a", "completed", False, "chat")

    [aps] = sent(apns)
    assert aps["event"] == "update"
    assert aps["content-state"] == {"phase": "needs_you"}
    db.delete_live_activities.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_end_carries_when_the_turn_ended(db, apns, reply):
    await finish_live_activities(
        "user-a", "chat-a", "completed", False, "chat", ended_at=REGISTERED_AT + 30
    )

    [aps] = sent(apns)
    assert aps["content-state"]["endedAt"] == REGISTERED_AT + 30


@pytest.mark.asyncio
async def test_a_muted_expert_waiting_on_a_question_still_needs_you(
    db, apns, chat, mutes
):
    # Muting silences the expert's pushes, not a task the person follows.
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        expert_id=EXPERT, question="Which inbox?"
    )
    mutes.is_expert_muted.return_value = True

    await finish_live_activities("user-a", "chat-a", "completed", False, "chat")

    [aps] = sent(apns)
    assert aps["event"] == "update"
    assert aps["content-state"] == {"phase": "needs_you", "text": "Which inbox?"}
    db.delete_live_activities.assert_not_awaited()
