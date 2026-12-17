"""Where a push goes: never for an expert the user turned off, and, while the
user is on the web app, a finished reply skips the phone and something that
waits on them reaches it only if it still waits a few minutes later."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import AlertConditionStatus

from backend.copilot.model import ChatMessage
from backend.data.notification_bus import AsyncRedisNotificationEventBus
from backend.notifications import review_alerts
from backend.notifications.push import delivery
from backend.notifications.push.triggers_test import (
    EXPERT,
    NOW,
    SESSION,
    USER,
    _chat,
    _condition,
    _finished,
    _seed_waiting,
    _settle,
    alerts,
    chat,
)
from backend.notifications.review_alerts import sync_awaiting_review

__all__ = ["alerts", "chat"]

_REPLY = [
    ChatMessage(role="user", content="How did sales go?", sequence=0),
    ChatMessage(role="assistant", content="Up 12% on last week.", sequence=1),
]


@pytest.fixture
def waited(mocker) -> AsyncMock:
    """The delay before a waiting request reaches the phone, without waiting."""
    return mocker.patch.object(delivery, "sleep", AsyncMock())


@pytest.mark.asyncio
async def test_a_muted_expert_rings_neither_the_phone_nor_the_browser(
    chat, sent, web_push, mutes
):
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        expert_id=EXPERT, messages=_REPLY
    )
    mutes.is_expert_muted.return_value = True
    mutes.is_chat_muted.return_value = True

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    assert sent == []
    web_push.assert_not_awaited()
    mutes.is_expert_muted.assert_awaited_once_with(USER, EXPERT)
    mutes.is_chat_muted.assert_awaited_once_with(USER, SESSION)


@pytest.mark.asyncio
async def test_another_experts_switch_leaves_this_chat_ringing(
    chat, sent, web_push, mutes
):
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        expert_id=EXPERT, messages=_REPLY
    )

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    assert len(sent) == 1
    web_push.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_finished_reply_skips_the_phone_while_the_web_app_is_in_use(
    chat, sent, web_push, on_web, waited
):
    chat.chats.get_chat_messages_paginated.return_value = _chat(messages=_REPLY)
    on_web.return_value = True

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    assert sent == []
    waited.assert_not_awaited()
    # The browser still gets its own notification.
    web_push.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "later, rings",
    [("Which region?", True), (None, False), ("Something else?", False)],
    ids=["still-open", "answered", "a-new-question"],
)
async def test_a_question_reaches_the_phone_later_only_if_still_open(
    chat, sent, web_push, on_web, waited, later: str | None, rings: bool
):
    asked = _chat(question="Which region?", messages=_REPLY)
    chat.chats.get_chat_messages_paginated.side_effect = [
        asked,
        _chat(question=later, messages=_REPLY),
    ]
    on_web.return_value = True

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    waited.assert_awaited_once_with(delivery.NEEDS_YOU_DELAY.total_seconds())
    assert [message.body for _, message in sent] == (["Which region?"] if rings else [])


@pytest.mark.asyncio
async def test_a_question_rings_at_once_when_the_web_app_is_not_in_use(
    chat, sent, web_push, waited
):
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        question="Which region?", messages=_REPLY
    )

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    waited.assert_not_awaited()
    assert [message.body for _, message in sent] == ["Which region?"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, rings",
    [(AlertConditionStatus.PENDING, True), (AlertConditionStatus.RESOLVED, False)],
    ids=["still-waiting", "answered"],
)
async def test_an_approval_reaches_the_phone_later_only_if_still_waiting(
    mocker, alerts, sent, on_web, waited, status, rings: bool
):
    _seed_waiting(mocker, 1)
    on_web.return_value = True
    later = _condition(1, status)
    mocker.patch(
        "backend.notifications.push.triggers.alerts_db.get_alert_condition",
        AsyncMock(return_value=later),
    )

    await sync_awaiting_review(USER, chat_session_id=SESSION)
    await _settle()

    waited.assert_awaited_once()
    assert len(sent) == (1 if rings else 0)


@pytest.mark.asyncio
async def test_an_approval_from_a_muted_experts_chat_stays_quiet(
    mocker, alerts, sent, mutes
):
    _seed_waiting(mocker, 1)
    mutes.is_chat_muted.return_value = True

    await sync_awaiting_review(USER, chat_session_id=SESSION)
    await _settle()

    assert sent == []
    mutes.is_chat_muted.assert_awaited_once_with(USER, SESSION)
    # The alert itself, which the email and Home read, is still raised.
    alerts.raise_alert_condition.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_workflow_review_asks_about_the_expert_its_run_was_for(
    mocker, alerts, sent, mutes
):
    run = review_alerts._QueueEnd(
        nodeExecId="review-1", createdAt=NOW, graphExecId="run-1"
    )
    mocker.patch.object(
        review_alerts.PendingHumanReview,
        "prisma",
        return_value=MagicMock(count=AsyncMock(return_value=1)),
    )
    mocker.patch.object(
        review_alerts._QueueEnd,
        "prisma",
        return_value=MagicMock(find_first=AsyncMock(return_value=run)),
    )
    mocker.patch.object(
        review_alerts, "get_graph_metadata", AsyncMock(return_value=None)
    )
    mutes.is_graph_execution_muted.return_value = True

    await sync_awaiting_review(USER, "graph-1")
    await _settle()

    assert sent == []
    mutes.is_graph_execution_muted.assert_awaited_once_with(USER, "run-1")
