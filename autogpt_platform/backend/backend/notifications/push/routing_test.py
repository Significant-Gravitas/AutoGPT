"""Where a push goes: never for an expert the user turned off, and, while the
user is on the web app, a finished reply skips the phone and something that
waits on them reaches it only if it still waits a few minutes later."""

from datetime import timedelta
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import AlertConditionStatus, ReviewStatus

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
    "later, asked_again, rings",
    [
        ("Which region?", False, True),
        (None, False, False),
        ("Something else?", True, False),
        ("Which region?", True, False),
    ],
    ids=["still-open", "answered", "a-new-question", "the-same-words-asked-again"],
)
async def test_a_question_reaches_the_phone_later_only_if_still_open(
    chat,
    sent,
    web_push,
    on_web,
    waited,
    later: str | None,
    asked_again: bool,
    rings: bool,
):
    asked = _chat(question="Which region?", messages=_REPLY)
    asked_at = NOW + timedelta(minutes=1) if asked_again else NOW
    chat.chats.get_chat_messages_paginated.side_effect = [
        asked,
        _chat(question=later, messages=_REPLY, asked_at=asked_at),
    ]
    on_web.return_value = True

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    waited.assert_awaited_once_with(delivery.NEEDS_YOU_DELAY.total_seconds())
    assert [message.body for _, message in sent] == (["Which region?"] if rings else [])


@pytest.mark.asyncio
async def test_a_question_stays_quiet_if_its_expert_is_turned_off_during_the_wait(
    chat, sent, web_push, on_web, waited, mutes
):
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        expert_id=EXPERT, question="Which region?", messages=_REPLY
    )
    on_web.return_value = True
    mutes.is_expert_muted.side_effect = [False, True]

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    waited.assert_awaited_once()
    assert sent == []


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
async def test_a_delayed_approval_shows_the_queue_as_it_stands_after_the_wait(
    mocker, alerts, sent, on_web, waited
):
    _seed_waiting(mocker, 2)
    on_web.return_value = True
    mocker.patch(
        "backend.notifications.push.triggers.alerts_db.get_alert_condition",
        AsyncMock(return_value=_condition(1, AlertConditionStatus.PENDING)),
    )

    await sync_awaiting_review(USER, chat_session_id=SESSION)
    await _settle()

    ((_, message),) = sent
    assert message.badge == 1


@pytest.mark.asyncio
async def test_a_delayed_approval_stays_quiet_once_its_own_review_is_done(
    mocker, alerts, sent, on_web, waited, reviews
):
    """Approving it and a new review reopening the queue's alert does not let
    the old push ring before the new review has waited its own delay."""
    _seed_waiting(mocker, 1)
    on_web.return_value = True
    reviews.get_reviews_by_node_exec_ids.side_effect = lambda ids, _user_id: {
        review_id: MagicMock(status=ReviewStatus.APPROVED) for review_id in ids
    }
    mocker.patch(
        "backend.notifications.push.triggers.alerts_db.get_alert_condition",
        AsyncMock(return_value=_condition(1, AlertConditionStatus.PENDING)),
    )

    await sync_awaiting_review(USER, chat_session_id=SESSION)
    await _settle()

    waited.assert_awaited_once()
    assert sent == []
    reviews.get_reviews_by_node_exec_ids.assert_awaited_once_with(["review-0"], USER)


@pytest.mark.asyncio
async def test_a_delayed_approval_stays_quiet_if_its_expert_is_turned_off_meanwhile(
    mocker, alerts, sent, on_web, waited, mutes
):
    _seed_waiting(mocker, 1)
    on_web.return_value = True
    mutes.is_chat_muted.side_effect = [False, True]
    mocker.patch(
        "backend.notifications.push.triggers.alerts_db.get_alert_condition",
        AsyncMock(return_value=_condition(1, AlertConditionStatus.PENDING)),
    )

    await sync_awaiting_review(USER, chat_session_id=SESSION)
    await _settle()

    waited.assert_awaited_once()
    assert sent == []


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
    # A run's review lives where the run does, in an organization and team.
    run = review_alerts._QueueEnd(
        nodeExecId="review-1",
        createdAt=NOW,
        graphExecId="run-1",
        organizationId="org-1",
        teamId="team-1",
        graphVersion=1,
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
    mocker.patch.object(
        review_alerts, "get_library_agent_id_by_graph_id", AsyncMock(return_value=None)
    )
    mutes.is_graph_execution_muted.return_value = True

    await sync_awaiting_review(USER, "graph-1")
    await _settle()

    assert sent == []
    mutes.is_graph_execution_muted.assert_awaited_once_with(USER, "run-1")
