import asyncio
from datetime import datetime, timezone
from operator import attrgetter
from typing import Literal
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import AlertCause, AlertConditionStatus

from backend.api.features.experts.models import ExpertIdentity
from backend.api.model import CopilotCompletionPayload, NotificationPayload
from backend.copilot.db import PaginatedMessages
from backend.copilot.model import (
    ChatMessage,
    ChatSessionInfo,
    ChatSessionOrigin,
    PendingQuestion,
)
from backend.data import notification_bus
from backend.data.alerts import AlertConditionDTO
from backend.data.notification_bus import (
    AsyncRedisNotificationEventBus,
    NotificationEvent,
)
from backend.notifications import review_alerts
from backend.notifications.push import triggers
from backend.notifications.review_alerts import sync_awaiting_review

USER = "user-1"
SESSION = "session-1"
EXPERT = "expert-1"
NOW = datetime(2026, 12, 3, 9, 30, tzinfo=timezone.utc)


async def _settle() -> None:
    """Let the fire-and-forget push tasks run to the end."""
    for _ in range(10):
        await asyncio.sleep(0)


@pytest.fixture
def sent(mocker):
    messages: list = []

    async def _send(user_id, message):
        messages.append((user_id, message))
        return 1

    mocker.patch.object(triggers, "send_to_user", side_effect=_send)
    return messages


@pytest.fixture
def web_push(mocker):
    mocker.patch.object(AsyncRedisNotificationEventBus, "publish_event", AsyncMock())
    return mocker.patch.object(notification_bus, "send_push_for_user", AsyncMock())


# ---------- waiting approvals ---------- #


def _condition(count: int, status: AlertConditionStatus) -> AlertConditionDTO:
    return AlertConditionDTO(
        id="c1",
        user_id=USER,
        cause=AlertCause.AWAITING_REVIEW,
        cause_key=f"awaiting_review:chat:{SESSION}",
        data={"count": count},
        status=status,
        created_at=NOW,
        sent_at=None,
        briefed_at=None,
    )


@pytest.fixture
def alerts(mocker):
    db = MagicMock(
        get_alert_condition=AsyncMock(return_value=None),
        resolve_alert_condition=AsyncMock(),
        raise_alert_condition=AsyncMock(),
    )
    mocker.patch.object(review_alerts, "alerts_db", db)
    claimed: set[str] = set()

    async def _claim_once(key: str, _ttl_seconds: int) -> bool:
        if key in claimed:
            return False
        claimed.add(key)
        return True

    mocker.patch.object(triggers, "claim_once", side_effect=_claim_once)
    return db


def _seed_waiting(mocker, count: int, *, first: int = 0) -> None:
    _seed_reviews(mocker, list(range(first, first + count)))


def _seed_reviews(mocker, numbers: list[int], *, arriving: int | None = None) -> None:
    """The queue as the sync may read it: a count and either end, never whole
    rows. `arriving` joins the queue right after the sync's first read."""
    rows = [_review(i) for i in numbers]

    def read(answer):
        nonlocal arriving
        result = answer()
        if arriving is not None:
            rows.append(_review(arriving))
            arriving = None
        return result

    async def count(*, where):
        return read(lambda: len(rows))

    async def find_first(*, where, order):
        return read(lambda: _first_by(rows, order))

    mocker.patch.object(
        review_alerts.PendingHumanReview,
        "prisma",
        return_value=MagicMock(spec_set=["count"], count=count),
    )
    mocker.patch.object(
        review_alerts._QueueEnd,
        "prisma",
        return_value=MagicMock(spec_set=["find_first"], find_first=find_first),
    )


def _review(number: int):
    return review_alerts._QueueEnd(nodeExecId=f"review-{number}", createdAt=NOW)


def _first_by(rows: list, order):
    """The row Postgres returns first for a Prisma `order`."""
    for key in reversed(order if isinstance(order, list) else [order]):
        ((field, direction),) = key.items()
        rows = sorted(rows, key=attrgetter(field), reverse=direction == "desc")
    return rows[0] if rows else None


@pytest.mark.asyncio
async def test_a_waiting_approval_reaches_the_phone_once(mocker, alerts, sent):
    """The end-to-end case: a signed-in device, one new approval, one message."""
    _seed_waiting(mocker, 1)

    await sync_awaiting_review(USER, chat_session_id=SESSION)
    await _settle()

    ((user_id, message),) = sent
    assert user_id == USER
    assert message.kind == "approval" and message.category == "needs_you"
    assert message.title == "Otto is waiting on your review"
    assert message.href == f"/copilot?sessionId={SESSION}"
    assert message.collapse_id == f"awaiting_review:chat:{SESSION}"
    assert message.badge == 1


@pytest.mark.asyncio
async def test_approving_one_of_three_sends_nothing(mocker, alerts, sent):
    alerts.get_alert_condition.return_value = _condition(
        3, AlertConditionStatus.PENDING
    )
    _seed_waiting(mocker, 2)

    await sync_awaiting_review(USER, chat_session_id=SESSION)
    await _settle()

    assert sent == []
    alerts.raise_alert_condition.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_third_review_after_two_sends_one_message_with_badge_3(
    mocker, alerts, sent
):
    alerts.get_alert_condition.return_value = _condition(2, AlertConditionStatus.SENT)
    _seed_waiting(mocker, 3)

    await sync_awaiting_review(USER, chat_session_id=SESSION)
    await _settle()

    ((_, message),) = sent
    assert message.badge == 3


@pytest.mark.asyncio
async def test_two_syncs_that_read_the_same_old_count_send_once(mocker, alerts, sent):
    alerts.get_alert_condition.return_value = _condition(1, AlertConditionStatus.SENT)
    _seed_waiting(mocker, 3)

    await asyncio.gather(
        sync_awaiting_review(USER, chat_session_id=SESSION),
        sync_awaiting_review(USER, chat_session_id=SESSION),
    )
    await _settle()

    ((_, message),) = sent
    assert message.badge == 3


@pytest.mark.asyncio
@pytest.mark.parametrize("after", [[1, 2, 3], [0, 2, 3]], ids=["oldest", "middle"])
async def test_a_new_review_after_an_approval_rings_again(
    mocker, alerts, sent, after: list[int]
):
    alerts.get_alert_condition.return_value = _condition(2, AlertConditionStatus.SENT)
    _seed_waiting(mocker, 3)
    await sync_awaiting_review(USER, chat_session_id=SESSION)
    await _settle()

    # One is approved, then another arrives: back to three.
    _seed_reviews(mocker, after)
    await sync_awaiting_review(USER, chat_session_id=SESSION)
    await _settle()

    assert [message.badge for _, message in sent] == [3, 3]


@pytest.mark.asyncio
async def test_a_review_arriving_mid_sync_is_in_the_badge_it_rings_with(
    mocker, alerts, sent
):
    _seed_reviews(mocker, [0, 1], arriving=2)

    await sync_awaiting_review(USER, chat_session_id=SESSION)
    await _settle()

    ((_, message),) = sent
    assert message.badge == 3


@pytest.mark.asyncio
async def test_a_resolved_alert_raised_again_counts_from_zero(mocker, alerts, sent):
    alerts.get_alert_condition.return_value = _condition(
        3, AlertConditionStatus.RESOLVED
    )
    _seed_waiting(mocker, 1)

    await sync_awaiting_review(USER, chat_session_id=SESSION)
    await _settle()

    ((_, message),) = sent
    assert message.badge == 1


@pytest.mark.asyncio
async def test_a_failing_sender_does_not_fail_the_review_sync(mocker, alerts):
    mocker.patch.object(
        triggers, "send_to_user", AsyncMock(side_effect=RuntimeError("Expo down"))
    )
    _seed_waiting(mocker, 1)

    await sync_awaiting_review(USER, chat_session_id=SESSION)
    await _settle()

    alerts.raise_alert_condition.assert_awaited_once()


# ---------- finished chats ---------- #


def _chat(
    *,
    expert_id: str | None = None,
    question: str | None = None,
    messages: list[ChatMessage] | None = None,
    origin: ChatSessionOrigin | None = "interactive",
) -> PaginatedMessages:
    session = ChatSessionInfo(
        session_id=SESSION,
        user_id=USER,
        usage=[],
        started_at=NOW,
        updated_at=NOW,
        expert_id=expert_id,
    )
    session.metadata.origin = origin
    if question:
        session.metadata.pending_question = PendingQuestion(text=question, asked_at=NOW)
    return PaginatedMessages(
        messages=messages or [],
        has_more=False,
        oldest_sequence=0,
        session=session,
    )


def _identity(name: str, *, archived: bool = False) -> ExpertIdentity:
    return ExpertIdentity(
        id=EXPERT, name=name, avatar_url=None, role="Analyst", is_archived=archived
    )


@pytest.fixture
def chat(mocker):
    chats = MagicMock(get_chat_messages_paginated=AsyncMock(return_value=None))
    experts = MagicMock(list_expert_identities=AsyncMock(return_value=[]))
    mocker.patch.object(triggers, "chat_db", return_value=chats)
    mocker.patch.object(triggers, "experts_db", return_value=experts)
    return MagicMock(chats=chats, experts=experts)


def _finished(
    status: Literal["completed", "failed"] = "completed",
    *,
    cancelled: bool = False,
    turn_origin: str | None = None,
) -> NotificationEvent:
    return NotificationEvent(
        user_id=USER,
        payload=CopilotCompletionPayload(
            type="copilot_completion",
            event="session_completed",
            session_id=SESSION,
            status=status,
            cancelled=cancelled,
            turn_origin=turn_origin,
        ),
    )


@pytest.mark.asyncio
async def test_a_finished_chat_sends_the_reply_from_its_expert(chat, sent, web_push):
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        expert_id=EXPERT,
        messages=[
            ChatMessage(role="user", content="How did sales go?", sequence=0),
            ChatMessage(
                role="assistant", content="**Up 12%** on last week.", sequence=1
            ),
            ChatMessage(role="tool", content="{}", sequence=2),
            ChatMessage(role="assistant", content="", sequence=3),
        ],
    )
    chat.experts.list_expert_identities.return_value = [_identity("Maya")]

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    ((user_id, message),) = sent
    assert user_id == USER
    assert message.kind == "reply" and message.category == "reply"
    assert message.title == "Maya"
    assert message.body == "Up 12% on last week."
    assert message.private_body == "Maya replied"
    assert message.href == f"/copilot?sessionId={SESSION}"
    web_push.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_finished_chat_with_an_open_question_sends_the_question(
    chat, sent, web_push
):
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        question="Which region should I start with?",
        messages=[ChatMessage(role="assistant", content="Before I go on…", sequence=1)],
    )

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    ((_, message),) = sent
    assert message.title == "Otto"
    assert message.body == "Which region should I start with?"
    assert message.private_body == "Otto has a question"


@pytest.mark.asyncio
async def test_an_archived_expert_replies_as_otto(chat, sent, web_push):
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        expert_id=EXPERT,
        messages=[ChatMessage(role="assistant", content="Done.", sequence=1)],
    )
    chat.experts.list_expert_identities.return_value = [
        _identity("Maya", archived=True)
    ]

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    ((_, message),) = sent
    assert message.title == "Otto"


@pytest.mark.asyncio
async def test_a_reply_before_a_long_run_of_tool_calls_still_reaches_the_phone(
    chat, sent, web_push
):
    tail = _chat(
        messages=[
            ChatMessage(role="assistant" if i % 2 else "tool", content="", sequence=i)
            for i in range(10, 20)
        ]
    )
    tail.has_more = True
    tail.oldest_sequence = 10
    earlier = _chat(
        messages=[
            ChatMessage(role="user", content="Check the numbers", sequence=8),
            ChatMessage(role="assistant", content="All checked.", sequence=9),
        ]
    )
    chat.chats.get_chat_messages_paginated.side_effect = [tail, earlier]

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    ((_, message),) = sent
    assert message.body == "All checked."
    older_call = chat.chats.get_chat_messages_paginated.await_args_list[1]
    assert older_call.kwargs["before_sequence"] == 10


@pytest.mark.asyncio
async def test_a_turn_without_readable_text_sends_nothing(chat, sent, web_push):
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        messages=[
            ChatMessage(role="assistant", content="An older reply.", sequence=0),
            ChatMessage(role="user", content="Go on", sequence=1),
            ChatMessage(role="assistant", content="", sequence=2),
        ],
    )

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    assert sent == []


@pytest.mark.asyncio
async def test_onboarding_events_send_nothing(chat, sent, web_push):
    event = NotificationEvent(
        user_id=USER,
        payload=NotificationPayload(type="onboarding", event="step_completed"),
    )

    await AsyncRedisNotificationEventBus().publish(event)
    await _settle()

    assert sent == []
    chat.chats.get_chat_messages_paginated.assert_not_awaited()


@pytest.mark.asyncio
async def test_other_events_send_nothing_to_the_phone(chat, sent, web_push):
    event = NotificationEvent(
        user_id=USER, payload=NotificationPayload(type="info", event="hi")
    )

    await AsyncRedisNotificationEventBus().publish(event)
    await _settle()

    assert sent == []
    web_push.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failing_sender_does_not_fail_the_publish(mocker, chat, web_push):
    mocker.patch.object(
        triggers, "send_to_user", AsyncMock(side_effect=RuntimeError("Expo down"))
    )
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        messages=[ChatMessage(role="assistant", content="Done.", sequence=1)],
    )

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    web_push.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failing_web_push_does_not_stop_the_phone_push(chat, sent, web_push):
    web_push.side_effect = RuntimeError("Web Push down")
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        messages=[ChatMessage(role="assistant", content="Done.", sequence=1)],
    )

    await AsyncRedisNotificationEventBus().publish(
        _finished("failed", turn_origin="chat")
    )
    await _settle()

    ((_, message),) = sent
    assert message.body == "Something went wrong. Open the chat to try again."


@pytest.mark.asyncio
async def test_a_session_an_automation_opened_sends_nothing(chat, sent, web_push):
    """Subtasks, sub-sessions, the AutoPilot block and scheduled runs finish
    like any chat, but a routine run must not ring the phone."""
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        origin="automation",
        messages=[ChatMessage(role="assistant", content="Done.", sequence=1)],
    )

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    assert sent == []
    web_push.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_message_typed_into_a_chat_a_run_opened_still_sends(
    chat, sent, web_push
):
    """An expert's run posts into a thread it opens; the person replies there."""
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        origin="automation",
        messages=[ChatMessage(role="assistant", content="Done.", sequence=1)],
    )

    await AsyncRedisNotificationEventBus().publish(_finished(turn_origin="chat"))
    await _settle()

    ((_, message),) = sent
    assert message.body == "Done."


@pytest.mark.asyncio
@pytest.mark.parametrize("turn_origin", ["scheduled", "spawned", "automation"])
async def test_a_turn_nobody_sent_sends_nothing(chat, sent, web_push, turn_origin):
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        messages=[ChatMessage(role="assistant", content="Done.", sequence=1)],
    )

    await AsyncRedisNotificationEventBus().publish(_finished(turn_origin=turn_origin))
    await _settle()

    assert sent == []
    chat.chats.get_chat_messages_paginated.assert_not_awaited()
    web_push.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("origin", ["interactive", None], ids=["own", "legacy"])
async def test_a_persons_own_chat_still_sends(chat, sent, web_push, origin):
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        origin=origin,
        messages=[ChatMessage(role="assistant", content="Done.", sequence=1)],
    )

    await AsyncRedisNotificationEventBus().publish(_finished())
    await _settle()

    ((_, message),) = sent
    assert message.body == "Done."


@pytest.mark.asyncio
async def test_a_turn_the_person_stopped_sends_nothing(chat, sent, web_push):
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        messages=[ChatMessage(role="assistant", content="Half a reply", sequence=1)],
    )

    await AsyncRedisNotificationEventBus().publish(_finished("failed", cancelled=True))
    await _settle()

    assert sent == []
    chat.chats.get_chat_messages_paginated.assert_not_awaited()
    web_push.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failure_nobody_can_place_sends_nothing(chat, sent, web_push):
    """A stale or rejected turn closes without saying what started it."""
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        messages=[ChatMessage(role="assistant", content="", sequence=1)],
    )

    await AsyncRedisNotificationEventBus().publish(_finished("failed"))
    await _settle()

    assert sent == []
    chat.chats.get_chat_messages_paginated.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_turn_that_failed_sends_the_failure_sentence(chat, sent, web_push):
    chat.chats.get_chat_messages_paginated.return_value = _chat(
        messages=[ChatMessage(role="assistant", content="Half a reply", sequence=1)],
    )

    await AsyncRedisNotificationEventBus().publish(
        _finished("failed", turn_origin="chat")
    )
    await _settle()

    ((_, message),) = sent
    assert message.body == "Something went wrong. Open the chat to try again."
