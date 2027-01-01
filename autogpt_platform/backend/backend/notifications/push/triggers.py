"""Turning backend events into mobile push notifications.

Every trigger here is fired and forgotten by its caller and swallows its own
errors: a push must never fail or slow the thing that caused it.
"""

import logging
from datetime import datetime
from functools import partial
from typing import Literal

from prisma.enums import ReviewStatus

from backend.copilot.constants import AUTOPILOT_NAME
from backend.copilot.db import PaginatedMessages
from backend.copilot.model import ChatMessage
from backend.data import alerts as alerts_db
from backend.data.alerts import LIVE_STATUSES
from backend.data.db_accessors import (
    chat_db,
    expert_notifications_db,
    experts_db,
    review_db,
)
from backend.notifications.alert_causes import AwaitingReviewCause
from backend.notifications.dedupe import claim_once
from backend.notifications.push.compose import (
    ReplyContext,
    asks_question,
    compose_approval,
    compose_reply,
)
from backend.notifications.push.delivery import deliver_finished, deliver_needs_you
from backend.notifications.push.models import PushMessage

logger = logging.getLogger(__name__)

# Enough of a chat's tail to reach the turn's last assistant message past the
# tool calls that end most turns.
_TAIL_MESSAGES = 10
# Older pages read when a turn ends on a long run of tool calls, before giving
# up on finding its reply.
_MAX_EARLIER_PAGES = 5
# `turn_tracing.turn_origin` values for turns nobody sent.
_UNWATCHED_TURNS = frozenset({"scheduled", "spawned", "automation"})
# Two review syncs for the same queue can run at once and both read the old
# count. Each waiting review rings the phone at most once: the first sync to
# claim the newest one sends, the other stays quiet.
_REVIEW_CLAIM_TTL_SECONDS = 60 * 60 * 24


async def push_chat_finished(
    user_id: str,
    session_id: str,
    status: Literal["completed", "failed"],
    turn_origin: str | None = None,
) -> None:
    """Tell the user's phones that a chat turn finished, with the reply or the
    question it ended on."""
    try:
        # A schedule, a subtask or a workflow's AutoPilot block started it:
        # nobody is waiting on this reply.
        if turn_origin in _UNWATCHED_TURNS:
            return
        # The executor always says what started the turn. Only the paths that
        # close a turn it never ran (rejected, stale, never admitted) leave it
        # out, and a failure there may be a schedule's, not the person's.
        if turn_origin is None and status == "failed":
            return
        context = await load_reply_context(user_id, session_id, status, turn_origin)
        if context is None:
            return
        message = compose_reply(context)
        if message is None:
            return
        if not asks_question(context):
            await deliver_finished(user_id, message)
            return
        still_open = partial(
            _if_question_still_open,
            message,
            user_id,
            session_id,
            context.question_asked_at,
        )
        await deliver_needs_you(user_id, message, still_open)
    except Exception:
        logger.exception(f"Could not push the finished chat {session_id}")


async def push_review_waiting(
    user_id: str,
    cause_key: str,
    cause: AwaitingReviewCause,
    previous_count: int,
    newest_review_id: str,
    *,
    chat_session_id: str | None = None,
    graph_exec_id: str | None = None,
) -> None:
    """Tell the user's phones that outputs wait on their review, only when the
    queue grew: approving one of three does not ring the phone again.

    `chat_session_id` or `graph_exec_id` says where the newest review came
    from, so an expert the user turned off stays quiet."""
    try:
        if cause.count <= previous_count:
            return
        if await _review_muted(user_id, chat_session_id, graph_exec_id):
            return
        claim = f"push_review:{user_id}:{newest_review_id}"
        if not await claim_once(claim, _REVIEW_CLAIM_TTL_SECONDS):
            return
        await deliver_needs_you(
            user_id,
            compose_approval(cause, cause_key, badge=cause.count),
            partial(
                _approval_if_still_waiting,
                user_id,
                cause_key,
                newest_review_id,
                chat_session_id,
                graph_exec_id,
            ),
        )
    except Exception:
        logger.exception(f"Could not push the waiting review {cause_key}")


# The single place a finished chat's reply context is loaded: its last
# assistant message, its open question and the name of who answered.
# `respect_mute=False` reads a muted expert's chat too: muting silences its
# pushes, not the lock screen task the person chose to follow.
async def load_reply_context(
    user_id: str,
    session_id: str,
    status: Literal["completed", "failed"],
    turn_origin: str | None,
    *,
    respect_mute: bool = True,
) -> ReplyContext | None:
    page = await chat_db().get_chat_messages_paginated(
        session_id, limit=_TAIL_MESSAGES, user_id=user_id
    )
    if page is None:
        return None
    session = page.session
    # A chat an automation opened rings only for a message someone typed in
    # it, such as a reply in the thread an expert's run posted to.
    if session.metadata.origin == "automation" and turn_origin != "chat":
        return None
    if (
        respect_mute
        and session.expert_id
        and await expert_notifications_db().is_expert_muted(user_id, session.expert_id)
    ):
        return None
    sender_name = AUTOPILOT_NAME
    if session.expert_id:
        # Archived experts count as gone, the way Home treats them.
        identities = await experts_db().list_expert_identities(user_id)
        sender_name = next(
            (
                identity.name
                for identity in identities
                if identity.id == session.expert_id and not identity.is_archived
            ),
            AUTOPILOT_NAME,
        )
    question = session.metadata.pending_question
    return ReplyContext(
        session_id=session_id,
        sender_name=sender_name,
        status=status,
        reply_text=await _last_reply(user_id, page),
        question_text=question.text if question else None,
        question_asked_at=question.asked_at if question else None,
    )


async def _review_muted(
    user_id: str, chat_session_id: str | None, graph_exec_id: str | None
) -> bool:
    mutes = expert_notifications_db()
    if chat_session_id:
        return await mutes.is_chat_muted(user_id, chat_session_id)
    if graph_exec_id:
        return await mutes.is_graph_execution_muted(user_id, graph_exec_id)
    return False


async def _if_question_still_open(
    message: PushMessage,
    user_id: str,
    session_id: str,
    asked_at: datetime | None,
) -> PushMessage | None:
    """The question's push, if the chat still waits on that same question
    (not a later one in the same words) and its expert was not turned off."""
    page = await chat_db().get_chat_messages_paginated(
        session_id, limit=1, user_id=user_id
    )
    if page is None:
        return None
    session = page.session
    question = session.metadata.pending_question
    if question is None or question.asked_at != asked_at:
        return None
    if session.expert_id and await expert_notifications_db().is_expert_muted(
        user_id, session.expert_id
    ):
        return None
    return message


async def _approval_if_still_waiting(
    user_id: str,
    cause_key: str,
    review_id: str,
    chat_session_id: str | None,
    graph_exec_id: str | None,
) -> PushMessage | None:
    """The approval push as the queue stands now, if the review that raised
    it still waits and its expert was not turned off.

    Keyed on that review, not on the queue's alert: a queue cleared and
    filled again reopens the same alert, and the new review waits out its own
    delay in its own push.
    """
    reviews = await review_db().get_reviews_by_node_exec_ids([review_id], user_id)
    review = reviews.get(review_id)
    if review is None or review.status != ReviewStatus.WAITING:
        return None
    if await _review_muted(user_id, chat_session_id, graph_exec_id):
        return None
    condition = await alerts_db.get_alert_condition(user_id, cause_key)
    if condition is None or condition.status not in LIVE_STATUSES:
        return None
    cause = AwaitingReviewCause.model_validate(condition.data)
    return compose_approval(cause, cause_key, badge=cause.count)


async def _last_reply(user_id: str, page: PaginatedMessages) -> str | None:
    """The text of the last assistant message in the latest turn, reading
    older pages while the turn's tool calls hide it. An earlier turn's reply is
    never shown as this one's."""
    for _ in range(_MAX_EARLIER_PAGES + 1):
        reply, turn_started = _reply_in(page.messages)
        if reply is not None or turn_started:
            return reply
        if not page.has_more or page.oldest_sequence is None:
            return None
        earlier = await chat_db().get_chat_messages_paginated(
            page.session.session_id,
            limit=_TAIL_MESSAGES,
            before_sequence=page.oldest_sequence,
            user_id=user_id,
        )
        if earlier is None:
            return None
        page = earlier
    return None


def _reply_in(messages: list[ChatMessage]) -> tuple[str | None, bool]:
    """The newest readable assistant text in `messages`, and whether the
    turn's opening user message was reached first."""
    for message in reversed(messages):
        if message.role == "user":
            return None, True
        if message.role == "assistant" and message.content:
            return message.content, False
    return None, False
