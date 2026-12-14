"""Turning backend events into mobile push notifications.

Every trigger here is fired and forgotten by its caller and swallows its own
errors: a push must never fail or slow the thing that caused it.
"""

import logging
from typing import Literal

from backend.copilot.constants import AUTOPILOT_NAME
from backend.copilot.db import PaginatedMessages
from backend.copilot.model import ChatMessage
from backend.data.db_accessors import chat_db, experts_db
from backend.notifications.alert_causes import AwaitingReviewCause
from backend.notifications.dedupe import claim_once
from backend.notifications.push.compose import (
    ReplyContext,
    compose_approval,
    compose_reply,
)
from backend.notifications.push.expo_sender import send_to_user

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
        context = await _load_reply_context(user_id, session_id, status, turn_origin)
        if context is None:
            return
        message = compose_reply(context)
        if message is None:
            return
        await send_to_user(user_id, message)
    except Exception:
        logger.exception(f"Could not push the finished chat {session_id}")


async def push_review_waiting(
    user_id: str,
    cause_key: str,
    cause: AwaitingReviewCause,
    previous_count: int,
    newest_review_id: str,
) -> None:
    """Tell the user's phones that outputs wait on their review, only when the
    queue grew: approving one of three does not ring the phone again."""
    try:
        if cause.count <= previous_count:
            return
        claim = f"push_review:{user_id}:{newest_review_id}"
        if not await claim_once(claim, _REVIEW_CLAIM_TTL_SECONDS):
            return
        await send_to_user(
            user_id, compose_approval(cause, cause_key, badge=cause.count)
        )
    except Exception:
        logger.exception(f"Could not push the waiting review {cause_key}")


# The single place a finished chat's reply context is loaded: its last
# assistant message, its open question and the name of who answered.
async def _load_reply_context(
    user_id: str,
    session_id: str,
    status: Literal["completed", "failed"],
    turn_origin: str | None,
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
    )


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
