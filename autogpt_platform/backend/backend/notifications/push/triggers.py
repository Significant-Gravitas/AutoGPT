"""Turning backend events into mobile push notifications.

Every trigger here is fired and forgotten by its caller and swallows its own
errors: a push must never fail or slow the thing that caused it.
"""

import logging
from typing import Literal

from backend.copilot.constants import AUTOPILOT_NAME
from backend.copilot.model import ChatMessage
from backend.data.db_accessors import chat_db, experts_db
from backend.notifications.alert_causes import AwaitingReviewCause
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


async def push_chat_finished(
    user_id: str, session_id: str, status: Literal["completed", "failed"]
) -> None:
    """Tell the user's phones that a chat turn finished, with the reply or the
    question it ended on."""
    try:
        context = await _load_reply_context(user_id, session_id, status)
        if context is None:
            return
        message = compose_reply(context)
        if message is None:
            return
        await send_to_user(user_id, message)
    except Exception:
        logger.exception(f"Could not push the finished chat {session_id}")


async def push_review_waiting(
    user_id: str, cause_key: str, cause: AwaitingReviewCause, previous_count: int
) -> None:
    """Tell the user's phones that outputs wait on their review, only when the
    queue grew: approving one of three does not ring the phone again."""
    try:
        if cause.count <= previous_count:
            return
        await send_to_user(
            user_id, compose_approval(cause, cause_key, badge=cause.count)
        )
    except Exception:
        logger.exception(f"Could not push the waiting review {cause_key}")


# The single place a finished chat's reply context is loaded: its last
# assistant message, its open question and the name of who answered.
async def _load_reply_context(
    user_id: str, session_id: str, status: Literal["completed", "failed"]
) -> ReplyContext | None:
    page = await chat_db().get_chat_messages_paginated(
        session_id, limit=_TAIL_MESSAGES, user_id=user_id
    )
    if page is None:
        return None
    session = page.session
    # Subtasks, sub-sessions, the AutoPilot block and scheduled runs are opened
    # by automations; a routine run that finishes must not ring the phone.
    if session.metadata.origin == "automation":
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
        reply_text=_last_reply(page.messages),
        question_text=question.text if question else None,
    )


def _last_reply(messages: list[ChatMessage]) -> str | None:
    """The text of the last assistant message in the latest turn; an earlier
    turn's reply is never shown as this one's."""
    for message in reversed(messages):
        if message.role == "user":
            return None
        if message.role == "assistant" and message.content:
            return message.content
    return None
