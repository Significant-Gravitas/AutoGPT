"""Pushing a chat turn's state to the Live Activities that follow the chat,
and the last push when the turn ends.

Fired and forgotten by their callers: errors are logged here, and nothing a
turn does waits on Apple.
"""

import logging
import time
from typing import Literal

from backend.data.mobile_live_activity import LiveActivityDTO
from backend.notifications.push.apns_sender import (
    ApnsCredentials,
    LiveActivityPush,
    PushOutcome,
    apns_credentials,
    send_live_activity_pushes,
)
from backend.notifications.push.live_activity_content import (
    ActivityContent,
    ActivityEvent,
    apns_payload,
    first_line,
)
from backend.notifications.push.triggers import load_reply_context
from backend.util.clients import get_database_manager_async_client

logger = logging.getLogger(__name__)

# Turns nobody started from the phone: a schedule, a subtask or a workflow's
# AutoPilot block. They neither move nor end the person's activity.
UNFOLLOWED_TURNS = frozenset({"scheduled", "spawned", "automation"})
# How far the database's clock may sit from this server's when telling an
# activity registered during a turn from one registered after it.
CLOCK_SLACK_SECONDS = 1.0


async def push_content(
    credentials: ApnsCredentials,
    user_id: str,
    activities: list[LiveActivityDTO],
    content: ActivityContent,
    event: ActivityEvent,
    *,
    retry: bool = False,
) -> PushOutcome:
    """Send `content` to each activity, then forget those Apple says are gone."""
    timestamp = int(time.time())
    priority: Literal[5, 10] = 5 if content.phase == "working" else 10
    pushes = [
        LiveActivityPush(
            push_token=activity.push_token,
            payload=apns_payload(
                content,
                event=event,
                show_previews=activity.show_previews,
                timestamp=timestamp,
            ),
            priority=priority,
        )
        for activity in activities
        # Every read is scoped to the user; this keeps a wrong row out anyway.
        if activity.user_id == user_id
    ]
    outcome = await send_live_activity_pushes(credentials, pushes, retry=retry)
    if outcome.gone:
        await get_database_manager_async_client().delete_gone_live_activities(
            user_id, outcome.gone
        )
    return outcome


async def finish_live_activities(
    user_id: str,
    session_id: str,
    status: Literal["completed", "failed"],
    cancelled: bool,
    turn_origin: str | None,
    ended_at: float | None = None,
) -> None:
    """At a turn's end, show "Needs you" while an approval or a question
    waits, and otherwise end each activity with how the turn ended.

    ``ended_at`` is when the turn ended: an activity registered after it
    follows the chat's next turn, which ends it itself. An end Apple could
    not take keeps its activity, so a later turn or the phone's next
    check-in can end it again.
    """
    try:
        if turn_origin in UNFOLLOWED_TURNS:
            return
        credentials = apns_credentials()
        if credentials is None:
            return
        db = get_database_manager_async_client()
        activities = [
            activity
            for activity in await db.get_live_activities(user_id, session_id)
            if ended_at is None
            or activity.registered_at.timestamp() <= ended_at + CLOCK_SLACK_SECONDS
        ]
        if not activities:
            return
        content = await _final_content(
            user_id,
            session_id,
            status,
            cancelled,
            turn_origin,
            ended_at=ended_at if ended_at is not None else time.time(),
        )
        if content.phase == "needs_you":
            # No later push of this turn would bring it, so it is retried too.
            await push_content(
                credentials, user_id, activities, content, "update", retry=True
            )
            return
        outcome = await push_content(
            credentials, user_id, activities, content, "end", retry=True
        )
        ended = set(outcome.delivered)
        await db.delete_live_activities(
            user_id, [a.activity_id for a in activities if a.push_token in ended]
        )
    except Exception:
        logger.exception(f"Could not finish the Live Activities of chat {session_id}")


async def _final_content(
    user_id: str,
    session_id: str,
    status: Literal["completed", "failed"],
    cancelled: bool,
    turn_origin: str | None,
    *,
    ended_at: float,
) -> ActivityContent:
    if cancelled:
        return ActivityContent(phase="stopped", ended_at=ended_at)
    db = get_database_manager_async_client()
    if await db.get_pending_reviews_for_chat_session(session_id, user_id):
        return ActivityContent(phase="needs_you")
    if status == "failed":
        return ActivityContent(phase="failed", ended_at=ended_at)
    context = await load_reply_context(
        user_id, session_id, status, turn_origin, respect_mute=False
    )
    if context and context.question_text:
        # Waits on the person even when no line of it reads as text.
        return ActivityContent(
            phase="needs_you", text=first_line(context.question_text)
        )
    reply = first_line(context.reply_text) if context else None
    return ActivityContent(phase="done", text=reply, ended_at=ended_at)
