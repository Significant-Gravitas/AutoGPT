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


async def push_content(
    credentials: ApnsCredentials,
    user_id: str,
    activities: list[LiveActivityDTO],
    content: ActivityContent,
    event: ActivityEvent,
) -> None:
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
    gone = set(await send_live_activity_pushes(credentials, pushes))
    if gone:
        await get_database_manager_async_client().delete_live_activities(
            user_id, [a.activity_id for a in activities if a.push_token in gone]
        )


async def finish_live_activities(
    user_id: str,
    session_id: str,
    status: Literal["completed", "failed"],
    cancelled: bool,
    turn_origin: str | None,
) -> None:
    """At a turn's end, show "Needs you" while an approval or a question
    waits, and otherwise end each activity with how the turn ended."""
    try:
        if turn_origin in UNFOLLOWED_TURNS:
            return
        credentials = apns_credentials()
        if credentials is None:
            return
        db = get_database_manager_async_client()
        activities = await db.get_live_activities(user_id, session_id)
        if not activities:
            return
        content = await _final_content(
            user_id, session_id, status, cancelled, turn_origin
        )
        if content.phase == "needs_you":
            await push_content(credentials, user_id, activities, content, "update")
            return
        await push_content(credentials, user_id, activities, content, "end")
        await db.delete_live_activities(user_id, [a.activity_id for a in activities])
    except Exception:
        logger.exception(f"Could not finish the Live Activities of chat {session_id}")


async def _final_content(
    user_id: str,
    session_id: str,
    status: Literal["completed", "failed"],
    cancelled: bool,
    turn_origin: str | None,
) -> ActivityContent:
    if cancelled:
        return ActivityContent(phase="stopped", ended_at=time.time())
    db = get_database_manager_async_client()
    if await db.get_pending_reviews_for_chat_session(session_id, user_id):
        return ActivityContent(phase="needs_you")
    if status == "failed":
        return ActivityContent(phase="failed", ended_at=time.time())
    context = await load_reply_context(user_id, session_id, status, turn_origin)
    question = first_line(context.question_text) if context else None
    if question:
        return ActivityContent(phase="needs_you", text=question)
    reply = first_line(context.reply_text) if context else None
    return ActivityContent(phase="done", text=reply, ended_at=time.time())
