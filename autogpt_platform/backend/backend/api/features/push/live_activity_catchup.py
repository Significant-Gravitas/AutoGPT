"""Ending an activity whose turn finished before its push token arrived.

A short turn can end before the phone registers the activity's token, so the
turn's last push finds no one to send to and the lock screen would stay on
"Working…". Registration checks for that case and sends the last push itself.
"""

import asyncio
import logging

from backend.copilot import stream_registry
from backend.notifications.push.live_activity_push import finish_live_activities

logger = logging.getLogger(__name__)

# The turn starts as the message reaches the server, a moment before the phone
# starts the activity, and the activity's age is measured a network trip late.
TURN_SLACK_SECONDS = 2.0

_tasks: set[asyncio.Task] = set()


def catch_up_later(user_id: str, session_id: str, started_at: float) -> None:
    """Run `catch_up` in the background, so registering never waits on Apple."""
    task = asyncio.create_task(catch_up(user_id, session_id, started_at))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


async def catch_up(user_id: str, session_id: str, started_at: float) -> None:
    """Finish the activity when the turn the phone started is already over.

    ``started_at`` is when the activity started, on the server's clock.
    """
    try:
        meta = await stream_registry.get_session(session_id)
    except Exception:
        logger.exception(f"Could not read the turn of chat {session_id}")
        return
    if meta is None or meta.user_id != user_id or meta.status == "running":
        return
    if meta.created_at.timestamp() < started_at - TURN_SLACK_SECONDS:
        # The last turn on record is older than the activity: the phone's turn
        # has not started yet, and its own end will finish the activity.
        return
    await finish_live_activities(
        user_id, session_id, meta.status, meta.cancelled, "chat"
    )
