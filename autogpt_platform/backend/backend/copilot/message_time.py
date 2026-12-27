"""When a person wrote the message a turn answers."""

import time
from datetime import datetime, timezone

from backend.copilot.pending_messages import PendingMessage


def when_written(
    request_arrival_at: float = 0.0, queued: list[PendingMessage] | None = None
) -> datetime:
    """When the last of a turn's words came in: its own message's, or those of
    *queued* ones, sent while Otto was working.

    Called as the turn starts: one that was told no time (a message from a
    chat platform, a schedule's prompt) starts when its message comes in.
    """
    sent = max([request_arrival_at, *(pm.enqueued_at for pm in queued or [])])
    return datetime.fromtimestamp(sent or time.time(), timezone.utc)
