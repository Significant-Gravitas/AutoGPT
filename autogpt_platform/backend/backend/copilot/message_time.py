"""When a person wrote the message a turn answers."""

import time
from datetime import datetime, timezone

from backend.copilot.pending_messages import PendingMessage


def when_written(
    request_arrival_at: float, continued: list[PendingMessage] | None = None
) -> datetime:
    """When the turn's message came in or, for a turn that carries on with
    messages sent while it ran, when the last of them did.

    Called as the turn starts: one that was told neither time (a message from
    a chat platform, a schedule's prompt) starts when its message comes in.
    """
    sent = max((pm.enqueued_at for pm in continued or []), default=request_arrival_at)
    return datetime.fromtimestamp(sent or time.time(), timezone.utc)
