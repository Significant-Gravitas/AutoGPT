"""What a tool reports for a child session whose turn a Stop ended.

The turn's error reads like any other to a tool that waited for it. Its chat ends
on the stop marker, saved before the turn is reported as ended.
"""

import logging

from backend.copilot.hidden_rows import visible_to_model
from backend.copilot.model import ChatSession, get_chat_session
from backend.copilot.sdk.session_waiter import SessionOutcome
from backend.copilot.turn_ending import how_it_ended
from backend.util.tenancy_urls import copilot_path

from .models import SubSessionStatusResponse

logger = logging.getLogger(__name__)


def was_stopped(sub: ChatSession) -> bool:
    return bool(sub.messages) and how_it_ended(sub.messages) == "stopped"


async def stopped_while_waiting(
    outcome: SessionOutcome, sub_session_id: str
) -> ChatSession | None:
    """The child session as saved now, when the wait for it failed on a Stop."""
    if outcome != "failed":
        return None
    try:
        sub = await get_chat_session(sub_session_id)
    except Exception:
        # The turn did run: a failed read must not say anything else of it.
        logger.warning("Could not reload an ended sub-session", exc_info=True)
        return None
    return sub if sub is not None and was_stopped(sub) else None


def stopped_response(
    sub: ChatSession,
    *,
    parent_session_id: str | None,
    actor: str,
    borrowed: bool,
    elapsed: float,
) -> SubSessionStatusResponse:
    """With what the turn had written, after the last message it read. A
    *borrowed* thread is a teammate's own chat, where the user may have started
    the stopped turn, so its text stays there."""
    written = "" if borrowed else _written_since_the_last_message(sub)
    message = f"{actor} was stopped before it finished."
    if written:
        message += " The response is what it had written by then, not a result."
    return SubSessionStatusResponse(
        message=message,
        session_id=parent_session_id,
        status="cancelled",
        sub_session_id=sub.session_id,
        sub_autopilot_session_id=sub.session_id,
        sub_autopilot_session_link=copilot_path(
            sub.session_id, sub.organization_id, sub.team_id
        ),
        response=written or None,
        elapsed_seconds=round(elapsed, 2),
    ).from_outside(written)


def _written_since_the_last_message(sub: ChatSession) -> str:
    asked_at = max(
        (index for index, row in enumerate(sub.messages) if row.is_typed_by_user()),
        default=-1,
    )
    return "\n\n".join(
        row.content
        for row in visible_to_model(sub.messages[asked_at + 1 :])
        if row.role == "assistant" and row.content
    )
