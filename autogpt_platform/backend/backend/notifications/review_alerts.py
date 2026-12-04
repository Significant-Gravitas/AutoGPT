"""Keeping the "waiting on your review" alert in step with reality.

This is one of the conditions the notification surface this replaces could not
report at all: an agent holding outputs that nothing will send until a human
approves or dismisses them. Because it is a *state* rather than an event, the
alert is re-derived from the live count every time the queue changes — so
approving the last item resolves the condition instead of leaving a stale alert
behind.

With tasks on for the person, a chat approval an open task holds is left out:
Otto's task email tells them about it, so the chat alert would be a second
email for the same thing.
"""

import logging
from urllib.parse import quote

from prisma.enums import AlertCause, ReviewStatus
from prisma.models import PendingHumanReview
from prisma.types import PendingHumanReviewWhereInput
from pydantic import BaseModel, ValidationError

from backend.copilot.constants import AUTOPILOT_NAME, COPILOT_SESSION_PREFIX
from backend.copilot.tasks.gating import tasks_enabled
from backend.data import alerts as alerts_db
from backend.data.db_accessors import expert_tasks_db
from backend.data.graph import get_graph_metadata
from backend.notifications.alert_causes import AwaitingReviewCause
from backend.util.logging import TruncatedLogger

logger = TruncatedLogger(logging.getLogger(__name__), prefix="[ReviewAlerts]")


async def sync_awaiting_review(
    user_id: str, graph_id: str | None = None, *, chat_session_id: str | None = None
) -> None:
    """Raise, update or clear the review-queue alert for one agent or one chat.

    Never raises: a notification must not fail the review flow that triggered
    it.
    """
    scope = f"chat {chat_session_id}" if chat_session_id else f"agent {graph_id}"
    try:
        if chat_session_id:
            where: PendingHumanReviewWhereInput = {
                "OR": [
                    {"chatSessionId": chat_session_id},
                    # Rows an older deploy wrote in the synthetic-graph shape.
                    {"graphExecId": f"{COPILOT_SESSION_PREFIX}{chat_session_id}"},
                ]
            }
            cause_key = f"awaiting_review:chat:{chat_session_id}"
            # The alert an older deploy raised for this chat, keyed as an agent.
            await alerts_db.resolve_alert_condition(
                user_id, f"awaiting_review:{COPILOT_SESSION_PREFIX}{chat_session_id}"
            )
        elif graph_id:
            where = {"graphId": graph_id}
            cause_key = f"awaiting_review:{graph_id}"
        else:
            return
        where["userId"] = user_id
        where["status"] = ReviewStatus.WAITING
        waiting = await PendingHumanReview.prisma().find_many(
            where=where,
            order={"createdAt": "asc"},
        )
        if chat_session_id:
            waiting = await _without_task_approvals(user_id, waiting)
        if not waiting:
            await alerts_db.resolve_alert_condition(user_id, cause_key)
            return

        oldest = waiting[0].createdAt
        if chat_session_id:
            agent = AUTOPILOT_NAME
            cta_path = f"/copilot?sessionId={quote(chat_session_id)}"
        else:
            assert graph_id
            metadata = await get_graph_metadata(graph_id=graph_id)
            agent = metadata.name if metadata else f"Workflow {graph_id[:8]}"
            cta_path = f"/library/agents/{graph_id}/reviews"
        cause = AwaitingReviewCause(
            cta_path=cta_path,
            agent=agent,
            count=len(waiting),
            since_label=f"{oldest.day} {oldest.strftime('%b %Y')}, {oldest.strftime('%H:%M')} UTC",
        )
        await alerts_db.raise_alert_condition(
            user_id=user_id,
            cause=AlertCause.AWAITING_REVIEW,
            cause_key=cause_key,
            data=cause.model_dump(mode="json"),
        )
    except Exception:
        logger.warning(
            f"Could not sync the awaiting-review alert for user {user_id} {scope}",
            exc_info=True,
        )


async def sync_chat_review_alert(user_id: str, session_id: str) -> None:
    """Re-derive one chat's awaiting-review alert; for the alert engine, which
    reaches it over the DatabaseManager."""
    await sync_awaiting_review(user_id, chat_session_id=session_id)


async def _without_task_approvals(
    user_id: str, waiting: list[PendingHumanReview]
) -> list[PendingHumanReview]:
    """With tasks on, drop the approvals an open task holds: Otto's task email
    tells the person about those, and one email is enough. With tasks off the
    list is returned as it came, after only the switch's own read."""
    if not waiting or not await tasks_enabled(user_id):
        return waiting
    db = expert_tasks_db()
    kept: list[PendingHumanReview] = []
    for review in waiting:
        task = await db.find_task_by_link(
            user_id, "approval", review.nodeExecId, _tool_call_id(review)
        )
        if task is None or not task.is_open:
            kept.append(review)
    return kept


class _ReviewCall(BaseModel):
    tool_call_id: str = ""


def _tool_call_id(review: PendingHumanReview) -> str:
    """The parked call a chat approval holds; "" when the card names none."""
    try:
        return _ReviewCall.model_validate(review.payload).tool_call_id
    except ValidationError:
        return ""
