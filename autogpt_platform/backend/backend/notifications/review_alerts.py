"""Keeping the "waiting on your review" alert in step with reality.

This is one of the conditions the notification surface this replaces could not
report at all: an agent holding outputs that nothing will send until a human
approves or dismisses them. Because it is a *state* rather than an event, the
alert is re-derived from the live count every time the queue changes — so
approving the last item resolves the condition instead of leaving a stale alert
behind.
"""

import asyncio
import logging
from datetime import datetime

from prisma.bases import BasePendingHumanReview
from prisma.enums import AlertCause, ReviewStatus
from prisma.models import PendingHumanReview
from prisma.types import PendingHumanReviewWhereInput

from backend.api.features.library.db import get_library_agent_id_by_graph_id
from backend.copilot.constants import AUTOPILOT_NAME, COPILOT_SESSION_PREFIX
from backend.data import alerts as alerts_db
from backend.data.alerts import LIVE_STATUSES
from backend.data.db import transaction
from backend.data.graph import get_graph_metadata
from backend.notifications.alert_causes import AwaitingReviewCause
from backend.notifications.push.triggers import push_review_waiting
from backend.util.logging import TruncatedLogger
from backend.util.tenancy_urls import builder_path, copilot_path, library_agent_path

logger = TruncatedLogger(logging.getLogger(__name__), prefix="[ReviewAlerts]")

# Strong refs for in-flight phone pushes; asyncio only keeps weak ones.
_push_tasks: set[asyncio.Task] = set()


async def sync_awaiting_review(
    user_id: str,
    graph_id: str | None = None,
    graph_exec_id: str | None = None,
    *,
    chat_session_id: str | None = None,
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
            if graph_exec_id:
                where["graphExecId"] = graph_exec_id
            cause_key = f"awaiting_review:{graph_exec_id or graph_id}"
        else:
            return
        where["userId"] = user_id
        where["status"] = ReviewStatus.WAITING
        # One snapshot, so the count always includes the review a push claims.
        async with transaction() as tx:
            await tx.execute_raw("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            # Counted, not loaded: runs on every queue change, and rows carry payloads.
            count = await PendingHumanReview.prisma(tx).count(where=where)
            newest = await _QueueEnd.prisma(tx).find_first(
                where=where,
                # nodeExecId breaks ties, so parallel syncs agree on the newest.
                order=[{"createdAt": "desc"}, {"nodeExecId": "desc"}],
            )
            first = await _QueueEnd.prisma(tx).find_first(
                where=where, order={"createdAt": "asc"}
            )
            if first is None:
                in_first_scope = 0
            else:
                # One alert's reviews all live in one organization and team:
                # counted again within the first one's, they are all there.
                scoped = where.copy()
                scoped["organizationId"] = first.organizationId
                scoped["teamId"] = first.teamId
                in_first_scope = await PendingHumanReview.prisma(tx).count(where=scoped)
        if not count or newest is None or first is None:
            await alerts_db.resolve_alert_condition(user_id, cause_key)
            return

        if in_first_scope != count:
            raise ValueError("Pending reviews for one alert have mixed scopes")
        oldest = first.createdAt
        organization_id, team_id = first.organizationId, first.teamId
        # The scope the alert is held to: a workflow's, through its run
        # (`raise_alert_condition`). A chat names no run to hold an
        # organization's alert to, so its alert is the person's own, as a
        # scheduled chat's is; its link opens the chat where it lives.
        alert_scope = (None, None) if chat_session_id else (organization_id, team_id)
        if chat_session_id:
            agent_name = AUTOPILOT_NAME
            cta_path = copilot_path(chat_session_id, organization_id, team_id)
        else:
            assert graph_id
            metadata = await get_graph_metadata(graph_id=graph_id)
            agent_name = f"Workflow {graph_id[:8]}"
            if metadata is not None and (
                metadata.organization_id,
                metadata.team_id,
            ) == (organization_id, team_id):
                agent_name = metadata.name or agent_name
            library_agent_id = await get_library_agent_id_by_graph_id(
                user_id,
                graph_id,
                organization_id,
                team_id,
            )
            if library_agent_id:
                cta_path = library_agent_path(
                    library_agent_id,
                    organization_id,
                    team_id,
                    active_tab="runs",
                    active_item=graph_exec_id,
                )
            else:
                cta_path = builder_path(
                    graph_id,
                    first.graphVersion,
                    organization_id,
                    team_id,
                    execution_id=graph_exec_id,
                )
        cause = AwaitingReviewCause(
            cta_path=cta_path,
            agent=agent_name,
            count=count,
            since_label=f"{oldest.day} {oldest.strftime('%b %Y')}, {oldest.strftime('%H:%M')} UTC",
        )
        previous_count = await _previous_count(user_id, cause_key)
        await alerts_db.raise_alert_condition(
            user_id=user_id,
            cause=AlertCause.AWAITING_REVIEW,
            cause_key=cause_key,
            data=cause.model_dump(mode="json"),
            organization_id=alert_scope[0],
            team_id=alert_scope[1],
            source_graph_execution_id=graph_exec_id,
        )
        task = asyncio.create_task(
            push_review_waiting(
                user_id,
                cause_key,
                cause,
                previous_count,
                newest.nodeExecId,
                chat_session_id=chat_session_id,
                graph_exec_id=None if chat_session_id else newest.graphExecId,
            )
        )
        _push_tasks.add(task)
        task.add_done_callback(_push_tasks.discard)
    except Exception:
        logger.warning(
            f"Could not sync the awaiting-review alert for user {user_id} {scope}",
            exc_info=True,
        )


async def _previous_count(user_id: str, cause_key: str) -> int:
    """The count the live alert last held, read before raising overwrites it.

    A resolved condition counts from 0, so raising it again rings the phone
    again. A failed read also counts from 0: it may ring the phone once more,
    but must not stop the email alert from being raised.
    """
    try:
        existing = await alerts_db.get_alert_condition(user_id, cause_key)
    except Exception:
        logger.warning(
            f"Could not read the awaiting-review alert {cause_key} for user {user_id}",
            exc_info=True,
        )
        return 0
    if existing and existing.status in LIVE_STATUSES:
        return existing.data.get("count", 0)
    return 0


class _QueueEnd(BasePendingHumanReview):
    """Prisma selects only the declared fields, so `payload` is never read."""

    createdAt: datetime
    nodeExecId: str
    organizationId: str | None = None
    teamId: str | None = None
    graphVersion: int | None = None
    graphExecId: str | None = None
