"""Keeping the "waiting on your review" alert in step with reality.

This is one of the conditions the notification surface this replaces could not
report at all: an agent holding outputs that nothing will send until a human
approves or dismisses them. Because it is a *state* rather than an event, the
alert is re-derived from the live count every time the queue changes — so
approving the last item resolves the condition instead of leaving a stale alert
behind.

With tasks on for the person, a chat approval a task asks them for (one that
needs them, NEEDS_YOU) is left out: Otto's task email tells them about it, so
the chat alert would be a second email for the same thing. The keeper links
an approval to its task when the turn that parked it ends, after the alert
was raised, and writes the task's status after that, so
``sync_chat_review_alert`` re-derives a chat's alert afterwards without ever
raising it anew, and says to hold it back while the keeper may still get to
one of its approvals: a card parked lately, in a row the keeper has not read
yet, that no task has (in a chat whose keeper gives cards to tasks) or that a
task holds without asking for it yet (``review_alert_hold.py``). A card
whose task's write was lost is told by the alert once that hold is over.

The phone push follows the same count: it rings when that count grows, for
the newest approval in it, at once. The hold keeps back the alert's email
only, so with tasks on a card rings when it is parked, before the keeper
can give it to a task.

The queue is counted, not loaded: the sync runs on every queue change and the
rows carry payloads. Only a chat's alert with tasks on loads its waiting rows,
since the call a card holds, which links it to its task, is in its payload.
"""

import asyncio
import logging
from datetime import datetime
from typing import NamedTuple
from urllib.parse import quote

from prisma.bases import BasePendingHumanReview
from prisma.enums import AlertCause, ExpertTaskStatus, ReviewStatus
from prisma.models import PendingHumanReview
from prisma.types import PendingHumanReviewWhereInput

from backend.copilot.constants import AUTOPILOT_NAME, COPILOT_SESSION_PREFIX
from backend.copilot.tasks.gating import tasks_enabled
from backend.data import alerts as alerts_db
from backend.data.alerts import LIVE_STATUSES
from backend.data.db import transaction
from backend.data.db_accessors import expert_tasks_db
from backend.data.expert_task_models import ExpertTask
from backend.data.graph import get_graph_metadata
from backend.notifications.alert_causes import AwaitingReviewCause
from backend.notifications.push.triggers import push_review_waiting
from backend.notifications.review_alert_hold import keeper_may_link, tool_call_id
from backend.util.logging import TruncatedLogger

logger = TruncatedLogger(logging.getLogger(__name__), prefix="[ReviewAlerts]")

# Strong refs for in-flight phone pushes; asyncio only keeps weak ones.
_push_tasks: set[asyncio.Task] = set()


class _Queue(NamedTuple):
    """What the alert tells of the reviews waiting in one queue."""

    size: int
    """How many reviews wait."""
    oldest: datetime
    """When the oldest waiting review arrived."""
    newest: str
    """The newest waiting review's ``nodeExecId``: the one a push claims."""

    @classmethod
    def of(cls, waiting: list[PendingHumanReview]) -> "_Queue | None":
        """*waiting*, oldest first, as a queue; None when it is empty."""
        if not waiting:
            return None
        return cls(
            size=len(waiting),
            oldest=waiting[0].createdAt,
            newest=waiting[-1].nodeExecId,
        )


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
            where = _chat_reviews(chat_session_id)
            cause_key = _chat_cause_key(chat_session_id)
        elif graph_id:
            where = {"graphId": graph_id}
            cause_key = f"awaiting_review:{graph_id}"
        else:
            return
        # Read before the queue: a chat's alert is also re-derived from the
        # queue elsewhere (``sync_chat_review_alert``), and once that counts
        # a card parked just now, the count read here could no longer tell
        # that the card is new, and the phone would not ring for it.
        previous_count = await _previous_count(user_id, cause_key)
        if chat_session_id:
            # The alert an older deploy raised for this chat, keyed as an agent.
            await alerts_db.resolve_alert_condition(
                user_id, f"awaiting_review:{COPILOT_SESSION_PREFIX}{chat_session_id}"
            )
        queue = await _queue(user_id, where)
        if queue is not None and chat_session_id:
            queue = await _without_task_approvals(user_id, chat_session_id, queue)
        if queue is None:
            await alerts_db.resolve_alert_condition(user_id, cause_key)
            return

        if chat_session_id:
            cause = _chat_cause(chat_session_id, queue)
        else:
            assert graph_id
            metadata = await get_graph_metadata(graph_id=graph_id)
            cause = AwaitingReviewCause(
                cta_path=f"/library/agents/{graph_id}/reviews",
                agent=metadata.name if metadata else f"Workflow {graph_id[:8]}",
                count=queue.size,
                since_label=_since_label(queue.oldest),
            )
        await alerts_db.raise_alert_condition(
            user_id=user_id,
            cause=AlertCause.AWAITING_REVIEW,
            cause_key=cause_key,
            data=cause.model_dump(mode="json"),
        )
        task = asyncio.create_task(
            push_review_waiting(user_id, cause_key, cause, previous_count, queue.newest)
        )
        _push_tasks.add(task)
        task.add_done_callback(_push_tasks.discard)
    except Exception:
        logger.warning(
            f"Could not sync the awaiting-review alert for user {user_id} {scope}",
            exc_info=True,
        )


async def sync_chat_review_alert(user_id: str, session_id: str) -> bool:
    """Bring one chat's alert in line with the approvals no open task holds,
    without raising it anew: resolved when none is left, its count refreshed
    otherwise, its status and send time untouched either way, so it never
    emails again because of this. Nothing when the chat has no live alert.

    True while the alert is to be held back, neither told nor resolved: with
    tasks on, the keeper may still give one of its approvals to a task (see
    ``_keeper_may_link``). For the task keeper right after it links approvals
    to a task,
    and for the alert engine and the Briefing right before they tell the
    person. Never raises: a failure answers False, as before tasks."""
    cause_key = _chat_cause_key(session_id)
    try:
        waiting = await _waiting(user_id, _chat_reviews(session_id))
        linked = await _task_of_each(user_id, waiting)
        if linked is not None:
            waiting = [review for review, task in linked if _untold(task)]
        queue = _Queue.of(waiting)
        if queue is None:
            await alerts_db.resolve_alert_condition(user_id, cause_key)
            return False
        await alerts_db.refresh_alert_condition_data(
            user_id, cause_key, _chat_cause(session_id, queue).model_dump(mode="json")
        )
        return linked is not None and await keeper_may_link(
            user_id,
            session_id,
            [(review, task) for review, task in linked if _untold(task)],
        )
    except Exception:
        logger.warning(
            f"Could not re-derive the review alert for user {user_id} chat "
            f"{session_id}",
            exc_info=True,
        )
        return False


def _chat_reviews(session_id: str) -> PendingHumanReviewWhereInput:
    return {
        "OR": [
            {"chatSessionId": session_id},
            # Rows an older deploy wrote in the synthetic-graph shape.
            {"graphExecId": f"{COPILOT_SESSION_PREFIX}{session_id}"},
        ]
    }


def _chat_cause_key(session_id: str) -> str:
    return f"awaiting_review:chat:{session_id}"


async def _queue(user_id: str, where: PendingHumanReviewWhereInput) -> _Queue | None:
    """The waiting reviews *where* picks, counted rather than loaded; None
    when none waits."""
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
    if not count or newest is None or first is None:
        return None
    return _Queue(size=count, oldest=first.createdAt, newest=newest.nodeExecId)


async def _waiting(
    user_id: str, where: PendingHumanReviewWhereInput
) -> list[PendingHumanReview]:
    """The waiting reviews *where* picks, whole, oldest first: only for a
    chat with tasks on, whose cards are read for the call each holds."""
    where["userId"] = user_id
    where["status"] = ReviewStatus.WAITING
    return await PendingHumanReview.prisma().find_many(
        where=where,
        # nodeExecId breaks ties, so parallel syncs agree on the newest.
        order=[{"createdAt": "asc"}, {"nodeExecId": "asc"}],
    )


def _chat_cause(session_id: str, queue: _Queue) -> AwaitingReviewCause:
    return AwaitingReviewCause(
        cta_path=f"/copilot?sessionId={quote(session_id)}",
        agent=AUTOPILOT_NAME,
        count=queue.size,
        since_label=_since_label(queue.oldest),
    )


def _since_label(oldest: datetime) -> str:
    return f"{oldest.day} {oldest.strftime('%b %Y')}, {oldest.strftime('%H:%M')} UTC"


async def _without_task_approvals(
    user_id: str, session_id: str, queue: _Queue
) -> _Queue | None:
    """With tasks on, the chat's queue without the approvals an open task
    holds: Otto's task email tells the person about those, and one email is
    enough. With tasks off *queue* as it came, after only the switch's own
    read."""
    if not await tasks_enabled(user_id):
        return queue
    waiting = await _waiting(user_id, _chat_reviews(session_id))
    linked = await _tasks_holding(user_id, waiting)
    return _Queue.of([review for review, task in linked if _untold(task)])


async def _task_of_each(
    user_id: str, waiting: list[PendingHumanReview]
) -> list[tuple[PendingHumanReview, ExpertTask | None]] | None:
    """Each approval with the task it is linked to, if any. None with tasks
    off, or nothing waiting: then no task is read, and with nothing waiting
    not even the switch."""
    if not waiting or not await tasks_enabled(user_id):
        return None
    return await _tasks_holding(user_id, waiting)


async def _tasks_holding(
    user_id: str, waiting: list[PendingHumanReview]
) -> list[tuple[PendingHumanReview, ExpertTask | None]]:
    """Each approval with the task it is linked to, if any."""
    db = expert_tasks_db()
    return [
        (
            review,
            await db.find_task_by_link(
                user_id,
                "approval",
                review.nodeExecId,
                tool_call_id(review),
                parked_at=review.createdAt,
            ),
        )
        for review in waiting
    ]


def _untold(task: ExpertTask | None) -> bool:
    """An approval is the chat alert's to tell unless a task asks the person
    for it: Otto's task email tells a task's cards only while it needs them,
    and reads a new one however long the task has needed them (linking the
    card marks the task changed). A task that holds a card it does not ask
    for (its keeper's write was lost) leaves the card to the alert."""
    return task is None or task.status != ExpertTaskStatus.NEEDS_YOU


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
