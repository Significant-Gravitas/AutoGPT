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
task holds without asking for it yet. A card whose task's write was lost is
told by the alert once that hold is over.
"""

import logging
from datetime import UTC, datetime, timedelta
from urllib.parse import quote

from prisma.enums import AlertCause, ExpertTaskStatus, ReviewStatus
from prisma.models import ChatMessage, PendingHumanReview
from prisma.types import PendingHumanReviewWhereInput
from pydantic import BaseModel, ValidationError

from backend.copilot.constants import AUTOPILOT_NAME, COPILOT_SESSION_PREFIX
from backend.copilot.tasks.delegation import works_for_another_chat
from backend.copilot.tasks.gating import tasks_enabled
from backend.data import alerts as alerts_db
from backend.data.db_accessors import chat_db, expert_tasks_db
from backend.data.expert_task_models import ExpertTask
from backend.data.graph import get_graph_metadata
from backend.notifications.alert_causes import AwaitingReviewCause
from backend.util.logging import TruncatedLogger

logger = TruncatedLogger(logging.getLogger(__name__), prefix="[ReviewAlerts]")

# With tasks on, a card the gate parked is the keeper's to give to a task at
# the end of the turn that parked it, which can run on well past the alert's
# debounce. Until a task has it, or for this long after it parked, the chat's
# alert is held back rather than told; one no task takes by then is told, and
# so is one in a chat whose keeper gives cards to no task, or one in a row the
# keeper has already read past.
KEEPER_LINK_HOLD = timedelta(hours=1)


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
            # The alert an older deploy raised for this chat, keyed as an agent.
            await alerts_db.resolve_alert_condition(
                user_id, f"awaiting_review:{COPILOT_SESSION_PREFIX}{chat_session_id}"
            )
        elif graph_id:
            where = {"graphId": graph_id}
            cause_key = f"awaiting_review:{graph_id}"
        else:
            return
        waiting = await _waiting(user_id, where)
        if chat_session_id:
            waiting = await _without_task_approvals(user_id, waiting)
        if not waiting:
            await alerts_db.resolve_alert_condition(user_id, cause_key)
            return

        if chat_session_id:
            cause = _chat_cause(chat_session_id, waiting)
        else:
            assert graph_id
            metadata = await get_graph_metadata(graph_id=graph_id)
            cause = AwaitingReviewCause(
                cta_path=f"/library/agents/{graph_id}/reviews",
                agent=metadata.name if metadata else f"Workflow {graph_id[:8]}",
                count=len(waiting),
                since_label=_since_label(waiting),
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
        if not waiting:
            await alerts_db.resolve_alert_condition(user_id, cause_key)
            return False
        await alerts_db.refresh_alert_condition_data(
            user_id, cause_key, _chat_cause(session_id, waiting).model_dump(mode="json")
        )
        return linked is not None and await _keeper_may_link(
            user_id, session_id, linked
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


async def _waiting(
    user_id: str, where: PendingHumanReviewWhereInput
) -> list[PendingHumanReview]:
    where["userId"] = user_id
    where["status"] = ReviewStatus.WAITING
    return await PendingHumanReview.prisma().find_many(
        where=where, order={"createdAt": "asc"}
    )


def _chat_cause(
    session_id: str, waiting: list[PendingHumanReview]
) -> AwaitingReviewCause:
    return AwaitingReviewCause(
        cta_path=f"/copilot?sessionId={quote(session_id)}",
        agent=AUTOPILOT_NAME,
        count=len(waiting),
        since_label=_since_label(waiting),
    )


def _since_label(waiting: list[PendingHumanReview]) -> str:
    oldest = waiting[0].createdAt
    return f"{oldest.day} {oldest.strftime('%b %Y')}, {oldest.strftime('%H:%M')} UTC"


async def _without_task_approvals(
    user_id: str, waiting: list[PendingHumanReview]
) -> list[PendingHumanReview]:
    """With tasks on, drop the approvals an open task holds: Otto's task email
    tells the person about those, and one email is enough. With tasks off the
    list is returned as it came, after only the switch's own read."""
    linked = await _task_of_each(user_id, waiting)
    if linked is None:
        return waiting
    return [review for review, task in linked if _untold(task)]


async def _task_of_each(
    user_id: str, waiting: list[PendingHumanReview]
) -> list[tuple[PendingHumanReview, ExpertTask | None]] | None:
    """Each approval with the task it is linked to, if any. None with tasks
    off, or nothing waiting: then no task is read, and with nothing waiting
    not even the switch."""
    if not waiting or not await tasks_enabled(user_id):
        return None
    db = expert_tasks_db()
    return [
        (
            review,
            await db.find_task_by_link(
                user_id, "approval", review.nodeExecId, _tool_call_id(review)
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


async def _keeper_may_link(
    user_id: str,
    session_id: str,
    linked: list[tuple[PendingHumanReview, ExpertTask | None]],
) -> bool:
    """Whether the keeper may still hand one of the chat's untold approvals to
    the task email: a card the gate parked for a call within
    ``KEEPER_LINK_HOLD``, in a row the keeper has not read yet, that an open
    task holds but does not ask for yet, or that no task has yet in a chat
    whose keeper gives cards to tasks."""
    parked_since = datetime.now(UTC) - KEEPER_LINK_HOLD
    recent = [
        (task, call_id)
        for review, task in linked
        if review.createdAt > parked_since
        and _untold(task)
        and (call_id := _tool_call_id(review))
    ]
    for task, call_id in recent:
        if task is not None and task.is_open:
            if not await _read_past(session_id, call_id, task.last_sequence):
                return True
    calls = [call_id for task, call_id in recent if task is None]
    if not calls or not await _keeper_gives_cards_to_tasks(user_id, session_id):
        return False
    read_up_to = await expert_tasks_db().chat_task_watermark(session_id, user_id)
    for call_id in calls:
        if not await _read_past(session_id, call_id, read_up_to):
            return True
    return False


async def _keeper_gives_cards_to_tasks(user_id: str, session_id: str) -> bool:
    """Whether the chat's keeper gives a new card to a task: the chat is the
    user's and not archived, and it starts its own tasks or already has an
    open one. A thread that works for another chat starts none: that chat
    keeps the task."""
    session = await chat_db().get_chat_session_metadata(session_id)
    if session is None or session.user_id != user_id:
        return False
    if session.archived_at is not None:
        return False
    if not works_for_another_chat(session):
        return True
    open_tasks = await expert_tasks_db().list_chat_tasks(
        session_id, user_id, open_only=True
    )
    return bool(open_tasks)


async def _read_past(session_id: str, call_id: str, read_up_to: int) -> bool:
    """Whether the keeper has read the chat past the card's row: no later
    run reads that row again."""
    if read_up_to <= 0:
        return False
    row = await ChatMessage.prisma().find_first(
        where={"sessionId": session_id, "toolCallId": call_id, "role": "tool"}
    )
    return row is not None and row.sequence <= read_up_to


class _ReviewCall(BaseModel):
    tool_call_id: str = ""


def _tool_call_id(review: PendingHumanReview) -> str:
    """The parked call a chat approval holds; "" when the card names none."""
    try:
        return _ReviewCall.model_validate(review.payload).tool_call_id
    except ValidationError:
        return ""
