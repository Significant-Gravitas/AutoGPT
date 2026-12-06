"""Whether a chat's awaiting-review alert is held back for the task keeper.

With tasks on, a card the gate parks is the keeper's to give to a task at the
end of the turn that parked it, and Otto's task email tells a task's cards.
The chat's alert is raised when the card is parked, so until the keeper has
had the card it is held back, neither told nor resolved
(``review_alerts.sync_chat_review_alert``).
"""

from datetime import UTC, datetime, timedelta
from typing import Any

from prisma.models import ChatMessage, PendingHumanReview
from prisma.types import ChatMessageWhereInput
from pydantic import BaseModel, ValidationError

from backend.copilot.tasks.delegation import works_for_another_chat
from backend.data.db_accessors import chat_db, expert_tasks_db
from backend.data.expert_task_models import ExpertTask

# With tasks on, a card the gate parked is the keeper's to give to a task at
# the end of the turn that parked it, which can run on well past the alert's
# debounce. Until a task has it, or for this long after it parked, the chat's
# alert is held back rather than told; one no task takes by then is told, and
# so is one in a chat whose keeper gives cards to no task, or one in a row the
# keeper has already read past.
KEEPER_LINK_HOLD = timedelta(hours=1)


async def keeper_may_link(
    user_id: str,
    session_id: str,
    linked: list[tuple[PendingHumanReview, ExpertTask | None]],
) -> bool:
    """Whether the keeper may still hand one of the chat's untold approvals
    (*linked*, each with the task it is linked to) to the task email: a card the gate parked within ``KEEPER_LINK_HOLD``, in a
    row the keeper has not read yet, that an open task holds but does not
    ask for yet, or that no task has yet in a chat whose keeper gives cards
    to tasks. A card the gate parked naming no call (an MCP tool's) is held
    back the same way, its task found through any of its links; any other
    approval is the alert's to tell."""
    parked_since = datetime.now(UTC) - KEEPER_LINK_HOLD
    recent = [
        (task, review)
        for review, task in linked
        if review.createdAt > parked_since and _may_join(review)
    ]
    for task, review in recent:
        if task is not None and task.is_open:
            if not await _read_past(session_id, review, task.last_sequence):
                return True
    unlinked = [review for task, review in recent if task is None]
    if not unlinked or not await _keeper_gives_cards_to_tasks(user_id, session_id):
        return False
    read_up_to = await expert_tasks_db().chat_task_watermark(session_id, user_id)
    for review in unlinked:
        if not await _read_past(session_id, review, read_up_to):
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


async def _read_past(
    session_id: str, review: PendingHumanReview, read_up_to: int
) -> bool:
    """Whether the keeper has read the chat past the card's row: no later
    run reads that row again. A card that names no call is found by its
    review id in the row; proposed again while it waits, by its newest."""
    if read_up_to <= 0:
        return False
    where: ChatMessageWhereInput = {"sessionId": session_id, "role": "tool"}
    if call_id := tool_call_id(review):
        where["toolCallId"] = call_id
    else:
        where["content"] = {"contains": review.nodeExecId}
    row = await ChatMessage.prisma().find_first(where=where, order={"sequence": "desc"})
    return row is not None and row.sequence <= read_up_to


class _ReviewCall(BaseModel):
    tool_call_id: str = ""
    subject: dict[str, Any] | None = None
    """What the card asks about: the gate writes it on every card it parks."""


def tool_call_id(review: PendingHumanReview) -> str:
    """The parked call a chat approval holds; "" when the card names none."""
    call = _review_call(review)
    return call.tool_call_id if call is not None else ""


def _may_join(review: PendingHumanReview) -> bool:
    """Whether the keeper may give the approval to a task: a card the gate
    parked, for a call or, an MCP tool's, for none."""
    call = _review_call(review)
    return call is not None and bool(call.tool_call_id or call.subject is not None)


def _review_call(review: PendingHumanReview) -> _ReviewCall | None:
    try:
        return _ReviewCall.model_validate(review.payload)
    except ValidationError:
        return None
