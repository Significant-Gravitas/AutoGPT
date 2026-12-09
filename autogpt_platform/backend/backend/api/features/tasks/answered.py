"""Answers no keeper run has read yet. An answer flips its approval cards (or
closes the chat's question) at once, but the task record changes only at the
keeper's write after the Expert's next reply. Until then the record still
waits on the person, and a view built from it alone would ask again for an
OK that was given. These read the answer from the rows already read for the
view. Pure: every input, the clock too, is passed in."""

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.tasks.words import QUESTION, approvals_line, count_in
from backend.data.expert_task_cards import call_of, holds_call
from backend.data.expert_task_models import ExpertTask, ExpertTaskLink
from backend.data.expert_task_reads import TaskChat

ANSWER_GRACE = timedelta(minutes=2)
"""How long an answer reads as the Expert's to carry on with, past the later
of the answer and the chat's last status change, once the chat is idle: a
wake that never started (the running cap, a refusal) then asks as before."""
_ANSWERED = frozenset({"APPROVED", "REJECTED"})


class TaskAnswered(BaseModel):
    """What the person answered that the task record does not say yet."""

    approved: int = 0
    declined: int = 0
    question: bool = False
    """The chat's question was answered (no approvals counted)."""
    at: datetime
    """When: the newest answer, else the chat's last change."""


def answers_in_flight(
    task: ExpertTask,
    links: Sequence[ExpertTaskLink],
    waiting: Sequence[ExpertTaskLink],
    answered_reviews: Mapping[str, PendingHumanReviewModel],
    chat: TaskChat | None,
    now: datetime,
) -> TaskAnswered | None:
    """The answer *task* carries, when its record waits on the person for
    approvals or the chat's question, nothing of it still waits (*waiting*:
    its links still on a waiting card), and the chat asks nothing now:
    approvals answered for the links' own calls, or the question closed
    since the keeper read the chat.
    Only while its chat runs, or within ``ANSWER_GRACE`` of the later of
    the newest answer and the chat's last change; None otherwise."""
    if task.status != ExpertTaskStatus.NEEDS_YOU or waiting:
        return None
    if chat is None or chat.archived or chat.question:
        return None
    if task.waiting_on == QUESTION:
        if not _changed_since_read(task, chat):
            return None
        answered, newest = TaskAnswered(question=True, at=now), None
    elif count_in(task.waiting_on, approvals_line) is not None:
        found = _answered_approvals(links, answered_reviews)
        if not found:
            return None
        newest = max(
            (r.reviewed_at for r in found if r.reviewed_at is not None), default=None
        )
        approved = sum(str(r.status) == "APPROVED" for r in found)
        answered = TaskAnswered(
            approved=approved, declined=len(found) - approved, at=now
        )
    else:
        return None
    marks = [at for at in (newest, chat.updated_at) if at is not None]
    if not chat.busy and (not marks or now - max(marks) > ANSWER_GRACE):
        return None
    return answered.model_copy(update={"at": newest or chat.updated_at or now})


def _changed_since_read(task: ExpertTask, chat: TaskChat) -> bool:
    """Whether the chat changed after the keeper last read it. A question
    closed on the chat means an answer only then: an Expert's opening
    question card never opens one, so a chat with none may simply not have
    been answered yet."""
    if chat.updated_at is None or task.last_turn_at is None:
        return True
    return chat.updated_at > task.last_turn_at


def _answered_approvals(
    links: Sequence[ExpertTaskLink],
    answered_reviews: Mapping[str, PendingHumanReviewModel],
) -> list[PendingHumanReviewModel]:
    """The answered cards of the approval links the keeper has not read an
    answer for, each card once: a card answered for another call (review
    ids repeat across parks) is not a link's answer."""
    found: dict[str, PendingHumanReviewModel] = {}
    for link in links:
        review = answered_reviews.get(link.ref_id)
        if (
            review is not None
            and link.state in (None, "waiting")
            and str(review.status) in _ANSWERED
            and holds_call(link, link.ref_id, call_of(review.payload))
        ):
            found.setdefault(link.ref_id, review)
    return list(found.values())
