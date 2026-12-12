"""Answers no keeper run has read yet. An answer flips its approval cards (or
closes the chat's question) at once, but the task record changes only at the
keeper's write after the Expert's next reply. Until then the record still
waits on the person, and a view built from it alone would ask again for an
OK that was given. These read the answer from the rows already read for the
view: the answered cards, and once the answer's turn has spent a card to run
its call, the rows the gate wrote into the chat for it. Pure: every input,
the clock too, is passed in."""

from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.tasks.words import QUESTION, approvals_line, count_in
from backend.data.expert_task_cards import call_of, holds_call
from backend.data.expert_task_models import ExpertTask, ExpertTaskLink
from backend.data.expert_task_reads import GateAnswerRow, TaskChat

ANSWER_GRACE = timedelta(minutes=2)
"""How long an answer reads as the Expert's to carry on with, past the later
of the answer and the chat's last status change, once the chat is idle: a
wake that never started (the running cap, a refusal) then asks as before."""
_ANSWERED = frozenset({"APPROVED", "REJECTED"})
# How a held call's result row says it ended after the person's answer: ran
# (or may have) on an approval, or declined. An approval that lapsed or a card
# that closed is no answer the Expert carries on with.
_RESULT_APPROVED = frozenset({"approved", "unknown"})
_RESULT_DECLINED = frozenset({"rejected"})


class TaskAnswered(BaseModel):
    """What the person answered that the task record does not say yet."""

    approved: int = 0
    declined: int = 0
    question: bool = False
    """The chat's question was answered (no approvals counted). With no
    question and nothing counted, approvals were answered and the turn the
    answer started runs them: their results are not in the chat yet."""
    at: datetime
    """When: the newest answer, else the chat's last change."""


def answers_in_flight(
    task: ExpertTask,
    links: Sequence[ExpertTaskLink],
    waiting: Sequence[ExpertTaskLink],
    answered_reviews: Mapping[str, PendingHumanReviewModel],
    chat: TaskChat | None,
    now: datetime,
    gate_rows: Sequence[GateAnswerRow] = (),
) -> TaskAnswered | None:
    """The answer *task* carries, when its record waits on the person for
    approvals or the chat's question, nothing of it still waits (*waiting*:
    its links still on a waiting card), and the chat asks nothing now:
    approvals answered for the links' own calls, or the question closed
    since the keeper read the chat. An approval's card is spent when the
    answer's turn runs its call; from then *gate_rows* (the chat's rows the
    gate wrote for answers) after the keeper's read point (``read_point``)
    say it was answered: the call's result row, and before that the wake
    that started the turn.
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
        after = read_point(task)
        since_read = [row for row in gate_rows if row.sequence > after]
        found = _answered_approvals(links, answered_reviews, since_read)
        if found:
            newest = max((at for _, at in found if at is not None), default=None)
            approved = sum(yes for yes, _ in found)
            answered = TaskAnswered(
                approved=approved, declined=len(found) - approved, at=now
            )
        else:
            # The turn the answer started spent the card and runs its call;
            # the call's result row comes when it is done.
            wakes = [row.created_at for row in since_read if row.review_id is None]
            if not wakes or not _open_approvals(links):
                return None
            answered, newest = TaskAnswered(at=now), max(wakes)
    else:
        return None
    marks = [at for at in (newest, chat.updated_at) if at is not None]
    if not chat.busy and (not marks or now - max(marks) > ANSWER_GRACE):
        return None
    return answered.model_copy(update={"at": newest or chat.updated_at or now})


def read_point(task: ExpertTask) -> int:
    """The last row of its chat the keeper has read for *task*
    (``last_sequence``): rows after it are news to the record, however late
    the write that follows the read lands. -1 while the keeper has read none
    for it (a new task's 0): then every row is."""
    return task.last_sequence if task.last_sequence > 0 else -1


def _changed_since_read(task: ExpertTask, chat: TaskChat) -> bool:
    """Whether the chat changed after the keeper last read it. A question
    closed on the chat means an answer only then: an Expert's opening
    question card never opens one, so a chat with none may simply not have
    been answered yet."""
    if chat.updated_at is None or task.last_turn_at is None:
        return True
    return chat.updated_at > task.last_turn_at


def _open_approvals(links: Sequence[ExpertTaskLink]) -> list[ExpertTaskLink]:
    """The approval links the keeper has not read an answer for."""
    return [
        link
        for link in links
        if link.kind == "approval" and link.state in (None, "waiting")
    ]


def _answered_approvals(
    links: Sequence[ExpertTaskLink],
    answered_reviews: Mapping[str, PendingHumanReviewModel],
    gate_rows: Sequence[GateAnswerRow],
) -> list[tuple[bool, datetime | None]]:
    """Whether each approval link the keeper has not read an answer for was
    approved, and when, each card once: from its answered card while it
    stands, else from its call's result row once the card was spent. An
    answer for another call (review ids repeat across parks) is not a
    link's answer."""
    found: dict[str, tuple[bool, datetime | None]] = {}
    for link in _open_approvals(links):
        answer = _card_answer(link, answered_reviews.get(link.ref_id))
        if answer is None:
            answer = _result_answer(link, gate_rows)
        if answer is not None:
            found.setdefault(link.ref_id, answer)
    return list(found.values())


def _card_answer(
    link: ExpertTaskLink, review: PendingHumanReviewModel | None
) -> tuple[bool, datetime | None] | None:
    if (
        review is None
        or str(review.status) not in _ANSWERED
        or not holds_call(link, link.ref_id, call_of(review.payload))
    ):
        return None
    return str(review.status) == "APPROVED", review.reviewed_at


def _result_answer(
    link: ExpertTaskLink, gate_rows: Sequence[GateAnswerRow]
) -> tuple[bool, datetime | None] | None:
    for row in reversed(gate_rows):
        if (
            row.review_id is not None
            and holds_call(link, row.review_id, row.tool_call_id)
            and row.outcome in _RESULT_APPROVED | _RESULT_DECLINED
        ):
            return row.outcome in _RESULT_APPROVED, row.created_at
    return None
