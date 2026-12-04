"""The saved facts level 1 decides a task's status from.

Two kinds: what this run's new rows say (``row_facts``, pure: to-do ticks,
answered approvals, cards parked, files written, a question or a sign-in
asked for, a pause), and what is stored elsewhere right now
(``gather_facts``: approvals still waiting, the open question, whether the
linked routine or follow-up is still set to run, the chat archived). Row
facts only cover rows after the task's ``lastSequence``, so a run that fires
twice sees nothing new the second time.
"""

import logging
from collections.abc import Sequence
from typing import Any, Literal

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel, Field

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.rows import SIGN_IN_TYPES, ToolCall, tool_calls
from backend.copilot.tasks.signals import (
    APPROVAL_TYPE,
    FILE_TOOL,
    FILE_WRITTEN_TYPE,
    QUESTION_TYPES,
    is_typed_by_customer,
    latest_todo,
)
from backend.copilot.tasks.start import ChatRead
from backend.copilot.turn_pause import pause_of
from backend.data.db_accessors import expert_tasks_db, experts_db
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskFile,
    ExpertTaskLink,
    ExpertTaskResult,
    ExpertTaskStep,
)
from backend.util.clients import get_scheduler_client

logger = logging.getLogger(__name__)

TurnOutcome = Literal["completed", "failed", "cancelled"]

# The user-row metadata key an answered approval's result carries (gate/held.py).
_HELD_KEY = "held_call"
# Where a message another session sent came from (``sent_from_metadata``).
_SENT_FROM_KEY = "from_session_id"


class HeldAnswer(BaseModel):
    """One answered approval whose result reached the chat."""

    review_id: str
    tool_call_id: str
    tool_name: str = ""
    outcome: str
    """approved | rejected | expired | closed | unknown"""
    succeeded: bool | None = None
    """Whether an approved call worked; None on rows written before it existed."""
    sequence: int = 0
    """The result row's place in the chat."""


class RowFacts(BaseModel):
    """What the rows new to this run say about a task."""

    fresh: bool = False
    """Any row after the task's reading point; with none, nothing happened."""
    latest_todo: list[ExpertTaskStep] | None = None
    held: list[HeldAnswer] = Field(default_factory=list)
    parked: list[str] = Field(default_factory=list)
    """Review ids of the approval cards parked in these rows."""
    files: list[ExpertTaskFile] = Field(default_factory=list)
    question_asked: bool = False
    """A question asked anew in these rows (see ``_question_asked``)."""
    sign_in_needed: bool = False
    customer_wrote_at: int | None = None
    """The sequence of the newest row the customer typed, if any."""
    pause: str | None = None
    """The pause marker's words, when the turn paused."""


class TaskFacts(BaseModel):
    """Everything level 1 reads for one task."""

    outcome: TurnOutcome
    paused: bool
    archived: bool
    question_open: bool
    waiting_approvals: int
    new_approvals: int = 0
    """Of the waiting approvals, those parked in this run's rows."""
    waiting_review_ids: list[str] = Field(default_factory=list)
    """The waiting approvals' review ids, which an ask about them is saved
    with."""
    scheduled: bool | None
    """None when the check failed: unsure, so it neither sets nor ends it."""
    status: ExpertTaskStatus
    steps: list[ExpertTaskStep]
    result: ExpertTaskResult | None
    waiting_on: str | None
    standing: str | None = None
    rows: RowFacts


async def gather_facts(
    read: ChatRead,
    task: ExpertTask,
    *,
    outcome: TurnOutcome,
    paused: bool,
    waiting_review_ids: set[str],
) -> TaskFacts:
    """The facts for *task*, from *read* and what is stored now.
    *waiting_review_ids* are the chat's approval cards still waiting."""
    links = await expert_tasks_db().list_task_links(task.id, task.user_id)
    approvals = {link.ref_id for link in links if link.kind == "approval"}
    waiting = approvals & waiting_review_ids
    rows = row_facts(read.rows, after_sequence=task.last_sequence)
    return TaskFacts(
        outcome=outcome,
        paused=paused,
        archived=read.session.archived_at is not None,
        question_open=read.question_open,
        waiting_approvals=len(waiting),
        new_approvals=len(waiting.intersection(rows.parked)),
        waiting_review_ids=sorted(waiting),
        scheduled=await still_scheduled(task.user_id, task.expert_id, links),
        status=task.status,
        steps=task.steps,
        result=task.result,
        waiting_on=task.waiting_on,
        standing=task.standing,
        rows=rows,
    )


def row_facts(rows: Sequence[ChatMessage], *, after_sequence: int) -> RowFacts:
    new = [row for row in rows if (row.sequence or 0) > after_sequence]
    if not new:
        return RowFacts()
    calls = tool_calls(new)
    pauses = [pause for row in new if (pause := pause_of(row)) is not None]
    return RowFacts(
        fresh=True,
        latest_todo=latest_todo(calls),
        held=[answer for row in new if (answer := _held_answer(row)) is not None],
        parked=_parked(calls),
        files=_files(calls),
        question_asked=_question_asked(new, calls),
        sign_in_needed=_sign_in_needed(new, calls),
        customer_wrote_at=max(
            (row.sequence or 0 for row in new if is_typed_by_customer(row)),
            default=None,
        ),
        pause=pauses[-1].summary if pauses else None,
    )


async def still_scheduled(
    user_id: str, expert_id: str | None, links: Sequence[ExpertTaskLink]
) -> bool | None:
    """Whether a linked routine is switched on or a linked follow-up is still
    to run, for the task of *user_id* and *expert_id*. None when the check
    fails: unsure, so the task is neither scheduled nor finished on a guess."""
    routines = [link for link in links if link.kind == "routine"]
    followups = {link.ref_id for link in links if link.kind == "followup"}
    try:
        if routines and await _routine_on(user_id, expert_id, routines):
            return True
        if not followups:
            return False
        jobs = await get_scheduler_client().get_execution_schedules(
            user_id=user_id, kind="copilot_turn"
        )
        return any(job.id in followups for job in jobs)
    except Exception:
        logger.warning("Could not tell whether a task is still scheduled")
        return None


def _held_answer(row: ChatMessage) -> HeldAnswer | None:
    if row.role != "user" or not row.metadata:
        return None
    held: Any = row.metadata.get(_HELD_KEY)
    if not isinstance(held, dict) or not isinstance(held.get("outcome"), str):
        return None
    succeeded = held.get("succeeded")
    return HeldAnswer(
        review_id=str(held.get("review_id") or ""),
        tool_call_id=str(held.get("tool_call_id") or ""),
        tool_name=str(held.get("tool_name") or ""),
        outcome=held["outcome"],
        succeeded=succeeded if isinstance(succeeded, bool) else None,
        sequence=row.sequence or 0,
    )


def _parked(calls: Sequence[ToolCall]) -> list[str]:
    return [
        review_id
        for call in calls
        if call.result_type == APPROVAL_TYPE
        and isinstance(review_id := (call.result or {}).get("review_id"), str)
        and review_id
    ]


def _files(calls: Sequence[ToolCall]) -> list[ExpertTaskFile]:
    files: dict[str, ExpertTaskFile] = {}
    for call in calls:
        result = call.result or {}
        file_id = result.get("file_id")
        if call.answered(FILE_TOOL, FILE_WRITTEN_TYPE) and isinstance(file_id, str):
            files[file_id] = ExpertTaskFile(
                id=file_id, name=str(result.get("name") or file_id)
            )
    return list(files.values())


def _question_asked(rows: Sequence[ChatMessage], calls: Sequence[ToolCall]) -> bool:
    """A question (or a credential request, which leaves one open) asked in
    rows the person wrote in, so the one before was answered. Asked again in
    a turn they did not start (a schedule, a subtask's follow-up, another
    session's message), it is the same ask: the open question is cleared on
    any user-role turn."""
    asked = any(
        call.result_type in QUESTION_TYPES and call.went_through for call in calls
    )
    return asked and any(_written_by_person(row) for row in rows)


def _written_by_person(row: ChatMessage) -> bool:
    """A row the person wrote here: typed, and not a message another session
    sent (``is_typed_by_customer`` takes that one, so a handed-over chat's
    task starts from it)."""
    return is_typed_by_customer(row) and not (row.metadata or {}).get(_SENT_FROM_KEY)


def _sign_in_needed(rows: Sequence[ChatMessage], calls: Sequence[ToolCall]) -> bool:
    """A sign-in was asked for and the customer has not written since."""
    asked = [call.sequence for call in calls if call.result_type in SIGN_IN_TYPES]
    if not asked:
        return False
    return not any(
        (row.sequence or 0) > max(asked) and is_typed_by_customer(row) for row in rows
    )


async def _routine_on(
    user_id: str, expert_id: str | None, links: Sequence[ExpertTaskLink]
) -> bool:
    """Whether a linked routine is switched on, read through the user's own
    routines: the id came from a chat row, so it is never read by id alone."""
    by_owner: dict[str | None, set[str]] = {}
    for link in links:
        owner = link.data.get("expert_id", expert_id)
        by_owner.setdefault(owner if isinstance(owner, str) else None, set()).add(
            link.ref_id
        )
    for owner, routine_ids in by_owner.items():
        owned = await experts_db().list_routines(user_id, owner)
        if any(r.enabled and r.id in routine_ids for r in owned):
            return True
    return False
