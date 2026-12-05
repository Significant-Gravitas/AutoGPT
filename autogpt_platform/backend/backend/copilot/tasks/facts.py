"""The saved facts level 1 decides a task's status from.

Two kinds: what this run's new rows say (``row_facts``, pure: to-do ticks,
answered approvals, files written, a sign-in asked for, a pause), and what
is stored elsewhere right now
(``gather_facts``: approvals still waiting, the open question, whether the
linked routine or follow-up is still set to run, the chat archived, and the
items of what the chat asks for Otto's task email). Row facts only cover rows
after the task's ``lastSequence``, so a run that fires twice sees nothing new
the second time.
"""

import logging
from collections.abc import Sequence
from typing import Any, Literal

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel, Field

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.rows import SIGN_IN_TYPES, ToolCall, tool_calls
from backend.copilot.tasks.signals import (
    FILE_TOOL,
    FILE_WRITTEN_TYPE,
    is_typed_by_customer,
    latest_todo,
)
from backend.copilot.tasks.start import ChatRead
from backend.copilot.tasks.words import QUESTION
from backend.copilot.turn_pause import pause_of
from backend.data.db_accessors import expert_tasks_db, experts_db
from backend.data.expert_task_asks import TaskAsks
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
    files: list[ExpertTaskFile] = Field(default_factory=list)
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
    scheduled: bool | None
    """None when the check failed: unsure, so it neither sets nor ends it."""
    status: ExpertTaskStatus
    steps: list[ExpertTaskStep]
    result: ExpertTaskResult | None
    waiting_on: str | None
    standing: str | None = None
    rows: RowFacts
    asks: TaskAsks | None = None
    """What the chat asks, as items; None when it could not be read."""

    @property
    def question_answered(self) -> bool:
        """The task waited on its question and the customer wrote back in
        the chat: an answer, whether or not the Expert asks another."""
        return (
            self.status == ExpertTaskStatus.NEEDS_YOU
            and self.waiting_on == QUESTION
            and self.rows.customer_wrote_at is not None
        )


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
    return TaskFacts(
        outcome=outcome,
        paused=paused,
        archived=read.session.archived_at is not None,
        question_open=read.question_open,
        waiting_approvals=len(approvals & waiting_review_ids),
        scheduled=await still_scheduled(task.user_id, task.expert_id, links),
        status=task.status,
        steps=task.steps,
        result=task.result,
        waiting_on=task.waiting_on,
        standing=task.standing,
        rows=row_facts(read.rows, after_sequence=task.last_sequence),
        asks=await _asks(task, read.last_sequence),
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
        files=_files(calls),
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


async def _asks(task: ExpertTask, up_to_sequence: int) -> TaskAsks | None:
    """The items of what the chat asks; None when the read fails, so level 1
    names no item rather than a wrong one."""
    try:
        return await expert_tasks_db().read_task_asks(
            task.id, task.user_id, up_to_sequence=up_to_sequence
        )
    except Exception:
        logger.warning(f"Task {task.id[:8]}: could not read what its chat asks")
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
