"""The saved facts level 1 decides a task's status from.

Two kinds: what this run's new rows say (``row_facts``, pure: to-do ticks,
answered approvals, files written, a sign-in asked for, a pause), and what is
stored elsewhere right now (``gather_facts``: approvals still waiting, the open
question, whether the linked routine or follow-up is still set to run, the
chat archived). Row facts only cover rows after the task's ``lastSequence``,
so a run that fires twice sees nothing new the second time.
"""

import logging
from collections.abc import Sequence
from typing import Any, Literal

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel, Field

from backend.copilot.model import ChatMessage
from backend.copilot.tasks.signals import (
    FILE_WRITTEN_TYPE,
    SIGN_IN_TYPES,
    ToolCall,
    is_typed_by_customer,
    latest_todo,
    tool_calls,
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


class HeldAnswer(BaseModel):
    """One answered approval whose result reached the chat."""

    review_id: str
    tool_call_id: str
    tool_name: str = ""
    outcome: str
    """approved | rejected | expired | closed | unknown"""
    succeeded: bool | None = None
    """Whether an approved call worked; None on rows written before it existed."""


class RowFacts(BaseModel):
    """What the rows new to this run say about a task."""

    fresh: bool = False
    """Any row after the task's reading point; with none, nothing happened."""
    latest_todo: list[ExpertTaskStep] | None = None
    held: list[HeldAnswer] = Field(default_factory=list)
    files: list[ExpertTaskFile] = Field(default_factory=list)
    sign_in_needed: bool = False
    pause: str | None = None
    """The pause marker's words, when the turn paused."""


class TaskFacts(BaseModel):
    """Everything level 1 reads for one task."""

    outcome: TurnOutcome
    paused: bool
    archived: bool
    question_open: bool
    waiting_approvals: int
    scheduled: bool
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
    return TaskFacts(
        outcome=outcome,
        paused=paused,
        archived=read.session.archived_at is not None,
        question_open=read.question_open,
        waiting_approvals=len(approvals & waiting_review_ids),
        scheduled=await still_scheduled(task.user_id, links),
        status=task.status,
        steps=task.steps,
        result=task.result,
        waiting_on=task.waiting_on,
        standing=task.standing,
        rows=row_facts(read.rows, after_sequence=task.last_sequence),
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
        pause=pauses[-1].summary if pauses else None,
    )


async def still_scheduled(user_id: str, links: Sequence[ExpertTaskLink]) -> bool:
    """Whether a linked routine is switched on or a linked follow-up is still
    to run. A check that fails says yes: a task is never closed by a guess."""
    routines = [link.ref_id for link in links if link.kind == "routine"]
    followups = {link.ref_id for link in links if link.kind == "followup"}
    try:
        for routine_id in routines:
            routine = await experts_db().get_routine(routine_id)
            if routine is not None and routine.enabled:
                return True
        if not followups:
            return False
        jobs = await get_scheduler_client().get_execution_schedules(
            user_id=user_id, kind="copilot_turn"
        )
        return any(job.id in followups for job in jobs)
    except Exception:
        logger.warning("Could not tell whether a task is still scheduled; yes")
        return True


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
    )


def _files(calls: Sequence[ToolCall]) -> list[ExpertTaskFile]:
    files: dict[str, ExpertTaskFile] = {}
    for call in calls:
        result = call.result or {}
        file_id = result.get("file_id")
        if call.result_type == FILE_WRITTEN_TYPE and isinstance(file_id, str):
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
