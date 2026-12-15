"""One keeper write of a task, and what a second try after a lost write may
keep.

The write is level 1's change (``level1.task_changes``) with what levels 2
and 3 add (``LevelsResult.amend``), version-checked. A write that fails with
the levels' part is made again with level 1's part alone, so nothing they
add can cost level 1's write. After a lost write, the levels' first answer
is kept only when level 1 decides the same and the task changed in nothing
the levels read but what a tick during the reply writes; ``keeper.py`` asks
no level again either way.
"""

import logging
from datetime import UTC, datetime

from pydantic import BaseModel

from backend.copilot.tasks.facts import TaskFacts
from backend.copilot.tasks.level1 import link_states, task_changes
from backend.copilot.tasks.level1_models import Level1Decision
from backend.copilot.tasks.levels import LevelsResult
from backend.copilot.tasks.start import ChatRead
from backend.data.db_accessors import expert_tasks_db
from backend.data.expert_task_models import ExpertTask

logger = logging.getLogger(__name__)

# The task's fields levels 2 and 3 read: a lost write to a task whose other
# writer changed none of them keeps the levels' first answer.
_READ_BY_LEVELS = {
    "title",
    "status",
    "steps",
    "standing",
    "waiting_on",
    "result",
    "origin",
    "last_sequence",
    "last_turn_at",
    "next_step",
}
# What a tick during the reply (``early.py``) writes, and no other writer
# changes alone: the steps and their plain standing line. On a retry whose
# level 1 decides the same, the levels would read the same decided steps;
# only the standing line in their packet is older, as it was before the tick.
_TICKED = {"steps", "standing"}


class Attempt(BaseModel):
    """One try at a task's write: the task as read, level 1's decision and
    what the levels made of it."""

    task: ExpertTask
    level1: Level1Decision
    levels: LevelsResult

    def still_holds(self, level1: Level1Decision, task: ExpertTask) -> bool:
        """Whether the levels' answer fits a retry on *task* re-read: level 1
        decides the same and nothing the levels read has changed but what a
        tick writes."""
        read = _READ_BY_LEVELS - _TICKED
        return self.level1 == level1 and self.task.model_dump(
            include=read
        ) == task.model_dump(include=read)


async def write_attempt(
    turn_id: str, read: ChatRead, facts: TaskFacts, attempt: Attempt
) -> ExpertTask | None:
    """*attempt* written; None when another writer got there first. A write
    that fails with the levels' part is made again with level 1's alone, so
    nothing they added can cost level 1's write."""
    task = attempt.task
    alone = LevelsResult(decision=attempt.level1)
    try:
        return await _write_levels(turn_id, read, task, facts, attempt.levels)
    except Exception:
        if attempt.levels == alone:
            raise
        logger.exception(f"Task {task.id[:8]}: the levels' write failed; level 1's")
    return await _write_levels(turn_id, read, task, facts, alone)


async def set_link_states(task: ExpertTask, decision: Level1Decision) -> None:
    """The approval links' new states, from the answers *decision* read."""
    db = expert_tasks_db()
    for link in link_states(decision):
        await db.update_task_link_state(
            task.id,
            task.user_id,
            kind="approval",
            ref_id=link.review_id,
            tool_call_id=link.tool_call_id,
            state=link.state,
            answered_at=link.sequence,
        )


async def _write_levels(
    turn_id: str,
    read: ChatRead,
    task: ExpertTask,
    facts: TaskFacts,
    levels: LevelsResult,
) -> ExpertTask | None:
    changes, events = task_changes(
        facts,
        levels.decision,
        turn_id=turn_id,
        last_sequence=max(read.last_sequence, task.last_sequence),
        now=datetime.now(UTC),
    )
    changes, events = levels.amend(changes, events)
    return await expert_tasks_db().update_expert_task(
        task.id,
        task.user_id,
        expected_version=task.version,
        changes=changes,
        events=events,
    )
