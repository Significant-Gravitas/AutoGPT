"""A scheduled run that delivered: one ``delivered`` event on the task it ran
for, which Home counts weeks in a row from (``api/features/tasks/
deliveries.py``).

The task is the one tied to the routine or follow-up that fired the run (its
``routine`` or ``followup`` link), not the chat the run lands in: a routine
lands in its own thread by default, or a fresh chat each time, and only a
pinned one lands in the task's chat. The run delivered when its turn
completed and, once the keeper has kept that chat, the task still repeats:
one the run left waiting on the person (an approval it parked in the task's
chat) has not delivered yet. A run kept twice logs once. Called by the keeper
only, so only with tasks on; it never raises.
"""

import logging

from prisma.enums import ExpertTaskStatus

from backend.data.db_accessors import expert_tasks_db
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
)

logger = logging.getLogger(__name__)

# A run's own event is among the task's newest, even after the keeper's
# write in the same run.
_RECENT_EVENTS = 20


async def log_delivered(
    user_id: str, turn_id: str, *, routine_id: str | None, schedule_id: str | None
) -> None:
    """Log that the run *turn_id* of the routine *routine_id*, else of the
    follow-up *schedule_id*, delivered, on the task tied to it while it
    repeats. Never raises."""
    try:
        task = await _repeat_task(user_id, routine_id, schedule_id)
        if task is None or await _logged(task, turn_id):
            return
        await _write(task, turn_id)
    except Exception:
        logger.exception(f"A delivered run was not logged (turn {turn_id[:8]})")


async def _repeat_task(
    user_id: str, routine_id: str | None, schedule_id: str | None
) -> ExpertTask | None:
    db = expert_tasks_db()
    task = None
    if routine_id:
        task = await db.find_task_by_link(user_id, "routine", routine_id)
    elif schedule_id:
        task = await db.find_task_by_link(user_id, "followup", schedule_id)
    return task if task is not None and _repeats(task) else None


async def _logged(task: ExpertTask, turn_id: str) -> bool:
    events = await expert_tasks_db().list_task_events(
        task.id, task.user_id, limit=_RECENT_EVENTS
    )
    return any(
        event.kind == "delivered" and event.turn_id == turn_id for event in events
    )


async def _write(task: ExpertTask, turn_id: str) -> None:
    """The event, version-checked; on a lost write, once more on the fresh
    record while it still repeats."""
    db = expert_tasks_db()
    for _ in range(2):
        written = await db.update_expert_task(
            task.id,
            task.user_id,
            expected_version=task.version,
            changes=ExpertTaskChanges(),
            events=[ExpertTaskEventDraft(kind="delivered", turn_id=turn_id)],
        )
        if written is not None:
            return
        fresher = await db.get_expert_task(task.id, task.user_id)
        if fresher is None or not _repeats(fresher):
            return
        task = fresher
    logger.info(f"Task {task.id[:8]}: its delivered run lost its write twice")


def _repeats(task: ExpertTask) -> bool:
    return task.status == ExpertTaskStatus.SCHEDULED
