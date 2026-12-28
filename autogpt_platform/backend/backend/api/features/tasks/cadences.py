"""How often a scheduled task runs, as the receipt's "Runs on its own from now
on" rows say it ("Every weekday at 9:00 AM").

A task's jobs say it: their crons, in the zone they run in. When the
scheduler cannot be read, a task set up as a routine still says how often it
runs, from the routine's own row: the crons its jobs were made from (any
spread minute already resolved), in the person's zone, the one its jobs were
made in. A follow-up has no row of its own, so it says nothing then.
"""

import asyncio
import logging
from collections.abc import Sequence

from backend.api.features.experts import experts_db
from backend.data.expert_task_models import ExpertTask, ExpertTaskLink
from backend.data.user import get_user_by_id
from backend.executor.scheduler import CopilotTurnJobInfo
from backend.util.timezone_utils import get_user_timezone_or_utc

from .views import TaskCadence

logger = logging.getLogger(__name__)

_LOG_ID_CHARS = 12

_Owner = str | None
"""Whose routine: an Expert's id, or None for the account's own (Otto's)."""


def job_cadence(jobs: Sequence[CopilotTurnJobInfo]) -> TaskCadence | None:
    """The crons a task runs on, in the zone of its jobs. A one-off has none."""
    repeating = [job for job in jobs if job.cron]
    if not repeating:
        return None
    return TaskCadence(
        crons=sorted({job.cron for job in repeating if job.cron}),
        timezone=repeating[0].timezone,
    )


async def routine_cadences(
    user_id: str,
    scheduled: Sequence[ExpertTask],
    links: dict[str, list[ExpertTaskLink]],
    organization_id: str | None = None,
) -> dict[str, TaskCadence]:
    """Each scheduled task's cadence from the switched-on routines it links
    to, by task id. Routines are read through their owner, never by an id
    from a chat row alone, in *organization_id* when given (Home's in view).
    Empty when the read fails."""
    wanted = {
        task.id: _routine_refs(task, links.get(task.id, [])) for task in scheduled
    }
    owners = list(dict.fromkeys(owner for refs in wanted.values() for owner, _ in refs))
    if not owners:
        return {}
    try:
        user, routines = await asyncio.gather(
            get_user_by_id(user_id),
            asyncio.gather(
                *(
                    experts_db.list_routines(
                        user_id, owner, organization_id=organization_id
                    )
                    for owner in owners
                )
            ),
        )
    except Exception:
        logger.warning(f"Tasks could not load routines for {user_id[:_LOG_ID_CHARS]}")
        return {}
    crons = {
        (owner, routine.id): routine.crons
        for owner, owned in zip(owners, routines)
        for routine in owned
        if routine.enabled
    }
    zone = get_user_timezone_or_utc(user.timezone)
    cadences: dict[str, TaskCadence] = {}
    for task_id, refs in wanted.items():
        runs = sorted({cron for ref in refs for cron in crons.get(ref, []) if cron})
        if runs:
            cadences[task_id] = TaskCadence(crons=runs, timezone=zone)
    return cadences


def _routine_refs(
    task: ExpertTask, links: Sequence[ExpertTaskLink]
) -> list[tuple[_Owner, str]]:
    """The routines a task links to, each with its owner: the one the link
    names (as the chat's tool result gave it), else the task's Expert."""
    refs: list[tuple[_Owner, str]] = []
    for link in links:
        if link.kind != "routine":
            continue
        owner = link.data.get("expert_id", task.expert_id)
        refs.append((owner if isinstance(owner, str) else None, link.ref_id))
    return refs
