import asyncio
import logging
from typing import TYPE_CHECKING, Union

from backend.data import schedule_versions
from backend.data.db_accessors import experts_db, schedule_versions_db
from backend.data.schedule_versions import ScheduledWorkflow

if TYPE_CHECKING:
    # Only for its types: processes that run no schedules read the Library too, and
    # mustn't load the executor for it.
    from backend.executor.scheduler_models import (
        CopilotTurnJobInfo,
        GraphExecutionJobInfo,
    )

logger = logging.getLogger(__name__)

Job = Union["GraphExecutionJobInfo", "CopilotTurnJobInfo"]


async def hidden_expert_ids(jobs: list[Job], user_id: str) -> set[str]:
    """Experts whose paused schedules must not be reachable.

    A schedule with no next run belonging to an expert the user no longer has
    is one ``detach_expert_triggers`` paused so re-hire can restore it. Deleting
    or resuming it from outside that flow loses the cadence permanently, so both
    the REST listing and the copilot tools have to hide the same rows — one
    batched query, because a request that previously did no expert work at all
    must not grow a lookup per archived expert.
    """
    paused = {j.expert_id for j in jobs if j.expert_id and not j.next_run_time}
    if not paused:
        return set()
    # The copilot schedule tools call this from the copilot executor, which
    # has no Prisma connection of its own.
    return paused - await experts_db().active_expert_ids(user_id, paused)


async def visible_graph_schedules(
    schedules: list["GraphExecutionJobInfo"], user_id: str
) -> list["GraphExecutionJobInfo"]:
    hidden = await hidden_expert_ids(list(schedules), user_id)
    return await as_they_run([s for s in schedules if is_visible_schedule(s, hidden)])


async def as_they_run(
    schedules: list["GraphExecutionJobInfo"],
) -> list["GraphExecutionJobInfo"]:
    """*schedules*, each naming the version it runs now: where a share with its team
    decides, that isn't the one it was made on. As they are stored while that can't be
    asked."""
    # A share is an organization's: one saved before organizations has none.
    asked = [schedule for schedule in schedules if schedule.organization_id]
    if not asked:
        return schedules
    try:
        async with asyncio.timeout(schedule_versions.ASK_TIMEOUT_SECONDS):
            versions = await schedule_versions_db().versions_to_run(
                [
                    ScheduledWorkflow(
                        user_id=schedule.user_id,
                        graph_id=schedule.graph_id,
                        graph_version=schedule.graph_version,
                        organization_id=schedule.organization_id,
                        team_id=schedule.team_id,
                    )
                    for schedule in asked
                ]
            )
        version_of = dict(zip([each.id for each in asked], versions, strict=True))
    except Exception:
        logger.warning(
            "Could not ask which versions the schedules run now", exc_info=True
        )
        return schedules
    return [
        schedule.model_copy(
            update={
                "graph_version": version_of.get(schedule.id, schedule.graph_version)
            }
        )
        for schedule in schedules
    ]


def is_visible_schedule(job: Job, hidden: set[str]) -> bool:
    """The one rule both readers apply, so neither can list what the other hides."""
    return bool(job.next_run_time) or job.expert_id not in hidden
