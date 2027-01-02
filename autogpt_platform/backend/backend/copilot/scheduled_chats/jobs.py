"""Pausing and resuming a scheduled chat's jobs, all of them or none
(SECRT-2879).

A chat that reads as paused must not fire, and one that reads as running must
not be stuck: a routine with two fire times that paused only one would be
both. So a pause or a resume that fails partway puts back what it changed.

A routine of a team's expert has no jobs. Its row is what fires, so pausing it
switches it off there, for whoever is responsible to switch on again. It stands in the
lists here as `team_routine_key`.
"""

import logging
from datetime import UTC, datetime
from typing import Any, Awaitable, Callable

from prisma.models import ExpertRoutine
from prisma.types import ExpertRoutineUpdateManyMutationInput, ExpertRoutineWhereInput

from backend.data.expert_access import manages_team_experts
from backend.util.clients import get_scheduler_client
from backend.util.cron import next_run
from backend.util.exceptions import NotFoundError

logger = logging.getLogger(__name__)

_TEAM_ROUTINE = "team-routine:"


def team_routine_key(routine_id: str) -> str:
    return f"{_TEAM_ROUTINE}{routine_id}"


def _team_routine(schedule_ids: list[str]) -> str | None:
    keys = [key for key in schedule_ids if key.startswith(_TEAM_ROUTINE)]
    return keys[0].removeprefix(_TEAM_ROUTINE) if keys else None


async def _switch_team_routine(user_id: str, routine_id: str, *, on: bool) -> bool:
    """Whether this call switched it. Not once somebody else is responsible, or has
    switched it off, which leaves nobody responsible."""
    where: ExpertRoutineWhereInput = {
        "id": routine_id,
        "responsibleUserId": user_id,
        "firedAt": None,
    }
    data: ExpertRoutineUpdateManyMutationInput = {"enabledAt": None, "nextRunAt": None}
    if on:
        where["enabledAt"] = None
        row = await ExpertRoutine.prisma().find_first(where=where)
        if row is None:
            return False
        now = datetime.now(UTC)
        time = next_run(row.crons, row.runAt, row.timezone or "UTC", after=now)
        data = {"enabledAt": now, "nextRunAt": time or now}
    else:
        where["NOT"] = [{"enabledAt": None}]
    return await ExpertRoutine.prisma().update_many(where=where, data=data) > 0


async def may_resume(user_id: str, schedule_ids: list[str]) -> bool:
    """Whether what was paused is still *user_id*'s to resume. A routine of a team's
    expert is while they manage the team's experts, as for switching it on."""
    routine_id = _team_routine(schedule_ids)
    if routine_id is None:
        return True
    row = await ExpertRoutine.prisma().find_unique(
        where={"id": routine_id}, include={"Expert": True}
    )
    expert = row.Expert if row else None
    if expert is None or expert.organizationId is None or expert.teamId is None:
        return False
    return await manages_team_experts(user_id, expert.organizationId, expert.teamId)


async def pause_jobs(user_id: str, schedule_ids: list[str]) -> list[str] | None:
    """Pause every job that is due to fire. Returns the jobs this call paused,
    the only ones a resume may restart: a job its owner paused, or one deleted
    since, is left as it is. None when the scheduler refused partway, after
    resuming what this call had paused, and the job it failed on if that one
    was running: a pause whose answer was lost may still have landed."""
    if not schedule_ids:
        return []
    if routine_id := _team_routine(schedule_ids):
        switched = await _switch_team_routine(user_id, routine_id, on=False)
        return schedule_ids if switched else []
    scheduler = get_scheduler_client()
    try:
        running = {
            job.id
            for job in await scheduler.get_execution_schedules(
                user_id=user_id, kind="copilot_turn"
            )
        }
    except Exception:
        logger.warning("Could not read the scheduled chat jobs", exc_info=True)
        return None
    paused: list[str] = []
    for schedule_id in schedule_ids:
        try:
            # False: already paused by its owner, and not ours to restart.
            if await scheduler.pause_schedule(schedule_id, user_id=user_id):
                paused.append(schedule_id)
        except NotFoundError:
            continue
        except Exception:
            logger.warning(
                "Could not pause scheduled chat job %s", schedule_id, exc_info=True
            )
            # Resuming one whose pause never landed changes nothing; one its
            # owner had paused was not running, and stays as it is.
            uncertain = [schedule_id] if schedule_id in running else []
            await unpause(user_id, paused + uncertain)
            return None
    return paused


async def unpause(user_id: str, schedule_ids: list[str]) -> None:
    """Resume jobs that ``pause_jobs`` paused, best effort."""
    if routine_id := _team_routine(schedule_ids):
        await _switch_team_routine(user_id, routine_id, on=True)
        return
    await _put_back(get_scheduler_client().resume_schedule, user_id, schedule_ids)


async def resume_jobs(user_id: str, schedule_ids: list[str]) -> list[str]:
    """Resume every job, or raise with the ones this call resumed paused
    again, the one it failed on included: a resume whose answer was lost may
    have landed. A job deleted since the pause has nothing to resume. Returns
    the jobs this call resumed."""
    if routine_id := _team_routine(schedule_ids):
        switched = await _switch_team_routine(user_id, routine_id, on=True)
        return [team_routine_key(routine_id)] if switched else []
    scheduler = get_scheduler_client()
    resumed: list[str] = []
    for schedule_id in schedule_ids:
        try:
            if await scheduler.resume_schedule(schedule_id, user_id=user_id):
                resumed.append(schedule_id)
        except NotFoundError:
            continue
        except Exception:
            # Pausing one whose resume never landed changes nothing: it is
            # still paused.
            await pause_again(user_id, [*resumed, schedule_id])
            raise
    return resumed


async def pause_again(user_id: str, schedule_ids: list[str]) -> None:
    """Pause jobs that ``resume_jobs`` resumed, best effort."""
    if routine_id := _team_routine(schedule_ids):
        await _switch_team_routine(user_id, routine_id, on=False)
        return
    await _put_back(get_scheduler_client().pause_schedule, user_id, schedule_ids)


async def jobs_paused(user_id: str, schedule_ids: list[str]) -> bool:
    """Whether none of these jobs is due to fire. Paused jobs are left out of
    the scheduler's list. Unknown counts as paused."""
    if routine_id := _team_routine(schedule_ids):
        return not await ExpertRoutine.prisma().count(
            where={"id": routine_id, "NOT": [{"enabledAt": None}], "firedAt": None}
        )
    try:
        active = await get_scheduler_client().get_execution_schedules(
            user_id=user_id, kind="copilot_turn"
        )
    except Exception:
        logger.warning("Could not read the scheduled chat jobs", exc_info=True)
        return True
    return not {job.id for job in active} & set(schedule_ids)


async def _put_back(
    undo: Callable[..., Awaitable[Any]], user_id: str, schedule_ids: list[str]
) -> None:
    for schedule_id in schedule_ids:
        try:
            await undo(schedule_id, user_id=user_id)
        except Exception:
            logger.warning(
                "Could not put scheduled chat job %s back", schedule_id, exc_info=True
            )
