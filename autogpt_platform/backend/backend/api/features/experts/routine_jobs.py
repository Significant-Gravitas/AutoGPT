"""The scheduler side of a routine: its jobs, and what a firing turn writes back.

Split from ``routines``, which owns the record and what its owner does to it.
Everything here is the other half — one APScheduler job per fire time, the
Jenkins-style ``H`` minute resolved before anything reaches a trigger, and the
handful of writes a running job makes to the row behind it (the thread it
minted, the one-shot it spent, the job it lost).
"""

import hashlib
import logging
from datetime import datetime, timezone
from typing import Literal, cast

import prisma
import prisma.models
import prisma.types
from pydantic import ValidationError

from backend.api.features.experts.routine_scope import (
    personal_routine_scope,
    saved_personal_org,
)
from backend.api.utils.validation_errors import loggable_validation_errors
from backend.copilot.permissions import CopilotPermissions
from backend.util.clients import get_scheduler_client, read_schedules
from backend.util.exceptions import RoutineChangingError, RoutineUnreadableLimitsError

logger = logging.getLogger(__name__)

# Jenkins's spelling for "some minute inside this hour, consistently" —
# a thing plain cron has no syntax for. Resolved to a real minute at
# install time by ``spread_cron``; never persisted or handed to APScheduler.
_SPREAD_MINUTE = "H"


async def pause_routines_for_archive(user_id: str, expert_id: str) -> None:
    """Stop an archived expert's routines from waking the scheduler forever.

    The fire path already refuses an archived expert, but a recurring job that
    is merely refused keeps its next run time, so it re-arms on every tick and
    stays listed as a scheduled chat for an expert the owner has let go.

    Only routines this call actually pauses are marked, so reviving restores
    exactly them — one the owner had switched off themselves must not come
    back running.
    """
    scheduler = get_scheduler_client()
    for row in await _enabled_routines(expert_id):
        paused_any = False
        for schedule_id in row.scheduleIds:
            try:
                paused_any |= await scheduler.pause_schedule(
                    schedule_id, user_id=user_id
                )
            except Exception as e:
                logger.warning(
                    f"Failed to pause routine schedule #{schedule_id} while "
                    f"detaching expert #{expert_id}: {type(e).__name__}: {e}"
                )
        if paused_any:
            await prisma.models.ExpertRoutine.prisma().update(
                where={"id": row.id}, data={"pausedByExpertArchive": True}
            )


async def resume_routines_after_revive(user_id: str, expert_id: str) -> None:
    """Reverse of ``pause_routines_for_archive``, for re-hire.

    Scoped to rows archiving paused. APScheduler recomputes the next fire from
    the trigger, so a long-archived expert picks up at her next cadence instead
    of replaying every run she missed.
    """
    scheduler = get_scheduler_client()
    rows = await prisma.models.ExpertRoutine.prisma().find_many(
        where={"expertId": expert_id, "pausedByExpertArchive": True}
    )
    for row in rows:
        resumed_all = True
        for schedule_id in row.scheduleIds:
            try:
                await scheduler.resume_schedule(schedule_id, user_id=user_id)
            except Exception as e:
                resumed_all = False
                logger.warning(
                    f"Failed to resume routine schedule #{schedule_id} while "
                    f"reviving expert #{expert_id}: {type(e).__name__}: {e}"
                )
        if not resumed_all:
            # The marker is the only record that archiving is what stopped
            # these. Clearing it after a failed resume strands the schedule
            # paused with nothing left to say it should not be — and the next
            # re-hire, which is the natural retry, would skip the row.
            continue
        await prisma.models.ExpertRoutine.prisma().update(
            where={"id": row.id}, data={"pausedByExpertArchive": False}
        )


async def record_routine_thread(routine_id: str, session_id: str) -> None:
    """Remember the thread a THREAD routine minted on its first fire.

    Guarded so the first fire to get there wins: two ticks racing must not
    leave the routine pointing at a thread the other one is writing to.
    """
    await prisma.models.ExpertRoutine.prisma().update_many(
        where={"id": routine_id, "sessionId": None},
        data={"sessionId": session_id},
    )


async def record_routine_fired(routine_id: str) -> None:
    """Mark a one-shot spent, once its turn has been dispatched.

    APScheduler drops the job itself, so without this the row would keep
    saying it is scheduled for a time that has passed. Recurring routines are
    left alone: their next run is the point of them.
    """
    await prisma.models.ExpertRoutine.prisma().update_many(
        where={"id": routine_id, "firedAt": None, "NOT": [{"runAt": None}]},
        data={"firedAt": datetime.now(timezone.utc)},
    )


def names_same_jobs(
    row: prisma.models.ExpertRoutine,
) -> prisma.types.ExpertRoutineWhereInput:
    """*row*, while it still names the jobs it was read with.

    A routine never switched on holds NULL there, which reads as an empty list
    but doesn't equal one."""
    if row.scheduleIds:
        return {"id": row.id, "scheduleIds": {"equals": list(row.scheduleIds)}}
    return {
        "id": row.id,
        "OR": [{"scheduleIds": {"equals": []}}, {"scheduleIds": {"equals": None}}],
    }


# Matches a Json column holding NULL. The client refuses ``None`` there, and
# passes this on as Prisma's own name for it.
_NO_JSON = cast(prisma.Json, "DbNull")
# Tries at dropping a job from a row that keeps changing under it.
_UNSCHEDULE_ATTEMPTS = 3


async def mark_routine_unscheduled(
    routine_id: str,
    schedule_id: str,
    job_permissions: CopilotPermissions | Literal["lost"] | None = "lost",
) -> None:
    """Drop a job the fire path removed, and switch the routine off if it was
    the last one.

    The scheduler self-deletes a job whose target chat is gone or whose scope
    no longer matches. Without this the row keeps saying it is on while nothing
    behind it can fire — a state the owner cannot act on, because switching it
    off is the only thing offered and it is already off in every sense that
    matters.

    Left enabled when other jobs survive: a routine that fires at 08:30 and
    13:00 and lost one of them is still running, and a reader has the remaining
    ``scheduleIds`` to say so.

    *job_permissions* is the filter the job ran under. The last job of a
    routine switched on before the row kept one holds the only copy, so it is
    saved here for the next switch-on. A scheduler from before it was sent
    leaves it out, which says nothing about the filter, so that counts as lost.

    Written only over the job list it read: a switch-on landing in between
    names new jobs and saves its own filter, and neither is this job's to undo.
    Nor is a filter a switch-off saves in between, off the same jobs.
    """
    for _ in range(_UNSCHEDULE_ATTEMPTS):
        row = await prisma.models.ExpertRoutine.prisma().find_unique(
            where={"id": routine_id}
        )
        if row is None or schedule_id not in row.scheduleIds:
            return
        remaining = [sid for sid in row.scheduleIds if sid != schedule_id]
        data: prisma.types.ExpertRoutineUpdateManyMutationInput = {
            "scheduleIds": remaining
        }
        where = names_same_jobs(row)
        if not remaining:
            data["enabledAt"] = None
            if row.permissions is None:
                where["permissions"] = {"equals": _NO_JSON}
                data["permissions"] = (
                    prisma.Json(LOST_FILTER)
                    if job_permissions == LOST_FILTER
                    else stored_filter(job_permissions)
                )
        if await prisma.models.ExpertRoutine.prisma().update_many(
            where=where, data=data
        ):
            return
    raise RoutineChangingError(routine_id)


def spread_cron(cron: str, *, seed: str) -> str:
    """Resolve a Jenkins-style ``H`` minute to a concrete one.

    Five different experts all want "Monday at 9". Someone who hires three of
    them has three routines waking in the same minute, against a cap on how many
    chat turns can run at once — and the ones that miss out do not fail loudly,
    they simply never happen, so the owner's Monday briefing is just absent with
    nothing on screen to explain it.

    Plain cron cannot express "some minute in this hour": ``*`` means all sixty.
    So a roster cron says ``H 9 * * 1`` — borrowing Jenkins's ``H`` — and this
    picks the minute from who the owner is and which routine it is. The same
    routine for the same person lands on the same minute every week, and two
    accounts' morning sweeps almost never share one.

    It spreads; it does not guarantee. A digest byte modulo 60 collides about
    once in sixty for any given pair, so two of one owner's routines can still
    land together — this turns a certainty into a small chance, which for five
    personas that all literally say "9am" is the whole of the win. Making it a
    guarantee needs allocation against what the owner already has, and the
    firing that loses a collision needs queueing rather than dropping; both are
    worth doing and neither is this function.

    Only ``H`` is resolved. A cron that names a minute means that minute, from a
    roster author who wrote 07:40 on purpose as much as from an owner who asked
    for 10am — the implicit version of this used to move both.
    """
    fields = cron.split()
    if len(fields) != 5 or fields[0] != _SPREAD_MINUTE:
        return cron
    # hashlib, not hash(): Python salts the builtin per process, which would
    # give the same routine a different minute after every deploy.
    digest = hashlib.sha256(seed.encode()).digest()
    fields[0] = str(digest[0] % 60)
    return " ".join(fields)


def spread_crons(crons: list[str], *, seed: str) -> list[str]:
    """`spread_cron` for each of a routine's times. Each distinct cron is one
    scheduler job; a repeated one adds a job, not a run. Repeats collapse before
    ``H`` resolves, which picks a minute per position."""
    return list(
        dict.fromkeys(
            spread_cron(cron, seed=f"{seed}:{index}")
            for index, cron in enumerate(dict.fromkeys(crons))
        )
    )


async def create_routine_schedules(
    *,
    user_id: str,
    expert_id: str | None,
    row: prisma.models.ExpertRoutine,
    prompt: str,
    crons: list[str],
    run_at: datetime | None,
    session_id: str | None,
    user_timezone: str,
    replaces: list[str],
    permissions: CopilotPermissions | None,
) -> tuple[list[str], CopilotPermissions | None]:
    """Create the routine's jobs. Returns their ids and the filter they carry,
    which the caller stores on the row."""
    organization_id = await saved_personal_org(row)
    team_id = None
    if organization_id is not None:
        _, team_id = await personal_routine_scope(user_id, organization_id, "execute")
    scheduler = get_scheduler_client()
    if permissions is None and replaces:
        listed, permissions = await listed_jobs_permissions(user_id, replaces)
        if not listed and row.permissions is None:
            # The jobs held the only copy of whatever filter it ran under.
            logger.warning(
                f"Routine #{row.id} names jobs that are gone and stored no tool "
                "filter; refusing to switch it on without one"
            )
            raise RoutineUnreadableLimitsError(_UNREADABLE_LIMITS)
    if permissions is None:
        # Switching off deletes the jobs, so a routine switched back on has
        # none to inherit from. The row keeps the filter they carried.
        permissions = stored_permissions(row)
    created: list[str] = []
    # A one-shot is one job with no cron; a cadence is one job per cron. Both
    # carry ``routine_id``, which is what tells the fire path there is a row
    # behind this turn deciding where it lands and how far it can reach.
    plan: list[tuple[str | None, datetime | None]] = (
        [(None, run_at)] if run_at is not None else [(cron, None) for cron in crons]
    )
    try:
        for cron, at in plan:
            info = await scheduler.add_copilot_turn_schedule(
                user_id=user_id,
                session_id=session_id,
                message=prompt,
                cron=cron,
                run_at=at,
                name=row.title,
                user_timezone=user_timezone,
                expert_id=expert_id,
                routine_id=row.id,
                organization_id=organization_id,
                team_id=team_id,
                # Deleted once the row names the new jobs, so both sets
                # exist for a moment and only one of them counts.
                replaces_schedule_ids=replaces,
                permissions=permissions,
            )
            created.append(info.id)
    except Exception:
        # All or nothing: a routine that fires at 08:30 but not at 13:00 is a
        # quieter lie than one that does not fire at all.
        for schedule_id in created:
            try:
                await scheduler.delete_schedule(schedule_id, user_id=user_id)
            except Exception as e:
                logger.warning(
                    f"Leaked routine schedule #{schedule_id} for routine "
                    f"#{row.id} after a failed enable: {type(e).__name__}: {e}"
                )
        raise
    return created, permissions


# Stored in place of a filter that switching off could not copy from the jobs
# it deleted. A string, so it never parses as a filter, not even an empty one.
LOST_FILTER = "lost"
# Stored by a switch-on that brings no filter, so the row tells "runs with no
# filter" apart from "never stored one", which reads back as None too.
NO_FILTER = "none"
_UNREADABLE_LIMITS = (
    "This routine's saved tool limits could not be read. Delete it and set it "
    "up again in chat."
)


def stored_filter(permissions: CopilotPermissions | None) -> prisma.Json:
    """*permissions* as the row stores it, for `stored_permissions` to read."""
    if permissions is None:
        return prisma.Json(NO_FILTER)
    return prisma.Json(permissions.model_dump(mode="json"))


def stored_permissions(row: prisma.models.ExpertRoutine) -> CopilotPermissions | None:
    """The filter stored on the row. One that no longer parses, or one lost
    when the routine was switched off, refuses the switch rather than letting
    the routine run with no filter at all."""
    if row.permissions is None or row.permissions == NO_FILTER:
        return None
    if row.permissions == LOST_FILTER:
        logger.warning(
            f"Routine #{row.id} lost the tool filter its jobs carried when it "
            "was switched off; refusing to switch it on without one"
        )
        raise RoutineUnreadableLimitsError(_UNREADABLE_LIMITS)
    try:
        return CopilotPermissions.model_validate(row.permissions)
    except ValidationError as e:
        logger.error(
            f"Unreadable tool filter on routine #{row.id}: "
            f"{loggable_validation_errors(e)}"
        )
        raise RoutineUnreadableLimitsError(_UNREADABLE_LIMITS) from e


async def listed_jobs_permissions(
    user_id: str, schedule_ids: list[str]
) -> tuple[bool, CopilotPermissions | None]:
    """Whether any of the routine's jobs *schedule_ids* is still scheduled, and
    the filter they fire under, if they have one. Bounded by `read_schedules`,
    so a scheduler that is out fails fast instead of holding the caller for
    the RPC timeout."""
    jobs = await read_schedules(
        get_scheduler_client().get_execution_schedules(
            user_id=user_id, kind="copilot_turn", include_paused=True
        )
    )
    listed = [
        job for job in jobs if job.kind == "copilot_turn" and job.id in schedule_ids
    ]
    permissions = next(
        (job.permissions for job in listed if job.permissions is not None), None
    )
    return bool(listed), permissions


async def delete_routine_schedules(
    user_id: str, row: prisma.models.ExpertRoutine
) -> None:
    scheduler = get_scheduler_client()
    for schedule_id in row.scheduleIds:
        try:
            await scheduler.delete_schedule(schedule_id, user_id=user_id)
        except Exception as e:
            # Best effort, like the preload path. A job we cannot delete
            # fires into a row that has already moved on — switched off, or
            # switched to a new cadence — and the fire-time lookup is what
            # reconciles it.
            logger.warning(
                f"Could not delete routine schedule #{schedule_id}: "
                f"{type(e).__name__}: {e}"
            )


async def _enabled_routines(expert_id: str) -> list[prisma.models.ExpertRoutine]:
    return await prisma.models.ExpertRoutine.prisma().find_many(
        where={"expertId": expert_id, "NOT": [{"enabledAt": None}], "firedAt": None}
    )
