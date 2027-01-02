"""A scheduled run that fails the workflow's checks when it fires (#17245).

The schedule is kept and the run skipped, as for the scheduler's other skips
(a paused expert, a paywalled or banned owner): a skip can be undone, and a
delete can't. Its owner is told once per problem, through the Alert family.

The schedule keeps a notice of the alert (``RunsSkipped``), so one that fires
every minute alerts once. The notice and the alert live in different stores,
and the notice is the one that decides:

- The notice is written before its alert is raised, and names the alert's
  generation. Only a ``told`` notice keeps a run that fails the same way from
  telling the owner again.
- Right before it tells the owner, the alert engine asks whether the notice
  still names the alert's generation and whether a run of the schedule started
  since the alert was raised (``still_current`` in ``notifications.alerts``).
  Any other alert is resolved there and never sent: one a newer problem
  replaced, one whose schedule was edited or deleted, one a run has outlived.
  So nothing here withdraws an alert, and a run that gets no answer to its
  raise or its confirm leaves its alert alone: it stands while it is current.
- A run that starts releases the notice: it is kept, ``released``, so a
  notice write sent again from before the run is refused rather than written
  back. An edit of the schedule's inputs or keys drops it. A skip after either
  starts a new period and tells again. When a run's release doesn't land, the
  next skip of the schedule in this process sends it before it decides
  (``owe_release``). A notice whose raise is unfinished, which is what a
  release lost with its process leaves, is checked for a run since its
  skipping began before it is raised again.
- Each call the job makes about the notice has a deadline
  (``_NOTICE_CALL_TIMEOUT_S``) and counts as unanswered past it, so a
  scheduler or database that doesn't answer can't hold a schedule's job past
  its next tick. The alert's raise is one such call, though it is three
  database calls (the workflow's name, its Library entry, and the raise
  itself) under one deadline.

A schedule saved before schedules had ids (2025-11, #11374) has nothing to key
its notice by: it is kept and skipped, and its owner isn't told. The notice
itself is ``schedule_skip_notice``; which problem a run has, and what the alert
says, is ``schedule_skip_diagnosis``.
"""

import asyncio
import logging
import threading
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from backend.data.schedule_versions import ScheduledWorkflow
from backend.executor.schedule_skip_diagnosis import (
    SkipDiagnosis,
    alert_cause,
    diagnose_disabled_step,
    diagnose_ended_share,
    diagnose_invalid_run,
)
from backend.executor.schedule_skip_notice import RunsSkipped
from backend.notifications.alert_causes import (
    ScheduleSkippedCause,
    schedule_skipped_key,
)
from backend.util.clients import get_database_manager_async_client, get_scheduler_client
from backend.util.exceptions import BlockDisabledError, GraphValidationError

if TYPE_CHECKING:
    from backend.executor.scheduler import GraphExecutionJobArgs

logger = logging.getLogger(__name__)

# Releases owed by runs that started on a notice and couldn't release it, by
# schedule, with the generation each read. Kept in this process only: after a
# restart the alert engine's check still keeps the old alert from its owner,
# but a skip of the same problem stays quiet until a run's release lands.
_unreleased: dict[str, str] = {}
# A bound, so a process that keeps failing to release can't grow it without
# end. Far more schedules than one process holds release-owing at once. The
# one owed longest is evicted first (a release owed again moves to the back),
# which costs what a restart does: that schedule's next skip stays quiet
# until a run's release lands.
_UNRELEASED_KEPT = 10_000
# The jobs change it on the scheduler's event loop, and the alert engine's
# check owes releases into it from the thread the service answers it on.
_unreleased_lock = threading.Lock()
# How long the job waits for each call it makes about the notice: a release, a
# mark, a confirm, the alert's raise (its three database calls together), and
# an unfinished notice's run lookup. A call with no answer by then counts as
# unanswered, as a lost answer does: a run's release is owed, and a skip's
# notice or alert is finished by a later skip. A skip makes at most five such
# calls, so a scheduler that answers none holds the job for about 25 s: inside
# a minute, a schedule's shortest tick. A job still running at its next tick
# misses it, since only one runs at a time.
_NOTICE_CALL_TIMEOUT_S = 5.0


async def skip_invalid_run(
    args: "GraphExecutionJobArgs",
    error: GraphValidationError,
    tried_version: int | None = None,
) -> None:
    """The run failed the workflow's checks: a key, an input. *tried_version* is the
    one it was to run, where that isn't the schedule's own."""
    await _skip(args, diagnose_invalid_run(error), tried_version)


async def skip_run_of_disabled_step(
    args: "GraphExecutionJobArgs",
    error: BlockDisabledError,
    tried_version: int | None = None,
) -> None:
    """The workflow's version this schedule runs uses a switched-off block."""
    await _skip(args, diagnose_disabled_step(error), tried_version)


async def skip_run_of_ended_share(args: "GraphExecutionJobArgs") -> bool:
    """The run was refused. Whether that is because its team may no longer run the
    workflow, or only view it: then the run is skipped like the others here. Not where
    that can't be asked, also of a database service on an older release."""
    try:
        # Asked once and not for long, as the version a schedule runs is
        # (`scheduled_run.version_now`).
        db = get_database_manager_async_client(should_retry=False)
        async with asyncio.timeout(_NOTICE_CALL_TIMEOUT_S):
            ended = await db.ended_share(
                ScheduledWorkflow(
                    user_id=args.user_id,
                    graph_id=args.graph_id,
                    graph_version=args.graph_version,
                    organization_id=args.organization_id or None,
                    team_id=args.team_id,
                )
            )
    except Exception as e:
        logger.warning(
            f"Could not ask whether the workflow of schedule {args.schedule_id} is "
            f"still shared with its team: {type(e).__name__}: {e}"
        )
        return False
    if ended is None:
        return False
    await _skip(args, diagnose_ended_share(ended, args.team_id), None)
    return True


async def note_run_started(args: "GraphExecutionJobArgs") -> None:
    """A run started, so the notice is over: it is released, and a skip after
    it starts a new period. Best effort: a release that gets no answer is
    owed, and the next skip sends it first. A released notice is kept, so
    each healthy run after one reads it; it has nothing left to release, and
    sends nothing."""
    notice = args.runs_skipped
    if notice is None or args.schedule_id is None:
        return
    if notice.state == "released":
        _owed_no_more(args.schedule_id)  # Released already.
        return
    try:
        async with asyncio.timeout(_NOTICE_CALL_TIMEOUT_S):
            await get_scheduler_client(should_retry=True).release_runs_skipped(
                schedule_id=args.schedule_id,
                user_id=args.user_id,
                generation=notice.generation,
            )
    except Exception:
        owe_release(args.schedule_id, notice.generation)
        logger.warning(
            f"Could not release the skipped-runs notice of schedule "
            f"{args.schedule_id}; its next skip releases it first",
            exc_info=True,
        )
        return
    _owed_no_more(args.schedule_id)  # Sent.


def owe_release(schedule_id: str, generation: str) -> None:
    """A run started on *generation* of the schedule's notice, and the
    notice's release didn't land: the schedule's next skip sends it."""
    with _unreleased_lock:
        # Taken out first, so it goes back in at the end: the one at the front
        # is always the one owed longest.
        _unreleased.pop(schedule_id, None)
        if len(_unreleased) >= _UNRELEASED_KEPT:
            _unreleased.pop(next(iter(_unreleased)))
        _unreleased[schedule_id] = generation


def _owed_no_more(schedule_id: str) -> None:
    with _unreleased_lock:
        _unreleased.pop(schedule_id, None)


async def _skip(
    args: "GraphExecutionJobArgs", diagnosis: SkipDiagnosis, tried_version: int | None
) -> None:
    schedule_id = args.schedule_id
    if schedule_id is None:
        logger.info(
            f"Skipped a scheduled run of graph #{args.graph_id}: "
            f"{diagnosis.problem}; saved without an id, so its owner isn't told"
        )
        return
    args = await _release_owed(args, schedule_id)
    seen = args.runs_skipped
    if (
        seen is not None
        and seen.state == "told"
        and seen.fingerprint == diagnosis.fingerprint
    ):
        logger.info(
            f"Skipped a scheduled run of graph #{args.graph_id} (schedule "
            f"{schedule_id}): {diagnosis.problem}; its owner was told"
        )
        if diagnosis.problem == "step_disabled" and _tried(args, tried_version) != (
            seen.linked_version or args.graph_version
        ):
            await _link_to(args, schedule_id, seen, diagnosis, tried_version)
        return
    logger.warning(
        f"Skipped a scheduled run of graph #{args.graph_id} (schedule "
        f"{schedule_id}): {diagnosis.problem}; the schedule is kept"
    )
    if (
        seen is not None
        and _unfinished(seen, diagnosis)
        and await _ran_since(args, schedule_id, seen)
    ):
        seen = seen.model_copy(update={"state": "released"})
    notice = _next_notice(seen, diagnosis).model_copy(
        update={"linked_version": tried_version}
    )
    if not await _mark(args, notice):
        return  # No notice, so no alert: a run of what it is now tells.
    # Only now: the notice is written by what the schedule itself holds.
    args = args.model_copy(update={"graph_version": _tried(args, tried_version)})
    await _raise_and_confirm(args, schedule_id, notice, diagnosis)


def _tried(args: "GraphExecutionJobArgs", tried_version: int | None) -> int:
    return args.graph_version if tried_version is None else tried_version


async def _link_to(
    args: "GraphExecutionJobArgs",
    schedule_id: str,
    told: RunsSkipped,
    diagnosis: SkipDiagnosis,
    tried_version: int | None,
) -> None:
    """Link the alert its owner was told to the version that runs now, which has the
    same problem: a share can have closed the other one. They are told nothing new. The
    alert first, so that the next skip does it again where this one stopped."""
    tried = args.model_copy(update={"graph_version": _tried(args, tried_version)})
    try:
        async with asyncio.timeout(_NOTICE_CALL_TIMEOUT_S):
            cause = await _alert_cause(tried, schedule_id, diagnosis)
            await get_database_manager_async_client().update_alert_data(
                user_id=args.user_id,
                cause_key=schedule_skipped_key(schedule_id, told.generation),
                data=cause.model_dump(mode="json"),
            )
    except Exception:
        logger.warning(
            f"Could not link the alert of schedule {schedule_id} to version "
            f"{tried.graph_version}; the next skip tries again",
            exc_info=True,
        )
        return
    await _mark(args, told.model_copy(update={"linked_version": tried_version}))


async def _release_owed(
    args: "GraphExecutionJobArgs", schedule_id: str
) -> "GraphExecutionJobArgs":
    """Send a release a run that started on the notice this run read still
    owes, and return the run's args as they stand after it: a notice released
    so, the skip starts a new period. One the notice has moved on from since
    is owed no more. Kept owed until a release is answered, so a skip stopped
    on its way leaves it for the next."""
    seen = args.runs_skipped
    with _unreleased_lock:
        owed = _unreleased.get(schedule_id)
    if owed is None:
        return args
    if seen is None or owed != seen.generation:
        _owed_no_more(schedule_id)
        return args
    try:
        async with asyncio.timeout(_NOTICE_CALL_TIMEOUT_S):
            released = await get_scheduler_client(
                should_retry=True
            ).release_runs_skipped(
                schedule_id=schedule_id, user_id=args.user_id, generation=owed
            )
    except Exception:
        logger.warning(
            f"Could not release the skipped-runs notice of schedule "
            f"{schedule_id} after its run; the next skip tries again",
            exc_info=True,
        )
        return args
    _owed_no_more(schedule_id)
    if not released:
        return args
    released_notice = seen.model_copy(update={"state": "released"})
    return args.model_copy(update={"runs_skipped": released_notice})


async def _mark(args: "GraphExecutionJobArgs", notice: RunsSkipped) -> bool:
    """Write the notice, while the schedule is as this run read it."""
    try:
        async with asyncio.timeout(_NOTICE_CALL_TIMEOUT_S):
            return await get_scheduler_client(should_retry=True).mark_runs_skipped(
                user_id=args.user_id, fired=args, runs_skipped=notice
            )
    except Exception:
        logger.warning(
            f"Could not tell the owner of schedule {args.schedule_id} why its "
            "run was skipped; the next run tries again",
            exc_info=True,
        )
        return False


async def _raise_and_confirm(
    args: "GraphExecutionJobArgs",
    schedule_id: str,
    notice: RunsSkipped,
    diagnosis: SkipDiagnosis,
) -> None:
    """Raise the notice's alert and mark the notice ``told``. With no answer,
    or a confirm refused (the notice was taken over, or the schedule is gone),
    the alert stands: the engine sends it while the notice names it and
    resolves it otherwise, and a notice still ``raising`` is raised again by
    the next run that fails the same way."""
    try:
        async with asyncio.timeout(_NOTICE_CALL_TIMEOUT_S):
            await _raise_alert(args, schedule_id, notice, diagnosis)
        async with asyncio.timeout(_NOTICE_CALL_TIMEOUT_S):
            await get_scheduler_client(should_retry=True).confirm_runs_skipped(
                schedule_id=schedule_id,
                user_id=args.user_id,
                generation=notice.generation,
            )
    except Exception:
        logger.warning(
            f"Could not tell the owner of schedule {schedule_id} why its run "
            "was skipped; the next run tries again",
            exc_info=True,
        )


async def _ran_since(
    args: "GraphExecutionJobArgs", schedule_id: str, seen: RunsSkipped
) -> bool:
    """Whether a run of the schedule started since *seen* began skipping.

    An unfinished notice keeps its generation, and its alert the time it was
    first raised. A run whose release neither landed nor stayed owed (lost
    with its process, or failed again on this skip's way) leaves the notice
    so, and raised again, its alert is one the engine finds that run outlived
    and resolves unsent. So a run since makes this skip the first of a new
    period, as its release would have. Only an unfinished notice asks, so a
    told one stays quiet with no extra call; no answer counts as no run."""
    try:
        async with asyncio.timeout(_NOTICE_CALL_TIMEOUT_S):
            ran = await get_database_manager_async_client().get_schedules_run_since(
                args.user_id, [(schedule_id, seen.since)]
            )
    except Exception:
        logger.warning(
            f"Could not ask whether schedule {schedule_id} ran since its "
            "skipping began; its notice keeps its alert",
            exc_info=True,
        )
        return False
    return ran == [True]


def _unfinished(seen: RunsSkipped, diagnosis: SkipDiagnosis) -> bool:
    """The notice's raise is unfinished, for the same problem."""
    return seen.state == "raising" and seen.fingerprint == diagnosis.fingerprint


def _next_notice(seen: RunsSkipped | None, diagnosis: SkipDiagnosis) -> RunsSkipped:
    """A notice in ``raising``. One whose raise is unfinished, for the same
    problem, keeps its generation: raising it again reaches the same alert,
    which the alert engine won't send twice in a day. Any other gets a new
    generation, and the alert of the notice it replaces is out of date from
    then on. Skipping dates from the notice it replaces, unless a run
    released that notice."""
    if seen is not None and _unfinished(seen, diagnosis):
        generation = seen.generation
    else:
        generation = uuid.uuid4().hex
    return RunsSkipped(
        problem=diagnosis.problem,
        fingerprint=diagnosis.fingerprint,
        since=(
            seen.since
            if seen is not None and seen.state != "released"
            else datetime.now(timezone.utc)
        ),
        generation=generation,
        state="raising",
        ended_share=diagnosis.ended_share,
    )


async def _raise_alert(
    args: "GraphExecutionJobArgs",
    schedule_id: str,
    notice: RunsSkipped,
    diagnosis: SkipDiagnosis,
) -> None:
    cause = await _alert_cause(args, schedule_id, diagnosis)
    await get_database_manager_async_client().raise_alert_condition(
        user_id=args.user_id,
        cause=cause.cause,
        cause_key=schedule_skipped_key(schedule_id, notice.generation),
        data=cause.model_dump(mode="json"),
    )


async def _alert_cause(
    args: "GraphExecutionJobArgs", schedule_id: str, diagnosis: SkipDiagnosis
) -> ScheduleSkippedCause:
    db = get_database_manager_async_client()
    graph = await db.get_graph_metadata(args.graph_id, args.graph_version)
    # The step is replaced in the builder; anything else starts from the
    # schedule, which the Library lists with its workflow.
    # The Library entry in the workspace the schedule runs in.
    library_agent_id = (
        None
        if diagnosis.problem == "step_disabled"
        else await db.get_library_agent_id_by_graph_id(
            args.user_id, args.graph_id, args.organization_id or None, args.team_id
        )
    )
    return alert_cause(
        args,
        schedule_id,
        diagnosis,
        graph_name=graph.name if graph else None,
        library_agent_id=library_agent_id,
    )
