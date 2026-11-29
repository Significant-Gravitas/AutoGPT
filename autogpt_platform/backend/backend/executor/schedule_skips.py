"""A scheduled run that fails the workflow's checks when it fires (#17245).

The schedule is kept and the run skipped, as for the scheduler's other skips
(a paused expert, a paywalled or banned owner): a skip can be undone, and a
delete can't. Its owner is told once per problem, through the Alert family.

The schedule keeps a notice of the alert (``RunsSkipped``), so one that fires
every minute alerts once. The notice and the alert live in different stores,
so the order of the writes keeps them in step whichever write fails:

- The notice is written before its alert is raised, and names the alert's
  generation. The next run that starts, an edit of the schedule's inputs or
  keys, and a delete withdraw the alert from there, each only the generations
  it read; a notice that replaces another keeps the replaced generation until
  its alert is withdrawn.
- Only a ``told`` notice keeps a run that fails the same way from telling the
  owner again, and a cleanup marks its notice ``withdrawing`` before it
  withdraws the alert: a notice whose alert may be gone never stops a retell.
- Right before it tells the owner, the alert engine asks whether the notice
  still names the alert's generation, raising or told, and whether a run of
  the schedule started since the alert was raised (``still_current`` in
  ``notifications.alerts``). An alert a cleanup couldn't withdraw, one raised
  as its schedule changed or went, and one a run has outlived are resolved
  there and never sent. So a run that gets no answer to its raise or its
  confirm leaves its alert alone: it stands for as long as it is current.
- A run that starts releases the notice first. When that release doesn't
  land, the next skip of the schedule in this process sends it before it
  decides (``owe_release``), so it starts a new period and tells again.

A schedule saved before schedules had ids (2025-11, #11374) has nothing to key
its notice by: it is kept and skipped, and its owner isn't told. The notice
itself is ``schedule_skip_notice``; which problem a run has, and what the alert
says, is ``schedule_skip_diagnosis``.
"""

import asyncio
import logging
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from backend.executor.schedule_skip_diagnosis import (
    SkipDiagnosis,
    alert_cause,
    diagnose_disabled_step,
    diagnose_invalid_run,
)
from backend.executor.schedule_skip_notice import RunsSkipped
from backend.notifications.alert_causes import schedule_skipped_key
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
_UNRELEASED_KEPT = 10_000
# A notice keeps this many of the generations it replaced, the newest. One it
# drops is never sent all the same: the alert engine finds it out of date.
_REPLACED_KEPT = 20


async def skip_invalid_run(
    args: "GraphExecutionJobArgs", error: GraphValidationError
) -> None:
    """The run failed the workflow's checks: a key, an input."""
    await _skip(args, diagnose_invalid_run(error))


async def skip_run_of_disabled_step(
    args: "GraphExecutionJobArgs", error: BlockDisabledError
) -> None:
    """The workflow's version this schedule runs uses a switched-off block."""
    await _skip(args, diagnose_disabled_step(error))


async def note_run_started(args: "GraphExecutionJobArgs") -> None:
    """A run started, so the notice and its alerts are over. The notice is
    released first, ``withdrawing`` and noting the run, even one an edit left
    ``withdrawing``: a skip after it then starts a new period. Then its alerts
    are withdrawn, and then it is dropped. Best effort: a release that fails
    is owed, and the next skip sends it; anything else that fails leaves the
    notice, and the next run that starts tries again."""
    notice = args.runs_skipped
    if notice is None or args.schedule_id is None:
        return
    scheduler = get_scheduler_client(should_retry=True)
    generations = [notice.generation, *notice.replaced]
    try:
        released = await scheduler.release_runs_skipped(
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
    _unreleased.pop(args.schedule_id, None)  # Sent, so owed no more.
    if not released:
        return  # Replaced since this run read it: a newer run's to clear.
    try:
        withdrawn = await withdraw_alerts(args.user_id, args.schedule_id, generations)
        if withdrawn != generations:
            return  # Kept, withdrawing, for the next run that starts.
        await scheduler.clear_runs_skipped(
            schedule_id=args.schedule_id,
            user_id=args.user_id,
            generation=notice.generation,
        )
    except Exception:
        logger.warning(
            f"Could not clear the skipped-runs notice of schedule "
            f"{args.schedule_id}; the next run that starts tries again",
            exc_info=True,
        )


def owe_release(schedule_id: str, generation: str) -> None:
    """A run started on *generation* of the schedule's notice, and the
    notice's release didn't land: the schedule's next skip sends it."""
    if schedule_id not in _unreleased and len(_unreleased) >= _UNRELEASED_KEPT:
        _unreleased.pop(next(iter(_unreleased)))
    _unreleased[schedule_id] = generation


async def withdraw_alerts(
    user_id: str, schedule_id: str, generations: Sequence[str]
) -> list[str]:
    """Withdraw these generations of a schedule's alert, cancelling any still
    in its debounce, and return those withdrawn. Best effort: one that fails
    is logged, and a notice that still names it leads the next cleanup there."""
    # Each on its own: none waits on another's answer or fails with it.
    withdrawn = await asyncio.gather(
        *(_withdraw(user_id, schedule_id, generation) for generation in generations)
    )
    return [g for g, done in zip(generations, withdrawn) if done]


async def _withdraw(user_id: str, schedule_id: str, generation: str) -> bool:
    try:
        await get_database_manager_async_client().resolve_alert_condition(
            user_id, schedule_skipped_key(schedule_id, generation)
        )
    except Exception:
        logger.warning(
            f"Could not withdraw the skipped-runs alert {generation} of "
            f"schedule {schedule_id}",
            exc_info=True,
        )
        return False
    return True


async def _skip(args: "GraphExecutionJobArgs", diagnosis: SkipDiagnosis) -> None:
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
        await _finish_replacing(args, schedule_id, seen)
        return
    logger.warning(
        f"Skipped a scheduled run of graph #{args.graph_id} (schedule "
        f"{schedule_id}): {diagnosis.problem}; the schedule is kept"
    )
    notice = _next_notice(seen, diagnosis)
    if not await _mark(args, notice):
        return  # No notice, so no alert: a run of what it is now tells.
    withdrawn = await withdraw_alerts(args.user_id, schedule_id, notice.replaced)
    told = await _raise_and_confirm(args, schedule_id, notice, diagnosis, withdrawn)
    if told is False:
        # Taken over since its notice was written (a newer run, a cleanup), or
        # the schedule is gone: the alert is about what the schedule isn't.
        await withdraw_alerts(args.user_id, schedule_id, [notice.generation])


async def _release_owed(
    args: "GraphExecutionJobArgs", schedule_id: str
) -> "GraphExecutionJobArgs":
    """Send a release a run that started on the notice this run read still
    owes, and return the run's args as they stand after it: a notice released
    so, the skip starts a new period. One the notice has moved on from since
    is owed no more. Kept owed until a release is answered, so a skip stopped
    on its way leaves it for the next."""
    seen = args.runs_skipped
    owed = _unreleased.get(schedule_id)
    if owed is None:
        return args
    if seen is None or owed != seen.generation:
        _unreleased.pop(schedule_id, None)
        return args
    try:
        released = await get_scheduler_client(should_retry=True).release_runs_skipped(
            schedule_id=schedule_id, user_id=args.user_id, generation=owed
        )
    except Exception:
        logger.warning(
            f"Could not release the skipped-runs notice of schedule "
            f"{schedule_id} after its run; the next skip tries again",
            exc_info=True,
        )
        return args
    _unreleased.pop(schedule_id, None)
    if not released:
        return args
    released_notice = seen.model_copy(
        update={"state": "withdrawing", "run_started": True}
    )
    return args.model_copy(update={"runs_skipped": released_notice})


async def _mark(args: "GraphExecutionJobArgs", notice: RunsSkipped) -> bool:
    """Write the notice, while the schedule is as this run read it."""
    try:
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
    withdrawn: list[str],
) -> bool | None:
    """Raise the notice's alert and mark the notice ``told``, dropping the
    replaced generations *withdrawn*. True once told; False when the scheduler
    refused; None with no answer, the alert left to stand while its notice
    names it, and the next run raising it again if the notice says raising."""
    try:
        await _raise_alert(args, schedule_id, notice, diagnosis)
        return await get_scheduler_client(should_retry=True).confirm_runs_skipped(
            schedule_id=schedule_id,
            user_id=args.user_id,
            generation=notice.generation,
            withdrawn=withdrawn,
        )
    except Exception:
        logger.warning(
            f"Could not tell the owner of schedule {schedule_id} why its run "
            "was skipped; the next run tries again",
            exc_info=True,
        )
        return None


async def _finish_replacing(
    args: "GraphExecutionJobArgs", schedule_id: str, notice: RunsSkipped
) -> None:
    """Withdraw the replaced generations' alerts an earlier run couldn't, and
    drop them from the notice once withdrawn."""
    withdrawn = await withdraw_alerts(args.user_id, schedule_id, notice.replaced)
    if not withdrawn:
        return
    try:
        await get_scheduler_client(should_retry=True).confirm_runs_skipped(
            schedule_id=schedule_id,
            user_id=args.user_id,
            generation=notice.generation,
            withdrawn=withdrawn,
        )
    except Exception:
        logger.warning(
            f"Could not drop the withdrawn alerts from the skipped-runs notice "
            f"of schedule {schedule_id}; the next run withdraws them again",
            exc_info=True,
        )


def _next_notice(seen: RunsSkipped | None, diagnosis: SkipDiagnosis) -> RunsSkipped:
    """A notice in ``raising``. One whose raise is unfinished, for the same
    problem, keeps its generation: raising it again reaches the same alert,
    which the alert engine won't send twice in a day. Any other gets a new
    generation and keeps the one it replaces until its alert is withdrawn.
    Skipping dates from the notice it replaces, unless a run started since."""
    if seen is None:
        generation, replaced = uuid.uuid4().hex, []
    elif seen.state == "raising" and seen.fingerprint == diagnosis.fingerprint:
        generation, replaced = seen.generation, seen.replaced
    else:
        generation = uuid.uuid4().hex
        replaced = [*seen.replaced, seen.generation][-_REPLACED_KEPT:]
    return RunsSkipped(
        problem=diagnosis.problem,
        fingerprint=diagnosis.fingerprint,
        since=(
            seen.since
            if seen is not None and not seen.run_started
            else datetime.now(timezone.utc)
        ),
        generation=generation,
        state="raising",
        replaced=replaced,
    )


async def _raise_alert(
    args: "GraphExecutionJobArgs",
    schedule_id: str,
    notice: RunsSkipped,
    diagnosis: SkipDiagnosis,
) -> None:
    db = get_database_manager_async_client()
    graph = await db.get_graph_metadata(args.graph_id, args.graph_version)
    # The step is replaced in the builder; anything else starts from the
    # schedule, which the Library lists with its workflow.
    library_agent_id = (
        None
        if diagnosis.problem == "step_disabled"
        else await db.get_library_agent_id_by_graph_id(args.user_id, args.graph_id)
    )
    cause = alert_cause(
        args,
        schedule_id,
        diagnosis,
        graph_name=graph.name if graph else None,
        library_agent_id=library_agent_id,
    )
    await db.raise_alert_condition(
        user_id=args.user_id,
        cause=cause.cause,
        cause_key=schedule_skipped_key(schedule_id, notice.generation),
        data=cause.model_dump(mode="json"),
    )
