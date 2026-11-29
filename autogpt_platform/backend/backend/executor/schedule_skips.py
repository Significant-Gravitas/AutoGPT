"""A scheduled run that fails the workflow's checks when it fires (#17245).

The schedule is kept and the run skipped, as for the scheduler's other skips
(a paused expert, a paywalled or banned owner): a skip can be undone, and a
delete can't. Its owner is told once per problem, through the Alert family.

The schedule keeps a notice of the alert (``RunsSkipped``), so one that fires
every minute alerts once. The notice and the alert live in different stores,
so the order of the writes keeps them in step whichever write fails:

- The notice is written before its alert is raised, so an alert never exists
  without a notice that leads to it. The next run that starts, an edit of the
  schedule's inputs or keys, and a delete withdraw it from there.
- Each notice names its alert's generation, and every cleanup withdraws only
  the generations it read, never an alert a newer run raised. A notice that
  replaces another keeps the replaced generation until its alert is
  withdrawn, so every later cleanup and skip still reaches it.
- Only a ``told`` notice keeps a run that fails the same way from telling the
  owner again, and a cleanup marks its notice ``withdrawing`` before it
  withdraws the alert: a notice whose alert may be gone never stops a retell.
- A run that can't confirm its alert withdraws it, as the schedule may have
  been deleted under it. A notice still there says ``raising``, or ``told`` if
  the confirm landed and only its answers were lost, and the next run that
  fails raises the alert again either way.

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
from time import monotonic
from typing import TYPE_CHECKING

from backend.executor.schedule_skip_diagnosis import (
    SkipDiagnosis,
    alert_cause,
    diagnose_disabled_step,
    diagnose_invalid_run,
)
from backend.executor.schedule_skip_notice import RunsSkipped, alert_key
from backend.util.clients import get_database_manager_async_client, get_scheduler_client
from backend.util.exceptions import BlockDisabledError, GraphValidationError

if TYPE_CHECKING:
    from backend.executor.scheduler import GraphExecutionJobArgs

logger = logging.getLogger(__name__)

# A told notice's alert is checked for being live on the first skip of it in
# this process, then at most this often.
_LIVE_CHECK_EVERY_SECONDS = 3600
_LIVE_CHECKS_KEPT = 10_000
_live_checked: dict[str, float] = {}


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
    """A run started, so the notice and its alerts are over. Best effort: a
    failure leaves the notice, and the next run that starts tries again."""
    notice = args.runs_skipped
    if notice is None or args.schedule_id is None:
        return
    scheduler = get_scheduler_client(should_retry=True)
    generations = [notice.generation, *notice.replaced]
    try:
        if notice.state != "withdrawing" and not await scheduler.release_runs_skipped(
            schedule_id=args.schedule_id,
            user_id=args.user_id,
            generation=notice.generation,
        ):
            return  # Replaced since this run read it: a newer run's to clear.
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
            user_id, alert_key(schedule_id, generation)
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
    seen = args.runs_skipped
    schedule_id = args.schedule_id
    if schedule_id is None:
        logger.info(
            f"Skipped a scheduled run of graph #{args.graph_id}: "
            f"{diagnosis.problem}; saved without an id, so its owner isn't told"
        )
        return
    if (
        seen is not None
        and seen.state == "told"
        and seen.fingerprint == diagnosis.fingerprint
    ):
        logger.info(
            f"Skipped a scheduled run of graph #{args.graph_id} (schedule "
            f"{schedule_id}): {diagnosis.problem}; its owner was told"
        )
        await _raise_again_if_withdrawn(args, schedule_id, seen, diagnosis)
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
    if await _raise_and_confirm(args, schedule_id, notice, diagnosis, withdrawn):
        return
    # Changed or deleted since its notice was written, or no answer: the alert
    # may be about what the schedule no longer is. A notice still there says
    # ``raising``, and the next run raises the alert again.
    await withdraw_alerts(args.user_id, schedule_id, [notice.generation])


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
) -> bool:
    """Raise the notice's alert and mark the notice ``told``, dropping the
    replaced generations *withdrawn*. Whether it is ``told`` now."""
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
            "was skipped; withdrawing its alert, which the next run raises again",
            exc_info=True,
        )
        return False


async def _raise_again_if_withdrawn(
    args: "GraphExecutionJobArgs",
    schedule_id: str,
    notice: RunsSkipped,
    diagnosis: SkipDiagnosis,
) -> None:
    """A ``told`` notice whose alert isn't live is raised again. A run whose
    confirm landed with every answer lost withdrew its alert, as its schedule
    could have been gone, and an extra alert beats runs skipped with no one
    told. Asked on the first skip of the notice in this process, which is the
    run after that confirm or the first after a restart, then at most hourly.
    Asked without retrying: a database manager on the release before has no
    such call, and the next run asks again."""
    key = alert_key(schedule_id, notice.generation)
    checked = _live_checked.get(key)
    if checked is not None and monotonic() - checked < _LIVE_CHECK_EVERY_SECONDS:
        return
    try:
        db = get_database_manager_async_client(should_retry=False)
        if not await db.alert_condition_is_live(args.user_id, key):
            logger.warning(
                f"Schedule {schedule_id}'s notice says its owner was told, but "
                "its alert isn't live; raising it again"
            )
            await _raise_alert(args, schedule_id, notice, diagnosis)
    except Exception:
        logger.warning(
            f"Could not check the skipped-runs alert of schedule {schedule_id}; "
            "the next run checks again",
            exc_info=True,
        )
        return
    if len(_live_checked) >= _LIVE_CHECKS_KEPT:
        _live_checked.clear()
    _live_checked[key] = monotonic()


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
    generation and keeps the one it replaces until its alert is withdrawn."""
    if seen is None:
        generation, replaced = uuid.uuid4().hex, []
    elif seen.state == "raising" and seen.fingerprint == diagnosis.fingerprint:
        generation, replaced = seen.generation, seen.replaced
    else:
        generation, replaced = uuid.uuid4().hex, [*seen.replaced, seen.generation]
    return RunsSkipped(
        problem=diagnosis.problem,
        fingerprint=diagnosis.fingerprint,
        since=seen.since if seen else datetime.now(timezone.utc),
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
        cause_key=alert_key(schedule_id, notice.generation),
        data=cause.model_dump(mode="json"),
    )
