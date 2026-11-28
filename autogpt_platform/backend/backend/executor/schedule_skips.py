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
  the generation it read, never an alert a newer run raised.
- Only a ``told`` notice keeps a run that fails the same way from telling the
  owner again, and a cleanup marks its notice ``withdrawing`` before it
  withdraws the alert: a notice whose alert may be gone never stops a retell.

A schedule saved before schedules had ids (2025-11, #11374) has nothing to key
its notice by: it is kept and skipped, and its owner isn't told.
"""

import hashlib
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Literal
from urllib.parse import quote

from pydantic import BaseModel

from backend.blocks import get_block
from backend.blocks._platform_credentials import is_platform_credential
from backend.data.model import provider_label
from backend.executor.utils import (
    CRED_ERR_UNKNOWN_PREFIX,
    is_credential_validation_error_message,
)
from backend.notifications.alert_causes import ScheduleProblem, ScheduleSkippedCause
from backend.util.clients import get_database_manager_async_client, get_scheduler_client
from backend.util.exceptions import BlockDisabledError, GraphValidationError

if TYPE_CHECKING:
    from backend.executor.scheduler import GraphExecutionJobArgs

logger = logging.getLogger(__name__)

# raising: written, its alert not raised yet (or the raise failed).
# told: its alert is raised.
# withdrawing: a cleanup started, and its alert may already be withdrawn.
NoticeState = Literal["raising", "told", "withdrawing"]


class RunsSkipped(BaseModel):
    """Why a schedule's runs are being skipped, and the alert about it."""

    problem: ScheduleProblem
    # Which fields fail and how, so another problem of the same kind is news.
    fingerprint: str
    since: datetime
    # Names this notice's alert, so a cleanup withdraws only its own.
    generation: str
    state: NoticeState


class _Diagnosis(BaseModel):
    problem: ScheduleProblem
    fingerprint: str
    removed_key_ids: list[str] = []
    step_block_id: str | None = None


def alert_key(schedule_id: str, generation: str) -> str:
    return f"schedule_skipped:{schedule_id}:{generation}"


async def skip_invalid_run(
    args: "GraphExecutionJobArgs", error: GraphValidationError
) -> None:
    """The run failed the workflow's checks: a key, an input."""
    await _skip(args, _diagnose_validation(error))


async def skip_run_of_disabled_step(
    args: "GraphExecutionJobArgs", error: BlockDisabledError
) -> None:
    """The workflow's version this schedule runs uses a switched-off block."""
    await _skip(
        args,
        _Diagnosis(
            problem="step_disabled",
            fingerprint=_fingerprint("step_disabled", [error.block_id or ""]),
            step_block_id=error.block_id,
        ),
    )


async def note_run_started(args: "GraphExecutionJobArgs") -> None:
    """A run started, so the notice and its alert are over. Best effort: a
    failure leaves the notice, and the next run that starts tries again."""
    notice = args.runs_skipped
    if notice is None or args.schedule_id is None:
        return
    scheduler = get_scheduler_client(should_retry=True)
    try:
        if notice.state != "withdrawing" and not await scheduler.release_runs_skipped(
            schedule_id=args.schedule_id,
            user_id=args.user_id,
            generation=notice.generation,
        ):
            return  # Replaced since this run read it: a newer run's to clear.
        await get_database_manager_async_client().resolve_alert_condition(
            args.user_id, alert_key(args.schedule_id, notice.generation)
        )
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


async def withdraw_alert(user_id: str, schedule_id: str, generation: str) -> None:
    """Withdraw one generation of a schedule's alert, cancelling it outright
    while it is still in its debounce. Best effort: an alert left open is
    about a schedule that has since changed."""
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


async def _skip(args: "GraphExecutionJobArgs", diagnosis: _Diagnosis) -> None:
    seen = args.runs_skipped
    if args.schedule_id is None:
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
            f"{args.schedule_id}): {diagnosis.problem}; its owner was told"
        )
        return
    logger.warning(
        f"Skipped a scheduled run of graph #{args.graph_id} (schedule "
        f"{args.schedule_id}): {diagnosis.problem}; the schedule is kept"
    )
    notice = _next_notice(seen, diagnosis)
    scheduler = get_scheduler_client(should_retry=True)
    try:
        if not await scheduler.mark_runs_skipped(
            user_id=args.user_id, fired=args, runs_skipped=notice
        ):
            return  # Changed since this run read it: a run of what it is now tells.
        if seen is not None and seen.generation != notice.generation:
            await withdraw_alert(args.user_id, args.schedule_id, seen.generation)
        await _raise_alert(args, args.schedule_id, notice, diagnosis)
        if await scheduler.confirm_runs_skipped(
            schedule_id=args.schedule_id,
            user_id=args.user_id,
            generation=notice.generation,
        ):
            return
    except Exception:
        logger.warning(
            f"Could not tell the owner of schedule {args.schedule_id} why its "
            "run was skipped; the next run tries again",
            exc_info=True,
        )
        return
    # Changed or deleted while the alert was raised: it is about what the
    # schedule no longer is.
    await withdraw_alert(args.user_id, args.schedule_id, notice.generation)


def _next_notice(seen: RunsSkipped | None, diagnosis: _Diagnosis) -> RunsSkipped:
    """A notice in ``raising``. One whose raise is unfinished, for the same
    problem, keeps its generation: raising it again reaches the same alert,
    which the alert engine won't send twice in a day."""
    retry = (
        seen is not None
        and seen.state == "raising"
        and seen.fingerprint == diagnosis.fingerprint
    )
    return RunsSkipped(
        problem=diagnosis.problem,
        fingerprint=diagnosis.fingerprint,
        since=seen.since if seen else datetime.now(timezone.utc),
        generation=seen.generation if seen and retry else uuid.uuid4().hex,
        state="raising",
    )


async def _raise_alert(
    args: "GraphExecutionJobArgs",
    schedule_id: str,
    notice: RunsSkipped,
    diagnosis: _Diagnosis,
) -> None:
    db = get_database_manager_async_client()
    graph = await db.get_graph_metadata(args.graph_id, args.graph_version)
    removed = next(
        (
            meta
            for meta in args.input_credentials.values()
            if meta.id in diagnosis.removed_key_ids
        ),
        None,
    )
    step = get_block(diagnosis.step_block_id) if diagnosis.step_block_id else None
    cause = ScheduleSkippedCause(
        cta_path=await _cta_path(args, schedule_id, diagnosis.problem),
        agent=graph.name if graph and graph.name else "Your workflow",
        problem=diagnosis.problem,
        schedule=args.agent_name,
        provider=_provider_name(removed.provider.value) if removed else None,
        key_title=removed.title if removed else None,
        step=step.display_name if step else None,
    )
    await db.raise_alert_condition(
        user_id=args.user_id,
        cause=cause.cause,
        cause_key=alert_key(schedule_id, notice.generation),
        data=cause.model_dump(mode="json"),
    )


async def _cta_path(
    args: "GraphExecutionJobArgs", schedule_id: str, problem: ScheduleProblem
) -> str:
    """The step is replaced in the builder; anything else starts from the
    schedule, which the Library lists with its workflow."""
    if problem == "step_disabled":
        return f"/build?flowID={quote(args.graph_id)}"
    library_agent_id = (
        await get_database_manager_async_client().get_library_agent_id_by_graph_id(
            args.user_id, args.graph_id
        )
    )
    if library_agent_id is None:
        return "/library"
    return (
        f"/library/agents/{quote(library_agent_id)}"
        f"?activeTab=scheduled&activeItem={quote(schedule_id)}"
    )


def _diagnose_validation(error: GraphValidationError) -> _Diagnosis:
    """A removed key first, as the error the issue names; then any other
    key the check refused; then the inputs."""
    failing = sorted(
        (node_id, field, message)
        for node_id, errors in error.node_errors.items()
        for field, message in errors.items()
    )
    unknown = {
        message.removeprefix(CRED_ERR_UNKNOWN_PREFIX)
        for _, _, message in failing
        if message.startswith(CRED_ERR_UNKNOWN_PREFIX)
    }
    # A platform key goes missing when the process lacks its secret, not
    # because the owner removed it: it counts as a key it can't use.
    removed = sorted(key for key in unknown if not is_platform_credential(key))
    problem: ScheduleProblem
    if removed:
        problem = "key_removed"
    elif any(is_credential_validation_error_message(m) for _, _, m in failing):
        problem = "key_unusable"
    else:
        problem = "inputs_invalid"
    # Fields, not messages: a key store that can't be read puts its own
    # error text in the message, which differs on every run.
    fields = [f"{node_id}/{field}" for node_id, field, _ in failing]
    return _Diagnosis(
        problem=problem,
        fingerprint=_fingerprint(problem, fields + removed),
        removed_key_ids=removed,
    )


def _fingerprint(problem: ScheduleProblem, parts: list[str]) -> str:
    text = json.dumps([problem, parts])
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _provider_name(provider: str) -> str:
    label = provider_label(provider)
    return label if label != provider else provider.replace("_", " ").title()
