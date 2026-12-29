import asyncio
import concurrent.futures
import copy
import functools
import hashlib
import json
import logging
import os
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from concurrent.futures import Future
from contextlib import AbstractContextManager, nullcontext
from datetime import datetime, timedelta, timezone
from enum import Enum
from time import sleep
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    NamedTuple,
    Optional,
    Protocol,
    Union,
    cast,
)
from urllib.parse import parse_qs, urlencode, urlparse, urlunparse
from zoneinfo import ZoneInfoNotFoundError

from apscheduler.events import (
    EVENT_JOB_ERROR,
    EVENT_JOB_EXECUTED,
    EVENT_JOB_MAX_INSTANCES,
    EVENT_JOB_MISSED,
)
from apscheduler.job import Job as JobObj
from apscheduler.jobstores.base import ConflictingIdError, JobLookupError
from apscheduler.jobstores.memory import MemoryJobStore
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.base import BaseTrigger
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.date import DateTrigger
from apscheduler.triggers.interval import IntervalTrigger
from apscheduler.util import ZoneInfo, obj_to_ref
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, ValidationError
from sqlalchemy import MetaData, create_engine, inspect, or_, select

from backend.api.features.experts.models import ExpertRoutine
from backend.api.features.onboarding_dump.retention import (
    RecordingPurgeResult,
    purge_expired_recordings,
)
from backend.api.features.onboarding_dump.storage import RECORDING_PURGE_INTERVAL
from backend.api.org_rollout import (
    RefusalReason,
    background_start_refusal,
    count_refused_background_start,
)
from backend.copilot.active_turns import ConcurrentTurnLimitError, SessionNotIdle
from backend.copilot.at_reset import (
    AT_RESET_JOB_NAMES,
    AtResetKind,
    FireVerdict,
    at_reset_schedule_id,
    fire_verdict,
    load_at_reset_chat,
)
from backend.copilot.at_reset_lock import at_reset_job_lock
from backend.copilot.background_delivery import reconcile_background_subtasks
from backend.copilot.config import CopilotLlmAuthProvider
from backend.copilot.continuation import RESUMED_AT_RESET_NOTE
from backend.copilot.credential_selection import CredentialPins
from backend.copilot.db import PaginatedMessages
from backend.copilot.dream.deadline import bridge_timeout
from backend.copilot.dream.scheduling import (
    COMMUNITY_REBUILD_JOB_PREFIX,
    DREAM_SYSTEM_JOBS,
    NIGHTLY_BATCH_JOB_PREFIX,
    SKILL_LEARNING_JOB_PREFIX,
    DreamSystemJob,
    dream_system_job,
    jobs_for,
)
from backend.copilot.dream.scope_crons import (
    forget_registration,
    log_community_outcome,
    log_nightly_outcome,
    memory_job_kwargs,
    memory_job_result,
    memory_job_skipped,
    memory_scope_may_fire,
    nightly_error_parts,
    record_scope_run,
)
from backend.copilot.dream.scope_jobs import scope_label
from backend.copilot.dream.scope_reconcile import (
    RECONCILE_INTERVAL_MINUTES,
    RECONCILED_SUFFIX,
    ListedCron,
    reconcile,
)
from backend.copilot.executor.utils import ScheduledTurnOrigin
from backend.copilot.graphiti.scope import MemoryScope
from backend.copilot.limit_tracking import (
    track_chat_blocked,
    track_turn_cap,
    track_turn_refusal,
)
from backend.copilot.model import (
    ChatSessionInfo,
    create_chat_session,
    get_chat_session,
    get_chat_session_metadata,
)
from backend.copilot.optimize_blocks import optimize_block_descriptions
from backend.copilot.permissions import (
    ALL_TOOL_NAMES,
    CopilotPermissions,
    routine_disabled_tools,
)
from backend.copilot.scheduled_chats.notices import (
    SkippedRun,
    post_notice,
    schedule_title,
    skip_notice,
)
from backend.copilot.session_file_sweep import refusal as session_file_sweep_refusal
from backend.copilot.session_file_sweep import sweep_session_files
from backend.copilot.session_permissions import resolve_session_permissions
from backend.copilot.transports import resolve_default_chat_route
from backend.copilot.turn_queue import TurnRefusal, turn_refusal
from backend.data.api_activity import no_plan_report_enabled
from backend.data.db_accessors import LiveResourceAccessRevoked, experts_db
from backend.data.entitlement import org_plan_has_ended
from backend.data.execution import ExecutionTrigger, GraphExecutionWithNodes
from backend.data.expert_workflow_lock import (
    CREATE_LEASE_WAIT_SECONDS,
    active_installation,
    lease_held,
    workflow_creation_lock,
    workflow_trigger_lock,
)
from backend.data.memory_schedule import ScopeRunKind
from backend.data.model import CredentialsMetaInput, GraphInput
from backend.data.redis_client import get_redis_async
from backend.data.schedule import MAX_SCHEDULE_NAME_LENGTH, normalize_schedule_name
from backend.data.user import is_user_refused
from backend.executor import schedule_events, schedule_skips
from backend.executor import utils as execution_utils
from backend.executor.jobstore import (
    WRITE_TIMEOUT,
    ResilientSQLAlchemyJobStore,
    UnreadableJobError,
    limited_reads,
    stored_job,
    write_job_if_unchanged,
)
from backend.executor.schedule_index import ScheduleIndex, ScheduleIndexEntry
from backend.executor.schedule_skip_notice import (
    NoticeState,
    RunsSkipped,
)
from backend.executor.scheduler_models import REMOVING_INSTALL as _REMOVING_INSTALL
from backend.executor.scheduler_models import WORKFLOW_REMOVAL as _WORKFLOW_REMOVAL
from backend.executor.scheduler_models import CopilotTurnJobArgs as CopilotTurnJobArgs
from backend.executor.scheduler_models import CopilotTurnJobInfo as CopilotTurnJobInfo
from backend.executor.scheduler_models import (
    GraphExecutionJobArgs as GraphExecutionJobArgs,
)
from backend.executor.scheduler_models import (
    GraphExecutionJobInfo as GraphExecutionJobInfo,
)
from backend.executor.scheduler_models import ScheduleInfo as ScheduleInfo
from backend.executor.scheduler_models import (
    WorkflowRemovalReceipt,
    _next_run_time_iso,
    _timezone_from_job,
)
from backend.executor.scheduler_shutdown import StopSafeBackgroundScheduler
from backend.executor.team_routines import start_due_team_routines
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.monitoring import (
    flush_matured_alerts,
    report_block_error_rates,
    report_execution_accuracy_alerts,
    report_late_executions,
    report_orphaned_auth_identities,
    report_stalled_account_erasures,
    send_due_briefings,
)
from backend.monitoring.instrumentation import SCHEDULER_JOBS
from backend.monitoring.no_plan_activity_monitor import report_no_plan_api_activity
from backend.notifications.alert_causes import ScheduleSkippedAlertRef
from backend.notifications.push.expo_sender import check_receipts
from backend.util import product_analytics, tracing
from backend.util.clients import (
    get_database_manager_async_client,
    get_database_manager_client,
    get_scheduler_client,
)
from backend.util.cloud_storage import cleanup_expired_files_async
from backend.util.cron import check_cron_fires, validate_cron
from backend.util.exceptions import (
    BlockDisabledError,
    ConflictError,
    ExpertNotFoundError,
    ExpertPrivateTenancyNotFoundError,
    ExpertRunPausedError,
    GraphNotFoundError,
    GraphNotInLibraryError,
    GraphValidationError,
    NotAuthorizedError,
    NotFoundError,
    ScheduleCreatorAccessRevoked,
    ScheduleLimitError,
    UserBannedError,
    UserPaywalledError,
)
from backend.util.json import dumps as json_dumps
from backend.util.logging import PrefixFilter
from backend.util.process import freeze_startup_heap
from backend.util.retry import func_retry
from backend.util.service import (
    AppService,
    AppServiceClient,
    UnhealthyServiceError,
    endpoint_to_async,
    expose,
)
from backend.util.settings import Config
from backend.util.timezone_utils import check_timezone_length

if TYPE_CHECKING:
    from backend.blocks._base import AnyBlockSchema
    from backend.copilot.dream.community_sweep import ExpertStatusLookup, SweepReport
    from backend.copilot.dream.nightly_batch import NightlyBatchResult


def _extract_schema_from_url(database_url) -> tuple[str, str]:
    """
    Extracts the schema from the DATABASE_URL and returns the schema and cleaned URL.
    """
    parsed_url = urlparse(database_url)
    query_params = parse_qs(parsed_url.query)

    # Extract the 'schema' parameter
    schema_list = query_params.pop("schema", None)
    schema = schema_list[0] if schema_list else "public"

    # Reconstruct the query string without the 'schema' parameter
    new_query = urlencode(query_params, doseq=True)
    new_parsed_url = parsed_url._replace(query=new_query)
    database_url_clean = str(urlunparse(new_parsed_url))

    return schema, database_url_clean


def _platform_database() -> tuple[str, str]:
    """Schema and URL of the platform database, for the expert installation
    checks a create or resume makes there.

    Raises:
        RuntimeError: ``DIRECT_URL`` is not set.
    """
    direct_url = os.getenv("DIRECT_URL")
    if not direct_url:
        raise RuntimeError(
            "DIRECT_URL is not set; the Scheduler needs it to check an "
            "expert's installed workflows"
        )
    return _extract_schema_from_url(direct_url)


logger = logging.getLogger(__name__)
logger.addFilter(PrefixFilter("[Scheduler]"))
apscheduler_logger = logger.getChild("apscheduler")
apscheduler_logger.addFilter(PrefixFilter("[Scheduler] [APScheduler]"))

config = Config()

# Timeout constants
SCHEDULER_OPERATION_TIMEOUT_SECONDS = 300  # 5 minutes for scheduler operations
# Less than the five minutes between two rounds.
RESUME_ANSWERED_RUNS_TIMEOUT_SECONDS = 4 * 60
# As many as start at once, each at its own limit.
TEAM_ROUTINES_TIMEOUT_SECONDS = 10 * 60
SESSION_FILE_SWEEP_TIMEOUT_SECONDS = 30 * 60
# A notice's write that loses its compare-and-set to another process's write
# reads the job again and decides again, this many times in all.
_RUNS_SKIPPED_WRITE_ATTEMPTS = 3
# How long each statement of a notice's write (its two reads and the write)
# may wait for a lock another transaction holds, or run, on PostgreSQL. It
# holds this process's jobstore lock meanwhile, which every pause, resume,
# edit and tick here waits on; a statement that waits this out raises, and
# so ends the write. The send check's reads of the notices take it too.
_RUNS_SKIPPED_WRITE_TIMEOUT_SECONDS = 5
# How long the check of skipped-runs alerts waits on the database for the runs
# their schedules started since: well inside the alert engine's own limit.
_RUN_LOOKUP_TIMEOUT_SECONDS = 5
# Dream / nightly / community-rebuild operations call into OpenRouter
# with 50K-token prompts and FalkorDB-backed Leiden passes that
# legitimately take >5 min. Match the dream lock's 30 min TTL so the
# future resolves before the lock expires under the dream pass.
SCHEDULER_DREAM_OPERATION_TIMEOUT_SECONDS = 1800


# The Stripe tier sweep pages through every active subscription, so it needs a
# generous ceiling relative to the per-op default.
STRIPE_RECONCILE_TIMEOUT_SECONDS = 1800  # 30 minutes
# The paid top-up job lists payments for each customer with an inactive top-up;
# there are few, and it must end well before its next run.
TOP_UP_RECONCILE_TIMEOUT_SECONDS = 600
# The trial last-call pass makes one Stripe round trip per due trial; give it
# the same ceiling so a slow pass cannot overlap the next hourly one.
TRIAL_LAST_CALL_TIMEOUT_SECONDS = 1800

# The memory cron reconcile reads every registry row; it must finish well
# inside its own interval (``scope_reconcile.RECONCILE_INTERVAL_MINUTES``).
# Its listing of the dream-system crons runs inside that ceiling, and the
# database stops that query at its own limit: cancelling the wait leaves
# the thread running.
MEMORY_CRON_RECONCILE_TIMEOUT_SECONDS = 20 * 60
MEMORY_CRON_LISTING_TIMEOUT_SECONDS = 60
# Each of the reconcile's jobstore writes gives up after this on a row another
# transaction holds (``jobstore.WRITE_TIMEOUT``), failing only its scope.
MEMORY_CRON_WRITE_TIMEOUT_SECONDS = 10
_MEMORY_CRON_RECONCILE_JOB_ID = "reconcile_memory_scope_crons"
# The hourly community sweep ends before its next run is due.
COMMUNITY_SWEEP_TIMEOUT_SECONDS = 55 * 60
_COMMUNITY_SWEEP_JOB_ID = "rebuild_due_communities"
# Job ids read per query while the sweep removes the old per-scope crons.
COMMUNITY_CRON_REMOVAL_BATCH = 1000


def job_listener(event):
    """Logs job execution outcomes for better monitoring."""
    if event.exception:
        logger.warning(
            f"Job {event.job_id} failed: {type(event.exception).__name__}: {event.exception}"
        )
    else:
        logger.info(f"Job {event.job_id} completed successfully.")


def job_missed_listener(event):
    """Logs when jobs are missed due to scheduling issues."""
    logger.warning(
        f"Job {event.job_id} was missed at scheduled time {event.scheduled_run_time}. "
        f"This can happen if the scheduler is overloaded or if previous executions are still running."
    )


def job_max_instances_listener(event):
    """Logs when jobs hit max instances limit."""
    logger.warning(
        f"Job {event.job_id} execution was SKIPPED - max instances limit reached. "
        f"Previous execution(s) are still running. "
        f"Consider increasing max_instances or check why previous executions are taking too long."
    )


_event_loop: asyncio.AbstractEventLoop | None = None
_event_loop_thread: threading.Thread | None = None

# The running Scheduler service instance, so module-level job functions
# (which APScheduler pickles by reference) can reach instance state — the
# same in-process shortcut the event-loop globals above provide.
_scheduler_instance: "Scheduler | None" = None


def reconcile_schedule_index():
    """Daily system task: rebuild the schedule index from the jobstore.

    Heals rows missed by best-effort writes and clears rows left behind by
    fired one-shots that only APScheduler's auto-removal saw.
    """
    if _scheduler_instance is None:
        logger.warning("Schedule index reconcile skipped: scheduler not running")
        return
    _scheduler_instance._reconcile_schedule_index()


def deliver_background_subtasks() -> None:
    """Keep max_instances guarding the sweep until reconciliation finishes."""
    run_async(reconcile_background_subtasks(), timeout=None)


@func_retry
def get_event_loop():
    """Get the shared event loop."""
    if _event_loop is None:
        raise RuntimeError("Event loop not initialized. Scheduler not started.")
    return _event_loop


def run_async(
    coro,
    timeout: float | None = SCHEDULER_OPERATION_TIMEOUT_SECONDS,
    *,
    cancel_on_timeout: bool = False,
):
    """Run a coroutine in the shared event loop and wait for completion.

    A ``TimeoutError`` does not prove the operation had no effect: it may
    have finished just as the wait ended, or be past a write it cannot take
    back. By default the coroutine is left running after a timeout.
    ``cancel_on_timeout`` requests its cancellation (requested, not awaited:
    it stops at its next await, possibly after this returns); only callers
    whose coroutine is safe to stop anywhere pass it, such as the memory
    registry bridges. Graph dispatch is not: ``_add_graph_execution``
    creates the execution row before its remaining lookups, and cancelled
    there it leaves that row INCOMPLETE, never published or failed. Making
    it cancellation-safe is the follow-up that would let the default flip.
    """
    loop = get_event_loop()
    future = asyncio.run_coroutine_threadsafe(coro, loop)
    try:
        return future.result(timeout=timeout)
    except concurrent.futures.TimeoutError:
        if cancel_on_timeout:
            future.cancel()
        logger.warning(
            f"Async operation timed out after {timeout}s; "
            + ("cancellation requested" if cancel_on_timeout else "not cancelled")
        )
        raise
    except Exception as e:
        logger.warning(f"Async operation failed: {type(e).__name__}: {e}")
        raise


def execute_graph(**kwargs):
    """Execute graph in the shared event loop and wait for completion."""
    # Wait for completion to ensure job doesn't exit prematurely
    run_async(_execute_graph(**kwargs))


async def _execute_graph(**kwargs):
    args = GraphExecutionJobArgs(**kwargs)
    start_time = asyncio.get_event_loop().time()
    db = get_database_manager_async_client()
    try:
        if not args.organization_id and args.team_id is None:
            resolved_scope = (
                await db.resolve_private_expert_tenancy(
                    args.user_id,
                    args.expert_id,
                )
                if args.expert_id is not None
                else await db.resolve_unique_library_agent_scope(
                    args.user_id,
                    args.graph_id,
                    args.graph_version,
                )
            )
            if resolved_scope is None:
                logger.warning(
                    "Skipping legacy scheduled graph %s because its tenant "
                    "is not uniquely attributable",
                    args.graph_id,
                )
                return
            args.organization_id, args.team_id = resolved_scope
        if not await db.has_live_resource_access(
            args.user_id,
            args.organization_id,
            args.team_id,
            "execute",
        ):
            logger.warning(
                "Skipping scheduled graph %s because its org/team access is inactive",
                args.graph_id,
            )
            return
        reason = await background_start_refusal(
            args.user_id, args.organization_id, args.team_id
        )
        if reason is not None:
            count_refused_background_start("schedule", reason)
            # Kept, not failed: the next tick asks again, so the schedule runs
            # once organizations are on for its owner again.
            logger.info(
                "Skipping scheduled graph %s in org %s: organizations aren't on "
                "for its owner (%s); the next tick asks again",
                args.graph_id,
                args.organization_id,
                reason,
            )
            return
        if await _paused_for_an_ended_plan(args):
            return
        logger.info(f"Executing recurring job for graph #{args.graph_id}")
        graph_exec: GraphExecutionWithNodes = await execution_utils.add_graph_execution(
            user_id=args.user_id,
            graph_id=args.graph_id,
            graph_version=args.graph_version,
            inputs=args.input_data,
            graph_credentials_inputs=args.input_credentials,
            organization_id=args.organization_id,
            team_id=args.team_id,
            expert_id=args.expert_id,
            trigger=ExecutionTrigger.SCHEDULE,
            trigger_ref=args.schedule_id,
            schedule_id=args.schedule_id,
        )
        await schedule_skips.note_run_started(args)
        await db.increment_onboarding_runs(args.user_id)
        product_analytics.track_schedule_fired(
            user_id=args.user_id,
            schedule_id=args.schedule_id,
            target=product_analytics.schedule_target(
                expert_id=args.expert_id, is_copilot_turn=False
            ),
            expert_id=args.expert_id,
            graph_id=args.graph_id,
            graph_exec_id=graph_exec.id,
        )
        elapsed = asyncio.get_event_loop().time() - start_time
        logger.info(
            f"Graph execution started with ID {graph_exec.id} for graph {args.graph_id} "
            f"(took {elapsed:.2f}s to create and publish)"
        )
        if elapsed > 10:
            logger.warning(
                f"Graph execution {graph_exec.id} took {elapsed:.2f}s to create/publish - "
                f"this is unusually slow and may indicate resource contention"
            )
    except GraphNotFoundError as e:
        await _handle_graph_not_available(e, args, start_time)
    except GraphNotInLibraryError as e:
        await _handle_graph_not_available(e, args, start_time)
    except GraphValidationError as e:
        if e.credentials_lookup_failed:
            # The owner's keys couldn't be read, so none is known to be
            # unusable: the run fails this attempt as any other error does,
            # and the next tick tries again. Telling the owner to fix a key
            # here would be wrong about one that works.
            _log_failed_run(args, start_time, e)
        else:
            # A removed key or inputs that no longer pass: kept, like the
            # skips below, and its owner is told once (#17245).
            await schedule_skips.skip_invalid_run(args, e)
    except BlockDisabledError as e:
        await schedule_skips.skip_run_of_disabled_step(args, e)
    except ExpertRunPausedError as e:
        # Expected while an expert is paused (budget/archive): skip quietly;
        # the schedule stays registered for one-click resume.
        logger.info(f"Skipping scheduled run for graph #{args.graph_id}: {e}")
    except UserPaywalledError as e:
        # Expected while the owner has no subscription: skip quietly. The
        # schedule stays registered so it resumes on its own once they
        # subscribe, and a recurring tick is not an error worth paging on.
        # The refusal's words are for a person, so the log names its reason.
        logger.info(
            f"Skipping scheduled run for graph #{args.graph_id} in org "
            f"{args.organization_id}: refused ({e.reason or 'paywalled'})"
        )
    except UserBannedError as e:
        # Kept registered, so the schedule resumes if the ban is lifted.
        logger.info(f"Skipping scheduled run for graph #{args.graph_id}: {e}")
    except ExpertPrivateTenancyNotFoundError:
        # Graph schedules are recurring, so the next cron tick is the retry.
        logger.warning(
            f"Skipping scheduled expert run for graph #{args.graph_id}: "
            "expert workspace unavailable; next schedule tick will retry"
        )
    except ExpertNotFoundError:
        # The schedule can outlive an archived, deleted, or no-longer-private
        # expert. Keep it registered for recovery without logging an error on
        # every tick.
        logger.info(
            f"Skipping scheduled expert run for graph #{args.graph_id}: "
            "expert unavailable"
        )
    except NotAuthorizedError:
        logger.warning(
            "Skipping scheduled graph %s because execution access was revoked",
            args.graph_id,
        )
    except Exception as e:
        _log_failed_run(args, start_time, e)


async def _paused_for_an_ended_plan(args: "GraphExecutionJobArgs") -> bool:
    """Whether the schedule's organization is read-only, its plan ended.

    Paused, not failed: no run is created, and the schedule fires again by
    itself once the plan is extended or replaced. A plan that can't be read
    lets the run through, as the turn queue and the HTTP gate do: a recurring
    schedule has no retry of its own within its tick, and the run's own
    entitlement check (``add_graph_execution``) reads the plan again and
    refuses one that has ended.
    """
    try:
        ended = await org_plan_has_ended(args.organization_id)
    except Exception as exc:
        logger.warning(
            f"Could not read whether the plan of org {args.organization_id} "
            f"ended; schedule {args.schedule_id} runs: {exc}"
        )
        return False
    if ended:
        logger.info(
            f"Schedule {args.schedule_id} of graph #{args.graph_id} is paused: "
            f"the plan of org {args.organization_id} has ended"
        )
    return ended


def _log_failed_run(
    args: "GraphExecutionJobArgs", start_time: float, error: Exception
) -> None:
    elapsed = asyncio.get_event_loop().time() - start_time
    logger.error(
        f"Error executing graph {args.graph_id} after {elapsed:.2f}s: "
        f"{type(error).__name__}: {error}"
    )


def execute_held_wake(user_id: str, session_id: str):
    """Start the turn that carries a chat's answered cards."""
    # Deferred: the gate package imports this module (``gate/references.py``).
    from backend.copilot.gate.held import wake

    run_async(wake(user_id, session_id))


def execute_copilot_turn(**kwargs):
    """Enqueue a copilot turn on the executor queue and wait for completion.

    APScheduler dispatches scheduled copilot-turn jobs here. ``kwargs``
    is the serialized form of :class:`CopilotTurnJobArgs`.
    """
    run_async(_execute_copilot_turn(**kwargs))


async def _expert_scope_status(
    user_id: str, expert_id: str
) -> Literal["active", "archived", "paused", "missing", "unavailable"]:
    """Resolve an expert schedule's owner/lifecycle state without guessing.

    Mirrors ``enforce_expert_run_budget``'s gate: ``archived`` and ``paused``
    (``schedulesPausedAt`` — set by a manual pause or a budget breach) both
    block the firing, but reversibly, so the schedule must survive them.
    ``missing`` means the row is truly gone (deleted, or a wrong-owner
    probe): the strict lookup misses AND a lenient existence check (which
    ignores visibility/archive state) misses too — the only state allowed
    to delete the schedule. An expert that still exists but is hidden from
    the strict lookup (no longer PRIVATE) maps to ``unavailable`` so the
    schedule survives for recovery; ``unavailable`` also covers a
    transient DB/RPC failure for the same reason."""
    try:
        expert = await experts_db().get_expert(
            user_id, expert_id, include_workflows=False, include_archived=True
        )
        if expert is None:
            # The strict lookup hides non-PRIVATE experts. Only true
            # deletion may delete the schedule, so rule it out with the
            # visibility-blind existence check before returning "missing".
            if await experts_db().expert_row_exists(user_id, expert_id):
                return "unavailable"
            return "missing"
    except Exception:
        logger.warning(
            "Could not validate expert scope %s for scheduled copilot turn",
            expert_id[:12],
            exc_info=True,
        )
        return "unavailable"
    if expert.is_archived:
        return "archived"
    if expert.schedules_paused_at is not None:
        return "paused"
    return "active"


async def _skip_inactive_expert_scope(
    args: "CopilotTurnJobArgs",
    status: Literal["archived", "paused", "missing", "unavailable"],
) -> None:
    """Shared skip path for a firing whose expert scope is not active.

    Only ``missing`` deletes the schedule: archive, pause, and a visibility
    change are reversible, and copilot-turn schedules have no persisted
    cadence to revive from, so they must outlive all three. A transient
    lookup failure re-schedules a one-shot because APScheduler drops it
    after the fire regardless."""
    logger.warning(
        "Copilot turn schedule %s skipped — expert scope %s is %s",
        args.schedule_id,
        (args.expert_id or "?")[:12],
        status,
    )
    if status == "missing":
        await _self_delete_copilot_turn_schedule(args)
    elif status == "unavailable" and args.run_at is not None:
        await _reschedule_one_shot_after_expert_unavailable(args)


async def schedule_turn(
    *,
    session_id: str,
    user_id: str,
    turn_id: str,
    message: str,
    tool_call_id: str,
    tool_name: str,
    is_user_message: bool,
    organization_id: str | None,
    team_id: str | None,
    llm_auth_provider: CopilotLlmAuthProvider,
    llm_credential_id: str | None,
    unattended: bool = False,
    credential_pins: CredentialPins | None = None,
    permissions: CopilotPermissions | None = None,
    scheduled: ScheduledTurnOrigin | None = None,
) -> bool:
    return await get_database_manager_async_client().schedule_turn_if_live(
        session_id=session_id,
        user_id=user_id,
        turn_id=turn_id,
        message=message,
        tool_call_id=tool_call_id,
        tool_name=tool_name,
        is_user_message=is_user_message,
        organization_id=organization_id,
        team_id=team_id,
        llm_auth_provider=llm_auth_provider,
        llm_credential_id=llm_credential_id,
        unattended=unattended,
        credential_pins=credential_pins,
        permissions=permissions,
        scheduled=scheduled,
    )


class _RoutineDeleted(Exception):
    """The job names a routine whose row is gone."""


async def _routine_for_turn(args: "CopilotTurnJobArgs") -> ExpertRoutine | None:
    """Load the routine behind this job, if it is one.

    A failed lookup returns ``None`` and the routine turn is skipped. It must
    never fall back to an account-wide chat without its durable provenance.
    A lookup that answers with no row raises ``_RoutineDeleted``: the routine
    was removed, so its job must not run at all.
    """
    if args.routine_id is None:
        return None
    try:
        routine = await experts_db().get_routine(args.routine_id)
    except Exception:
        logger.warning(
            "Could not load routine %s for scheduled turn %s; "
            "skipping the turn without its saved ownership",
            args.routine_id[:12],
            args.schedule_id,
            exc_info=True,
        )
        return None
    if routine is None:
        raise _RoutineDeleted(args.routine_id)
    return routine


# Switching a routine on makes its jobs, then writes their ids on its row. A job
# due in between waits for the row, up to ten seconds, before it is judged; one
# older than this was named by its row or never will be.
_NEW_ROUTINE_JOB = timedelta(minutes=2)
_ROUTINE_ROW_RECHECKS = 5
_ROUTINE_ROW_RECHECK_SECONDS = 2


async def _settled_routine_for_turn(
    args: "CopilotTurnJobArgs",
) -> ExpertRoutine | None:
    """`_routine_for_turn`, read again while a job just made waits for its
    routine's row to name it."""
    routine = await _routine_for_turn(args)
    for _ in range(_ROUTINE_ROW_RECHECKS):
        if routine is None or _runs_on(routine, args) or not _is_new_routine_job(args):
            break
        await asyncio.sleep(_ROUTINE_ROW_RECHECK_SECONDS)
        routine = await _routine_for_turn(args)
    return routine


def _runs_on(routine: ExpertRoutine, args: "CopilotTurnJobArgs") -> bool:
    """Whether the routine is on and this job is one it runs on now. A job
    from before jobs kept their id, or a row read through a server that
    doesn't send the ids, can't be told apart, so it counts."""
    if not routine.enabled:
        return False
    # A retry runs under a new id; the row holds the first one's.
    job_id = args.routine_schedule_id or args.schedule_id
    return (
        job_id is None or routine.schedule_ids is None or job_id in routine.schedule_ids
    )


def _is_new_routine_job(args: "CopilotTurnJobArgs") -> bool:
    return (
        args.created_at is not None
        and datetime.now(timezone.utc) - args.created_at < _NEW_ROUTINE_JOB
    )


async def _in_personal_default_team(
    args: "CopilotTurnJobArgs",
) -> "CopilotTurnJobArgs":
    """A turn saved at its personal organization's org-home runs in that
    organization's default team, where migration 20261104140000 moved its
    chat. Compared as saved, the chat would read as moved elsewhere: the
    schedule would delete itself, or skip every run into a fresh chat."""
    if args.organization_id is None or args.team_id is not None:
        return args
    db = get_database_manager_async_client()
    personal_org_id, default_team_id = await db.get_user_default_team(args.user_id)
    if personal_org_id != args.organization_id or default_team_id is None:
        return args
    return args.model_copy(update={"team_id": default_team_id})


def _routine_turn_permissions(routine: ExpertRoutine | None) -> CopilotPermissions:
    """The capability filter a routine's turn runs under.

    Every routine turn gets one, even a fully granted one: no routine may
    schedule more of itself, because nobody is watching this turn read the page
    that might ask it to. Passing ``None`` would mean "whatever the session
    allows", and the point of this object is that the decision is made here, at
    the boundary, and is visible in the job.

    A routine loaded as ``None`` — the row is gone, or the lookup failed — is
    treated as ungranted, which is the right way to be wrong.
    """
    granted = routine is not None and routine.grants_credentials
    return CopilotPermissions(tools=sorted(routine_disabled_tools(granted=granted)))


def _scheduled_turn_permissions(
    args: "CopilotTurnJobArgs", routine: ExpertRoutine | None
) -> CopilotPermissions | None:
    """The filter a fire runs under: the scheduling turn's, kept with the job,
    and a routine's own on top of it."""
    if args.routine_id is None:
        return args.permissions
    own = _routine_turn_permissions(routine)
    if args.permissions is None:
        return own
    allowed = args.permissions.effective_allowed_tools(ALL_TOOL_NAMES)
    # Both as one deny-list: an allow-list left empty would read as no filter.
    return args.permissions.model_copy(
        update={
            "tools": sorted((ALL_TOOL_NAMES - allowed) | set(own.tools)),
            "tools_exclude": True,
        }
    )


async def _execute_copilot_turn(**kwargs):
    organization_scope_was_persisted = "organization_id" in kwargs
    team_scope_was_persisted = "team_id" in kwargs
    expert_scope_was_persisted = "expert_id" in kwargs
    args = await _in_personal_default_team(CopilotTurnJobArgs(**kwargs))
    if args.purpose != "followup":
        await _execute_at_reset_turn(args, args.purpose)
        return
    try:
        routine = await _settled_routine_for_turn(args)
    except _RoutineDeleted:
        # Deleting a routine removes its jobs first, but a job an earlier
        # switch-off could not delete is no longer on the row, so it outlives
        # the delete. With no row there is nothing left that should run.
        logger.info(
            "Copilot turn schedule %s skipped — its routine was deleted; "
            "removing the schedule that outlived it",
            args.schedule_id,
        )
        await _best_effort_unschedule(
            args.schedule_id, args.user_id, reason="routine deleted"
        )
        return
    if args.routine_id is not None and routine is None:
        # The next tick reads it again; a one-shot has none, so it gets one.
        if args.run_at is not None:
            await _reschedule_one_shot_after_routine_unreadable(args)
        return
    if routine is not None and routine.expert_id is None:
        if (
            routine.user_id != args.user_id
            or not routine.organization_id
            or (
                args.organization_id is not None
                and args.organization_id != routine.organization_id
            )
            or (args.team_id is not None and args.team_id != routine.team_id)
            or args.expert_id is not None
        ):
            logger.warning("Skipping routine schedule with mismatched saved ownership")
            return
        args = args.model_copy(
            update={
                "organization_id": routine.organization_id,
                "team_id": routine.team_id,
            }
        )
        organization_scope_was_persisted = True
        team_scope_was_persisted = True
        expert_scope_was_persisted = True
    if routine is not None and not _runs_on(routine, args):
        if _is_new_routine_job(args):
            # Its row may still be on its way; the next fire settles it. A
            # one-shot has no next fire, so it gets one.
            logger.warning(
                "Copilot turn schedule %s skipped — routine %s does not name it yet",
                args.schedule_id,
                routine.id[:12],
            )
            if args.run_at is not None:
                await _reschedule_one_shot_before_its_routine_names_it(args)
            return
        # Deleting a routine's jobs is best effort — the scheduler can refuse,
        # and a spent one-shot's row outlives its job either way. So "off" has
        # to mean something at fire time too, or a job that survived being
        # switched off keeps running work its owner stopped. Switched on again
        # since, the routine names its new jobs, and the old one would run its
        # old prompt beside them. This is the fire-time lookup
        # ``delete_routine_schedules`` defers to.
        logger.info(
            "Copilot turn schedule %s skipped — routine %s no longer runs on it; "
            "removing the schedule that outlived it",
            args.schedule_id,
            routine.id[:12],
        )
        await _self_delete_copilot_turn_schedule(args)
        return
    # A THREAD routine keeps one durable conversation: null until its first
    # fire mints it, reused by every fire after. Resolving it here means the
    # second fire takes the existing-session branch below and inherits that
    # branch's ownership and scope re-validation for free.
    if routine is not None and routine.session_id is not None:
        args = args.model_copy(update={"session_id": routine.session_id})
    start_time = asyncio.get_event_loop().time()
    db = get_database_manager_async_client()
    try:
        if not await db.has_live_resource_access(
            args.user_id,
            args.organization_id,
            args.team_id,
            "execute",
        ):
            logger.warning(
                "Skipping Copilot schedule %s because its org/team access is inactive",
                args.schedule_id,
            )
            return
        if await _organizations_refuse(args):
            return
        if args.organization_id is not None:
            # Organizations on again: switched off later, its 90 days start
            # over. A turn saved without a scope isn't asked until its chat's
            # is recovered, below, so its count stands until then.
            args = args.model_copy(update={"rollout_wait_count": 0})
        # Resolve the target session.  ``session_id=None`` means "fire into
        # a fresh chat" — create one now so the user has somewhere visible
        # for the scheduled message to land.  For an explicit session_id
        # we still verify it exists and remains in the scope captured when
        # the schedule was created. The user may have deleted the chat, and
        # stale or tampered scope data must not route a turn into another
        # persona's memory. Self-clean either invalid schedule.
        if args.session_id is None:
            if not expert_scope_was_persisted:
                logger.info(
                    "Copilot turn schedule %s predates persisted memory scope; "
                    "preserving its legacy Otto behavior",
                    args.schedule_id,
                )
            if args.expert_id is not None:
                expert_status = await _expert_scope_status(args.user_id, args.expert_id)
                if expert_status != "active":
                    await _skip_inactive_expert_scope(args, expert_status)
                    return
            llm_auth_provider, llm_credential_id = await resolve_default_chat_route(
                args.user_id, organization_id=args.organization_id
            )
            admitted = await _admit_scheduled_turn(
                args, llm_auth_provider, routine, args.organization_id
            )
            if admitted is None:
                return
            args = admitted
            new_session = await create_chat_session(
                args.user_id,
                dry_run=False,
                organization_id=args.organization_id,
                team_id=args.team_id,
                expert_id=args.expert_id,
                # The message this fires is model-authored — the scheduling
                # turn wrote it, not the user. Without this the fresh session
                # defaults to "interactive" and schedule_followup becomes a
                # way to reach the staffing tools with nobody watching.
                origin="automation",
                # Model-authored or not, it still runs on the connection the
                # user chose — a scheduled turn should not quietly bill to a
                # different one than the chat it follows up on.
                llm_auth_provider=llm_auth_provider,
                llm_credential_id=llm_credential_id,
            )
            if args.expert_id and new_session.expert_id is None:
                # The scope check above passed, so the expert was archived or
                # deleted in the window before creation. `create_chat_session`
                # drops the attribution rather than failing, which would run an
                # expert's follow-up in Otto memory scope — fail closed
                # instead. Skip without deleting: archive is reversible, and
                # this window can't tell it apart from deletion. The next
                # firing's scope check routes authoritatively (missing →
                # delete, archived/paused → keep skipping).
                logger.warning(
                    f"Copilot turn schedule {args.schedule_id} skipped — expert "
                    f"{args.expert_id[:12]} stopped being active/owned while the "
                    f"session was being created"
                )
                return
            target_session_id = new_session.session_id
            target_session = new_session
            if (
                new_session.organization_id,
                new_session.team_id,
                new_session.expert_id,
            ) != (args.organization_id, args.team_id, args.expert_id):
                logger.warning(
                    "Copilot turn schedule %s created a session outside its "
                    "persisted scope; skipping dispatch",
                    args.schedule_id,
                )
                return
            if routine is not None and routine.session_mode == "THREAD":
                # First fire of a THREAD routine: remember the conversation so
                # every later fire continues it instead of leaving a trail of
                # one-message chats. Best effort — losing this costs a thread,
                # not a run, and the next fire mints a fresh one.
                try:
                    await experts_db().record_routine_thread(
                        routine.id, target_session_id
                    )
                except Exception:
                    logger.warning(
                        "Could not record thread %s on routine %s",
                        target_session_id[:12],
                        routine.id[:12],
                        exc_info=True,
                    )
            # Nothing can be forged in a chat that has never existed before:
            # its ``origin="automation"`` refuses the staffing tools outright,
            # so no proposal can be parked here to approve. Persist the opener
            # as the user turn so the fresh session still gets a title and the
            # first-turn user context.
            persist_as_user_turn = True
            logger.info(
                f"Copilot turn schedule {args.schedule_id} creating fresh "
                f"session {target_session_id[:12]} (sentinel session_id=None)"
            )
        else:
            session = await get_chat_session(args.session_id, args.user_id)
            # A reset evicts the cached chat only best-effort, so a stale copy
            # can still say it is open: read whether it is archived from the
            # database instead.
            stored = (
                await get_chat_session_metadata(args.session_id, args.user_id)
                if session is not None
                else None
            )
            if session is None or stored is None or stored.archived_at is not None:
                # An archived chat belongs to an expert that was reset: it is
                # closed, so a follow-up aimed at it retires with it.
                logger.info(
                    f"Copilot turn schedule {args.schedule_id} skipped — session "
                    f"{args.session_id[:12]} no longer exists or is archived; "
                    "removing schedule"
                )
                await _self_delete_copilot_turn_schedule(args)
                return
            scope_mismatch = (
                (
                    organization_scope_was_persisted
                    and session.organization_id != args.organization_id
                )
                or (team_scope_was_persisted and session.team_id != args.team_id)
                or (expert_scope_was_persisted and session.expert_id != args.expert_id)
            )
            if scope_mismatch:
                logger.warning(
                    f"Copilot turn schedule {args.schedule_id} skipped — session "
                    f"{args.session_id[:12]} tenant scope no longer matches the "
                    "persisted schedule scope; removing schedule"
                )
                await _self_delete_copilot_turn_schedule(args)
                return
            scope_updates: dict[str, str | None] = {}
            if not organization_scope_was_persisted:
                scope_updates["organization_id"] = session.organization_id
            if not team_scope_was_persisted:
                scope_updates["team_id"] = session.team_id
            if not expert_scope_was_persisted:
                # Legacy explicit-session jobs predate the scope field. The
                # owned target session is the only authoritative provenance
                # available, so recover from it rather than interpreting the
                # missing field as AutoPilot.
                scope_updates["expert_id"] = session.expert_id
            if scope_updates:
                args = args.model_copy(update=scope_updates)
            # A turn saved without a scope runs in its chat's, recovered just
            # now: asked about that scope here, as any other turn was above.
            if "organization_id" in scope_updates:
                if await _organizations_refuse(args):
                    return
                args = args.model_copy(update={"rollout_wait_count": 0})
            if args.expert_id is not None:
                expert_status = await _expert_scope_status(args.user_id, args.expert_id)
                if expert_status != "active":
                    await _skip_inactive_expert_scope(args, expert_status)
                    return
            admitted = await _admit_scheduled_turn(
                args,
                session.metadata.llm_auth_provider,
                routine,
                session.organization_id,
            )
            if admitted is None:
                return
            args = admitted
            target_session_id = args.session_id
            target_session = session
            # The target may be the user's own interactive Otto chat,
            # where ``origin`` says nothing about who wrote *this* turn. A
            # role="user" row here would raise the confirm watermark
            # ``expert_proposal`` gates on, letting a scheduled follow-up
            # approve the expert change the scheduling turn previewed. The
            # message is model-authored either way, so persist it as one.
            persist_as_user_turn = False

        assert target_session_id is not None
        dispatched = await schedule_turn(
            session_id=target_session_id,
            user_id=args.user_id,
            turn_id=str(uuid.uuid4()),
            message=args.message,
            is_user_message=persist_as_user_turn,
            tool_call_id="scheduled_followup",
            tool_name="schedule_followup",
            # Even when the target is the user's own chat, nobody is there to
            # answer this turn's questions, e.g. which of two accounts to use.
            unattended=True,
            # So the accounts are the ones chosen when the schedule was made.
            credential_pins=_credential_pins_for_turn(args, routine),
            organization_id=target_session.organization_id,
            team_id=target_session.team_id,
            llm_auth_provider=target_session.metadata.llm_auth_provider,
            llm_credential_id=target_session.metadata.llm_credential_id,
            # Per turn, not per session: a PINNED routine fires into a chat the
            # user also drives themselves, and muting the conversation would
            # take capabilities away from the person sitting in it. What is
            # unattended is this turn.
            permissions=_scheduled_turn_permissions(args, routine),
            # Nobody watches a scheduled turn, so the executor alerts when it
            # fails after this dispatch succeeded (SECRT-2799).
            scheduled=ScheduledTurnOrigin(
                schedule_id=args.schedule_id,
                routine_id=args.routine_id,
                cron=args.cron,
            ),
        )
        if routine is not None and routine.run_at is not None:
            # APScheduler drops a one-shot job once it fires, so without this
            # the row would go on describing itself as scheduled for a time
            # that has passed. After dispatch, not before: a turn that never
            # reached the queue has not run.
            try:
                await experts_db().record_routine_fired(routine.id)
            except Exception:
                logger.warning(
                    "Could not mark one-shot routine %s fired",
                    routine.id[:12],
                    exc_info=True,
                )
        product_analytics.track_schedule_fired(
            user_id=args.user_id,
            schedule_id=args.schedule_id,
            target=product_analytics.schedule_target(
                expert_id=args.expert_id, is_copilot_turn=True
            ),
            expert_id=args.expert_id,
            session_id=target_session_id,
        )
        if not dispatched:
            logger.warning(
                "Skipping Copilot schedule %s because execution access was revoked",
                args.schedule_id,
            )
            return
        elapsed = asyncio.get_event_loop().time() - start_time
        logger.info(
            f"Dispatched scheduled copilot turn for session "
            f"{target_session_id[:12]} (took {elapsed:.2f}s)"
        )
    except (ExpertPrivateTenancyNotFoundError, ExpertNotFoundError):
        # ExpertNotFoundError covers the race where the expert is archived,
        # deleted, or loses PRIVATE visibility between the scope pre-check
        # and create_chat_session's own tenancy resolution — same reversible
        # skip as the pre-check: never delete the schedule from this window.
        logger.warning(
            f"Scheduled copilot turn for session {_session_id_label(args)} "
            "skipped because the expert workspace is unavailable"
        )
        if args.run_at is not None:
            await _reschedule_one_shot_after_expert_unavailable(args)
    except ConcurrentTurnLimitError as e:
        track_turn_cap(args.user_id, e, surface="schedule", outcome="refused")
        await _skip_fire_without_slot(args, e)
    except SessionNotIdle as e:
        await _skip_fire_without_slot(args, e)
    except Exception as e:
        elapsed = asyncio.get_event_loop().time() - start_time
        logger.error(
            f"Error dispatching copilot turn for session "
            f"{_session_id_label(args)} after {elapsed:.2f}s: "
            f"{type(e).__name__}: {e}"
        )


async def _in_current_membership(args: "CopilotTurnJobArgs") -> "CopilotTurnJobArgs":
    """Refuse delayed work whose saved resource scope is no longer accessible."""
    if not await get_database_manager_async_client().has_live_resource_access(
        args.user_id, args.organization_id, args.team_id, "execute"
    ):
        raise LiveResourceAccessRevoked("scheduled_scope_inactive")
    return args


async def _skip_fire_without_slot(args: "CopilotTurnJobArgs", e: Exception) -> None:
    """The user's cap or a busy chat prevented admission. For cron schedules the
    next tick retries automatically; for one-shot (run_at) schedules
    APScheduler removes the job after fire regardless of our error, so
    re-schedule a copy 5 min out to give the slot time to free."""
    logger.warning(
        f"Scheduled copilot turn for session {_session_id_label(args)} "
        f"could not acquire a turn slot; cron={args.cron is not None}: {e}"
    )
    if args.run_at is not None:
        await _reschedule_one_shot_after_cap(args)


async def _admit_scheduled_turn(
    job_args: "CopilotTurnJobArgs",
    llm_auth_provider: CopilotLlmAuthProvider,
    routine: ExpertRoutine | None,
    org_id: str | None,
) -> "CopilotTurnJobArgs | None":
    """The job to fire, or None when its turn may not start, refused as
    ``dispatch_next_for_user`` refuses a queued turn: the owner has no access
    to the route it bills to, or has used up their AutoPilot usage for the
    window.

    A cron schedule stays registered and resumes once the owner has access or
    the window resets. APScheduler drops a one-shot once it fires, so one
    refused by an outage (unreadable usage limits or plan) is retried, one
    refused by a daily or weekly limit waits for that limit to reset, and any
    other is dropped with its routine switched off rather than left pending for
    a time that has passed. Unless it was our outage, the chat says why
    (SECRT-2879).

    A plan read as live, renewed or never ended, starts an earlier plan hold
    over: the job returned, and any retry of this fire, carries no hold count.
    A plan that couldn't be read lets the turn through but leaves the count.
    """
    retry = None
    try:
        check = await turn_refusal(job_args.user_id, llm_auth_provider, org_id)
        refusal = check.refusal
        if check.plan_live:
            job_args = job_args.model_copy(update={"plan_ended_wait_count": 0})
        if refusal is not None and refusal.transient:
            retry = _reschedule_one_shot_after_limits_unreadable
    except Exception as exc:
        # Unknown access is no access: skip the fire, and retry a one-shot.
        refusal = TurnRefusal(
            reason=f"has an unreadable plan ({type(exc).__name__}: {exc})",
            kind="outage",
            transient=True,
        )
        retry = _reschedule_one_shot_after_plan_unreadable
    if refusal is None:
        return job_args
    waits = refusal.kind == "usage" and refusal.window in ("daily", "weekly")
    if waits:
        retry = functools.partial(
            _reschedule_one_shot_after_usage, resets_at=refusal.resets_at
        )
    elif refusal.kind == "plan_ended":
        # Paused rather than dropped: it runs once the plan is renewed.
        retry = _hold_one_shot_until_plan_renewed
    run: SkippedRun
    if job_args.run_at is None:
        run, outcome = "recurring", "the schedule stays registered"
    elif retry is None:
        await _drop_job_from_routine(job_args)
        run, outcome = "dropped", "the one-shot is dropped"
    elif await retry(job_args):
        run = "waits_for_reset"
        outcome = (
            "the one-shot waits for the limit to reset"
            if waits
            else "the one-shot is retried"
        )
    else:
        run, outcome = "dropped", "the one-shot is dropped"
    # A one-shot moved to the window's reset is held back; any other fire
    # doesn't run.
    track_turn_refusal(
        job_args.user_id,
        refusal,
        surface="schedule",
        outcome="queued" if waits and run == "waits_for_reset" else "refused",
    )
    logger.log(
        logging.WARNING if refusal.transient else logging.INFO,
        f"Skipping scheduled copilot turn {job_args.schedule_id}: owner "
        f"{refusal.reason}; {outcome}",
    )
    if not refusal.transient:
        await _tell_owner_why_skipped(job_args, routine, refusal, run=run)
    return None


async def _tell_owner_why_skipped(
    args: "CopilotTurnJobArgs",
    routine: ExpertRoutine | None,
    refusal: TurnRefusal,
    *,
    run: SkippedRun,
) -> None:
    """Best effort, and bounded: a note that cannot be posted must not hold up
    the scheduler's thread, and the skip itself already happened."""
    schedule_key = args.routine_id or args.routine_schedule_id or args.schedule_id
    if schedule_key is None:
        return
    title = schedule_title(
        routine_title=routine.title if routine is not None else None,
        message=args.message,
    )
    notice = skip_notice(
        refusal,
        title=title,
        now=datetime.now(tz=timezone.utc),
        run=run,
        user_timezone=args.user_timezone,
        # A routine's every fire time, not just this job's.
        crons=(
            list(routine.crons)
            if routine is not None
            else [args.cron] if args.cron else None
        ),
    )
    if notice is None:
        return
    try:
        await asyncio.wait_for(
            post_notice(
                notice,
                user_id=args.user_id,
                schedule_key=schedule_key,
                title=title,
                session_id=args.session_id,
                expert_id=args.expert_id,
                organization_id=args.organization_id,
                team_id=args.team_id,
            ),
            timeout=_NOTICE_TIMEOUT_SECONDS,
        )
    except Exception:
        logger.warning(
            f"Could not tell the owner why scheduled copilot turn "
            f"{args.schedule_id} was skipped",
            exc_info=True,
        )


def _credential_pins_for_turn(
    args: "CopilotTurnJobArgs", routine: ExpertRoutine | None
) -> CredentialPins:
    """The accounts this fire runs on, chosen in the chat that made it.

    A routine keeps them on its row, so switching it off and on again, or
    rewording it, keeps them; a follow-up keeps them in its job. A schedule
    made before pins existed has none, and its turns take the first saved
    credential when several fit (SECRT-2804).
    """
    pins = routine.credential_pins if routine is not None else args.credential_pins
    if not pins:
        logger.info(
            "Copilot turn schedule %s has no pinned credentials; where several "
            "fit, its turn uses the first saved one",
            args.schedule_id,
        )
    return pins


def _session_id_label(args: "CopilotTurnJobArgs") -> str:
    """Log-safe short label for a (possibly None) session_id."""
    return args.session_id[:12] if args.session_id else "<new>"


# One-shot schedules that hit the per-user concurrency cap are pushed out
# this many seconds and retried at most _MAX_CAP_RETRIES times. We don't
# loop indefinitely because the original use case ("check CI in 20 min")
# is time-sensitive — a multi-hour delay defeats the purpose.
_CONCURRENCY_RETRY_DELAY_SECONDS = 300
_MAX_CAP_RETRIES = 1
_MAX_EXPERT_LOOKUP_RETRIES = 1
_MAX_PLAN_LOOKUP_RETRIES = 1
_MAX_LIMITS_RETRIES = 1
# A one-shot refused by a used-up limit waits for the reset rather than being
# dropped. Twice, because the daily reset can still find the week used up.
_MAX_USAGE_WAITS = 2
# Spreads the one-shots waiting for one reset over a few minutes, rather than
# firing them all on the stroke of midnight.
_USAGE_WAIT_SPREAD_SECONDS = 300
# A one-shot whose organization's plan has ended checks again hourly, so it
# runs within the hour of the renewal; it gives up after 90 days.
_PLAN_ENDED_RECHECK = timedelta(hours=1)
_MAX_PLAN_ENDED_WAITS = 24 * 90
# A one-shot Otto turn the organization rollout refused (organizations off for
# its owner there, `background_start_refusal`) checks again hourly too, so it
# runs within the hour of organizations coming back on; it gives up after 90
# days.
_ROLLOUT_RECHECK = timedelta(hours=1)
_MAX_ROLLOUT_WAITS = 24 * 90
_RetryKind = Literal[
    "cap", "expert_lookup", "plan_lookup", "limits", "usage", "plan_ended", "rollout"
]
# The job field that counts each kind of retry: the one list the retry path
# and the plan hold read.
_RETRY_COUNT_FIELDS: dict[_RetryKind, str] = {
    "cap": "cap_retry_count",
    "expert_lookup": "expert_lookup_retry_count",
    "plan_lookup": "plan_lookup_retry_count",
    "limits": "limits_retry_count",
    "usage": "usage_wait_count",
    "plan_ended": "plan_ended_wait_count",
    "rollout": "rollout_wait_count",
}
# The holds that check again hourly, for up to 90 days each.
_HOURLY_HOLDS: frozenset[_RetryKind] = frozenset({"plan_ended", "rollout"})
# Every retry count but the holds' own, which each hourly re-check starts
# over: only a hold's own re-checks count toward its 90 days.
_RETRIES_EACH_HOURLY_RECHECK_STARTS_OVER = {
    field: 0 for kind, field in _RETRY_COUNT_FIELDS.items() if kind not in _HOURLY_HOLDS
}
_MAX_RETRIES: dict[_RetryKind, int] = {
    "cap": _MAX_CAP_RETRIES,
    "expert_lookup": _MAX_EXPERT_LOOKUP_RETRIES,
    "plan_lookup": _MAX_PLAN_LOOKUP_RETRIES,
    "limits": _MAX_LIMITS_RETRIES,
    "usage": _MAX_USAGE_WAITS,
    "plan_ended": _MAX_PLAN_ENDED_WAITS,
    "rollout": _MAX_ROLLOUT_WAITS,
}
# How long a skipped run may spend telling its chat why. It holds a pooled
# scheduler worker meanwhile, and the skip itself has already happened.
_NOTICE_TIMEOUT_SECONDS = 10


async def _reschedule_one_shot_after_cap(args: "CopilotTurnJobArgs") -> None:
    await _reschedule_one_shot(
        args,
        reason="unavailable turn slot",
        name_suffix="cap-retry",
        retry_kind="cap",
    )


async def _reschedule_one_shot_after_plan_unreadable(
    args: "CopilotTurnJobArgs",
) -> bool:
    return await _reschedule_one_shot(
        args,
        reason="unreadable owner plan",
        name_suffix="plan-retry",
        retry_kind="plan_lookup",
    )


async def _reschedule_one_shot_after_limits_unreadable(
    args: "CopilotTurnJobArgs",
) -> bool:
    return await _reschedule_one_shot(
        args,
        reason="unreadable usage limits",
        name_suffix="limits-retry",
        retry_kind="limits",
    )


async def _reschedule_one_shot_after_expert_unavailable(
    args: "CopilotTurnJobArgs",
) -> None:
    await _reschedule_one_shot(
        args,
        reason="transient expert lookup failure",
        name_suffix="expert-lookup-retry",
        retry_kind="expert_lookup",
    )


async def _reschedule_one_shot_after_routine_unreadable(
    args: "CopilotTurnJobArgs",
) -> None:
    await _reschedule_one_shot(
        args,
        reason="unreadable routine",
        name_suffix="routine-lookup-retry",
        retry_kind="expert_lookup",
    )


async def _reschedule_one_shot_before_its_routine_names_it(
    args: "CopilotTurnJobArgs",
) -> None:
    """Try again once the job is too old to be waited for (`_NEW_ROUTINE_JOB`):
    it then runs if its routine names it, and is removed if not. The copy
    keeps this job's creation time, so it is never new again. That bounds it,
    so it spends none of the retries kept for other failures."""
    await _reschedule_one_shot(
        args,
        reason="its routine not naming it yet",
        name_suffix="routine-retry",
        retry_kind=None,
    )


async def _reschedule_one_shot_after_usage(
    args: "CopilotTurnJobArgs", *, resets_at: datetime | None
) -> bool:
    """Move a one-shot refused by a used-up limit to when that limit resets."""
    if resets_at is None:
        return False
    key = args.routine_schedule_id or args.schedule_id or args.message
    spread = int(hashlib.sha256(key.encode()).hexdigest(), 16)
    return await _reschedule_one_shot(
        args,
        reason="used-up usage limit",
        name_suffix="usage-wait",
        retry_kind="usage",
        run_at=resets_at + timedelta(seconds=spread % _USAGE_WAIT_SPREAD_SECONDS),
    )


async def _hold_one_shot_until_plan_renewed(args: "CopilotTurnJobArgs") -> bool:
    """Keep a one-shot whose organization's plan has ended, checking again
    hourly, so it runs once the plan is renewed instead of being dropped.

    Each re-check starts the job's other retries over: an unreadable plan an
    hour into the hold and another a month later are two outages, not one
    job spending its retries, and must not add up to dropping it."""
    return await _reschedule_one_shot(
        args.model_copy(update=_RETRIES_EACH_HOURLY_RECHECK_STARTS_OVER),
        reason="ended organization plan",
        name_suffix="plan-wait",
        retry_kind="plan_ended",
        run_at=datetime.now(tz=timezone.utc) + _PLAN_ENDED_RECHECK,
    )


async def _hold_one_shot_until_organizations_are_on(
    args: "CopilotTurnJobArgs",
) -> bool:
    """Keep a one-shot the organization rollout refused, checking again
    hourly, so it runs once organizations are on for its owner there again
    instead of being dropped, as one held for an ended plan does."""
    return await _reschedule_one_shot(
        args.model_copy(update=_RETRIES_EACH_HOURLY_RECHECK_STARTS_OVER),
        reason="organizations off for its owner",
        name_suffix="rollout-wait",
        retry_kind="rollout",
        run_at=datetime.now(tz=timezone.utc) + _ROLLOUT_RECHECK,
    )


async def _reschedule_one_shot(
    args: "CopilotTurnJobArgs",
    *,
    reason: str,
    name_suffix: str,
    retry_kind: _RetryKind | None,
    run_at: datetime | None = None,
) -> bool:
    """Re-create a one-shot copilot-turn schedule after a transient failure,
    and say whether it did.

    Best-effort: failures are logged. Schedules that have already been
    retried the limit for this failure kind are dropped to avoid loops. Retry
    depths round-trip independently through APScheduler's persisted kwargs so
    a transient expert lookup does not consume the concurrency-cap budget.
    The retry fires a few minutes out, or at *run_at* when given. With no
    *retry_kind* it is not counted: the caller asks only once per job.
    """
    counts = args.model_dump(include=set(_RETRY_COUNT_FIELDS.values()))
    retry_count, max_retries = 0, 1
    if retry_kind is not None:
        field = _RETRY_COUNT_FIELDS[retry_kind]
        retry_count = counts[field]
        max_retries = _MAX_RETRIES[retry_kind]
        counts[field] = retry_count + 1

    if retry_count >= max_retries:
        logger.log(
            # A limit that is still used up, or a plan still not renewed, is
            # the owner's state, not a fault.
            (
                logging.INFO
                if retry_kind == "usage" or retry_kind in _HOURLY_HOLDS
                else logging.ERROR
            ),
            f"Dropping one-shot copilot turn for session "
            f"{_session_id_label(args)} — exhausted {max_retries} "
            f"retry/retries after {reason}",
        )
        await _drop_job_from_routine(args)
        return False
    try:
        new_run_at = run_at or datetime.now(tz=timezone.utc) + timedelta(
            seconds=_CONCURRENCY_RETRY_DELAY_SECONDS
        )
        await get_scheduler_client().add_copilot_turn_schedule(
            user_id=args.user_id,
            session_id=args.session_id,
            message=args.message,
            run_at=new_run_at,
            name=f"{args.schedule_id or 'copilot'}-{name_suffix}",
            **counts,
            # Preserve the user's timezone across the reschedule so the new
            # one-shot job's trigger/timezone matches the original request.
            user_timezone=args.user_timezone,
            # Same for tenancy — dropping these would re-home a fresh-session
            # turn to the user's default org after a cap retry.
            organization_id=args.organization_id,
            team_id=args.team_id,
            # And for expert attribution — dropping it would fire the retried
            # turn into a plain session, escaping the expert's thread/budget
            # and its isolated memory scope.
            expert_id=args.expert_id,
            # And for the routine behind it. Dropping this was the worst of
            # the three: the retried turn resolves no routine, so it runs
            # with the session's own permissions instead of the routine's —
            # an ungranted routine that merely lost a race to the concurrency
            # cap would come back with everything the mute exists to withhold.
            routine_id=args.routine_id,
            # The retry gets a new schedule_id; this is the one the routine's
            # row holds, so the retry can still switch the routine off.
            routine_schedule_id=args.routine_schedule_id or args.schedule_id,
            # And the accounts it was set up to run on, or the retry would
            # take the first saved one instead.
            credential_pins=args.credential_pins,
            # And the filter the scheduling turn ran under.
            permissions=args.permissions,
            plan_hold=retry_kind in _HOURLY_HOLDS,
            created_at=args.created_at if retry_kind is None else None,
        )
        logger.info(
            f"Rescheduled one-shot copilot turn for session "
            f"{_session_id_label(args)} to {new_run_at.isoformat()} after "
            f"{reason} (retry {retry_count + 1}/{max_retries})"
        )
        return True
    except Exception:
        logger.warning(
            f"Failed to reschedule one-shot copilot turn for session "
            f"{_session_id_label(args)} after {reason}",
            exc_info=True,
        )
        await _drop_job_from_routine(args)
        return False


async def _best_effort_unschedule(
    schedule_id: str | None, user_id: str, *, reason: str
) -> None:
    """Self-delete a copilot-turn schedule whose firing condition is no longer
    satisfiable (session deleted, scope mismatch).

    Best-effort: failures are logged and swallowed. For recurring schedules
    the next cron tick will re-attempt the cleanup; for one-shot schedules
    APScheduler removes the job after fire anyway, so a missed delete here
    doesn't accumulate orphans indefinitely.
    """
    if not schedule_id:
        logger.warning(
            f"Cannot unschedule (reason: {reason}) — no schedule_id "
            f"available; this is an old job, remove manually"
        )
        return
    try:
        await get_scheduler_client().delete_schedule(
            schedule_id=schedule_id, user_id=user_id
        )
        logger.info(f"Unscheduled job {schedule_id} (reason: {reason})")
    except Exception:
        logger.warning(
            f"Failed to unschedule job {schedule_id} (reason: {reason})",
            exc_info=True,
        )


async def _self_delete_copilot_turn_schedule(args: "CopilotTurnJobArgs") -> None:
    """Remove a copilot schedule whose target is unavailable or out of scope."""
    # A schedule_id-less job predates the field and can only be removed
    # manually.
    await _best_effort_unschedule(
        args.schedule_id,
        args.user_id,
        reason="session unavailable or scope mismatch",
    )
    await _drop_job_from_routine(args)


async def _drop_job_from_routine(args: "CopilotTurnJobArgs") -> None:
    # A job with no schedule_id predates the field and cannot be matched
    # against the ids a routine row holds, so there is nothing to drop.
    schedule_id = args.routine_schedule_id or args.schedule_id
    if args.routine_id is None or schedule_id is None:
        return
    # The row outlives the job it lost, and a routine still listed as switched
    # on with nothing scheduled behind it is the one state the owner cannot act
    # on: the UI offers to switch off something that is already not running.
    # Most often this is a PINNED routine whose chat the owner deleted, or a
    # one-shot that fired while its owner could not pay.
    try:
        await experts_db().mark_routine_unscheduled(
            args.routine_id, schedule_id, job_permissions=args.permissions
        )
    except Exception:
        logger.warning(
            f"Could not switch off routine {args.routine_id[:12]} after removing "
            f"its schedule {schedule_id}",
            exc_info=True,
        )


# When a chat's resume or send at the reset was cancelled, by job id. A job
# cancelled while it runs is already out of the job store, so the cancel
# finds nothing to remove; before firing or putting itself back the job looks
# here. Kept in Redis, since the replica that takes the cancel need not be the
# one running the job, and in this process too, for when Redis can't be read.
_at_reset_cancels: dict[str, datetime] = {}
_at_reset_cancels_lock = threading.Lock()
_AT_RESET_CANCEL_MEMORY = timedelta(hours=2)
_AT_RESET_CANCEL_KEY_PREFIX = "copilot:at_reset_cancel:"
# Kept as a sorted set's score, in microseconds since the epoch, and only
# ever moved later: a write that stalled and lands after a newer cancel can't
# put the older time back.
_AT_RESET_CANCEL_MEMBER = "cancelled_at"
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
# How long writing or reading a cancel waits on Redis, whose client retries
# for far longer, before going on with only this replica's memory of it.
_AT_RESET_CANCEL_SHARE_TIMEOUT_SECONDS = 2

# An at-reset turn that can't fire yet (the chat is busy, the budget or the
# expert can't be read, the queue turned it away) tries again five minutes
# later, this many times: an hour, so a long turn already running in the chat
# can finish. One still out of budget moves to the next reset instead, which
# starts the count again.
_MAX_AT_RESET_RETRIES = 12


async def _otto_start_refusal(
    args: "CopilotTurnJobArgs",
) -> RefusalReason | None:
    """Why the organization rollout refuses an Otto turn a schedule starts
    in its scope, or None when it may start: the answer a signed-in request
    there gets (`background_start_refusal`), or ``unreadable`` when that
    answer couldn't be read. A turn saved before turns had a scope names
    none, and is asked again once its chat's scope is recovered; one into a
    fresh chat runs as its owner's own, as the access read lets it. Asked
    about no scope, the gate would refuse it for every account with
    organizations off."""
    if args.organization_id is None:
        return None
    try:
        return await background_start_refusal(
            args.user_id, args.organization_id, args.team_id
        )
    except Exception:
        # Not knowing is no start: held as a refusal, a one-shot keeps its
        # place instead of being lost once APScheduler has dropped it.
        logger.warning(
            f"Could not read whether organizations are on for scheduled copilot "
            f"turn {args.schedule_id}",
            exc_info=True,
        )
        return "unreadable"


async def _organizations_refuse(args: "CopilotTurnJobArgs") -> bool:
    """Whether the organization rollout refuses an Otto turn a schedule
    starts (`_otto_start_refusal`); a refused one is skipped or held
    (`_skip_otto_turn_organizations_refuse`)."""
    refusal = await _otto_start_refusal(args)
    if refusal is None:
        return False
    await _skip_otto_turn_organizations_refuse(args, refusal)
    return True


async def _skip_otto_turn_organizations_refuse(
    args: "CopilotTurnJobArgs", refusal: RefusalReason
) -> None:
    """Skip an Otto turn a schedule starts in a scope where organizations are
    off for its owner (`background_start_refusal`), as a workflow schedule's
    firing is skipped there: a cron schedule stays registered and asks again
    at its next tick. APScheduler drops a one-shot once it fires, so a
    one-shot checks again hourly, as one held for an ended plan does, and is
    dropped after 90 days. The chat is told nothing: organizations off is
    its owner's state everywhere, not this turn's."""
    count_refused_background_start("otto_schedule", refusal)
    if args.run_at is None:
        outcome = "the schedule stays registered"
    elif await _hold_one_shot_until_organizations_are_on(args):
        outcome = "the one-shot checks again in an hour"
    else:
        outcome = "the one-shot is dropped"
    logger.info(
        f"Skipping scheduled copilot turn {args.schedule_id}: the organization "
        f"rollout refused it for its owner in {args.organization_id}/"
        f"{args.team_id} ({refusal}); {outcome}"
    )


async def _execute_at_reset_turn(args: "CopilotTurnJobArgs", kind: AtResetKind) -> None:
    """Fire a "Resume at reset" or "Send at reset" the user set on a chat.

    ``fire_verdict`` decides whether it still should; this carries that out.
    Whenever it can't fire yet it goes back under its own id, so the chat
    keeps at most one of each kind.
    """
    label = _session_id_label(args)
    try:
        chat = await _at_reset_chat(args)
        if chat is None:
            return
        refusal = await _otto_start_refusal(args)
        if refusal is not None:
            count_refused_background_start("otto_schedule", refusal)
            await _hold_at_reset_turn_until_organizations_are_on(args)
            return
        # Organizations on again: switched off later, its 90 days start over.
        args = args.model_copy(update={"rollout_wait_count": 0})
        # Before the verdict, which would fire a chat on the person's own
        # connection into a read-only organization, or drop one on the
        # platform's for the allowance an ended plan leaves.
        if await org_plan_has_ended(args.organization_id):
            await _hold_at_reset_turn_until_plan_renewed(args)
            return
        # The plan is live, renewed or never ended: a plan that ends again
        # starts its 90 days over rather than going on from an earlier hold.
        args = args.model_copy(update={"plan_ended_wait_count": 0})
        verdict = await fire_verdict(kind, chat, args.created_at)
        if await _cancelled_after_set(args):
            logger.info(
                f"{kind}-at-reset turn for session {label} was cancelled "
                "while it ran; dropping it"
            )
            return
        _track_at_reset_verdict(args.user_id, verdict)
        if verdict.action == "fire":
            args = await _in_current_membership(args)
            try:
                await _dispatch_at_reset_turn(args, kind, chat.session)
            except ConcurrentTurnLimitError as cap:
                track_turn_cap(args.user_id, cap, surface="schedule", outcome="refused")
                raise
        elif verdict.action == "wait" and verdict.run_at is not None:
            logger.info(
                f"{kind}-at-reset turn for session {label} is still out of "
                f"budget; moving it to {verdict.run_at.isoformat()}"
            )
            await _readd_at_reset_turn(args, run_at=verdict.run_at, retries=0)
        elif verdict.action == "retry":
            await _rearm_at_reset_turn(args, reason=verdict.why)
        else:
            logger.info(
                f"Dropping {kind}-at-reset turn for session {label}: {verdict.why}"
            )
    except Exception as e:
        logger.warning(
            f"{kind}-at-reset turn for session {label} could not be dispatched",
            exc_info=True,
        )
        await _rearm_at_reset_turn(args, reason=f"{type(e).__name__}: {e}")


def _track_at_reset_verdict(user_id: str, verdict: FireVerdict) -> None:
    """``chat_blocked`` for an at-reset turn a used-up window holds back:
    ``queued`` when it moves to the next reset, ``refused`` when nothing
    refills."""
    if verdict.window is None or verdict.action not in ("wait", "drop"):
        return
    track_chat_blocked(
        user_id,
        limit=verdict.window,
        outcome="queued" if verdict.action == "wait" else "refused",
        surface="schedule",
        reading=verdict.reading,
        resets_at=verdict.refills_at if verdict.action == "wait" else None,
    )


async def _at_reset_chat(args: "CopilotTurnJobArgs") -> PaginatedMessages | None:
    """The chat an at-reset turn fires into, or None once that's been handled.

    A chat that is gone, someone else's, or out of the job's scope removes the
    job, as for a follow-up; an expert that can't be looked up tries again.
    """
    chat = (
        await load_at_reset_chat(args.session_id, args.user_id)
        if args.session_id
        else None
    )
    if (
        chat is None
        or chat.session.user_id != args.user_id
        or chat.session.organization_id != args.organization_id
        or chat.session.team_id != args.team_id
        or chat.session.expert_id != args.expert_id
        # Archived by an expert reset: closed, so its turns retire with it.
        or chat.session.archived_at is not None
    ):
        logger.info(
            f"At-reset turn {args.schedule_id} skipped — session "
            f"{_session_id_label(args)} is gone, archived or out of scope; "
            "removing it"
        )
        await _self_delete_copilot_turn_schedule(args)
        return None
    if args.expert_id is None:
        return chat
    status = await _expert_scope_status(args.user_id, args.expert_id)
    if status == "unavailable":
        await _rearm_at_reset_turn(args, reason="the expert could not be looked up")
        return None
    if status != "active":
        await _skip_inactive_expert_scope(args, status)
        return None
    return chat


async def _dispatch_at_reset_turn(
    args: "CopilotTurnJobArgs", kind: AtResetKind, session: ChatSessionInfo
) -> None:
    """Start the turn the way a follow-up into an existing chat starts.

    A resume is a system note: grey in the chat, an instruction to the model.
    A send is the user's own words, written before the reset, so unlike a
    model-authored follow-up it lands as their message.
    """
    is_send = kind == "send"
    await schedule_turn(
        session_id=session.session_id,
        user_id=args.user_id,
        turn_id=str(uuid.uuid4()),
        message=args.message if is_send else RESUMED_AT_RESET_NOTE,
        is_user_message=is_send,
        tool_call_id="scheduled_followup",
        tool_name="schedule_followup",
        unattended=True,
        credential_pins=args.credential_pins,
        organization_id=args.organization_id,
        team_id=args.team_id,
        llm_auth_provider=session.metadata.llm_auth_provider,
        llm_credential_id=session.metadata.llm_credential_id,
        # It carries on the user's own chat, so under the chat's own
        # limits, as a message sent there now would be (a builder chat's).
        permissions=resolve_session_permissions(session),
        scheduled=ScheduledTurnOrigin(schedule_id=args.schedule_id, purpose=kind),
    )
    logger.info(
        f"Dispatched {kind}-at-reset turn for session {session.session_id[:12]}"
    )


async def _hold_at_reset_turn_until_plan_renewed(args: "CopilotTurnJobArgs") -> None:
    """Keep an at-reset turn whose organization's plan has ended, checking
    again hourly, so it fires within the hour of the renewal; as a held
    follow-up does, it gives up after 90 days. Each re-check starts its own
    retries over."""
    label = _session_id_label(args)
    waits = args.plan_ended_wait_count
    if waits >= _MAX_PLAN_ENDED_WAITS:
        logger.info(
            f"Dropping {args.purpose}-at-reset turn for session {label}: its "
            f"organization's plan was not renewed in {waits} hourly checks"
        )
        return
    logger.info(
        f"{args.purpose}-at-reset turn for session {label} waits: its "
        "organization's plan has ended; checking again in an hour"
    )
    await _readd_at_reset_turn(
        args.model_copy(update={"plan_ended_wait_count": waits + 1}),
        run_at=datetime.now(tz=timezone.utc) + _PLAN_ENDED_RECHECK,
        retries=0,
    )


async def _hold_at_reset_turn_until_organizations_are_on(
    args: "CopilotTurnJobArgs",
) -> None:
    """Keep an at-reset turn in a scope where organizations are off for its
    owner (`background_start_refusal`), checking again hourly, so it fires
    within the hour of their coming back on; as one held for an ended plan
    does, it gives up after 90 days."""
    label = _session_id_label(args)
    waits = args.rollout_wait_count
    if waits >= _MAX_ROLLOUT_WAITS:
        logger.info(
            f"Dropping {args.purpose}-at-reset turn for session {label}: the "
            f"organization rollout refused it for its owner in {waits} hourly "
            "checks"
        )
        return
    logger.info(
        f"{args.purpose}-at-reset turn for session {label} waits: the "
        "organization rollout refused it for its owner there; checking again "
        "in an hour"
    )
    await _readd_at_reset_turn(
        args.model_copy(update={"rollout_wait_count": waits + 1}),
        run_at=datetime.now(tz=timezone.utc) + _ROLLOUT_RECHECK,
        retries=0,
    )


async def _rearm_at_reset_turn(args: "CopilotTurnJobArgs", *, reason: str) -> None:
    """Try an at-reset turn again in five minutes, a bounded number of times."""
    label = _session_id_label(args)
    if args.cap_retry_count >= _MAX_AT_RESET_RETRIES:
        logger.error(
            f"Dropping {args.purpose}-at-reset turn for session {label} after "
            f"{_MAX_AT_RESET_RETRIES} retries ({reason})"
        )
        return
    run_at = datetime.now(tz=timezone.utc) + timedelta(
        seconds=_CONCURRENCY_RETRY_DELAY_SECONDS
    )
    logger.info(
        f"{args.purpose}-at-reset turn for session {label} can't fire yet "
        f"({reason}); retry {args.cap_retry_count + 1}/{_MAX_AT_RESET_RETRIES} "
        f"at {run_at.isoformat()}"
    )
    await _readd_at_reset_turn(args, run_at=run_at, retries=args.cap_retry_count + 1)


async def _readd_at_reset_turn(
    args: "CopilotTurnJobArgs", *, run_at: datetime, retries: int
) -> None:
    """Put an at-reset turn back under its own id, keeping when it was set.

    Under the job's lock, so a send the user writes or a cancel they make
    meanwhile, on whichever replica, lands wholly before or after it.
    """
    job_lock = (
        at_reset_job_lock(args.schedule_id) if args.schedule_id else nullcontext(True)
    )
    async with job_lock as locked:
        if not locked:
            # Losing the user's turn would be worse than racing their write.
            logger.warning(
                f"Putting back the {args.purpose}-at-reset turn for session "
                f"{_session_id_label(args)} without its lock"
            )
        if await _cancelled_after_set(args):
            logger.info(
                f"Not putting back the {args.purpose}-at-reset turn for session "
                f"{_session_id_label(args)}: it was cancelled while it ran"
            )
            return
        await _put_back_at_reset_turn(args, run_at=run_at, retries=retries)


async def _put_back_at_reset_turn(
    args: "CopilotTurnJobArgs", *, run_at: datetime, retries: int
) -> None:
    try:
        # Under its own id this is safe to repeat, and a put-back lost on a
        # connection the scheduler had just closed would drop the user's turn.
        await get_scheduler_client(should_retry=True).add_copilot_turn_schedule(
            user_id=args.user_id,
            session_id=args.session_id,
            message=args.message,
            run_at=run_at,
            user_timezone=args.user_timezone,
            cap_retry_count=retries,
            plan_ended_wait_count=args.plan_ended_wait_count,
            rollout_wait_count=args.rollout_wait_count,
            organization_id=args.organization_id,
            team_id=args.team_id,
            expert_id=args.expert_id,
            credential_pins=args.credential_pins,
            purpose=args.purpose,
            schedule_id=args.schedule_id,
            created_at=args.created_at,
            permissions=args.permissions,
        )
    except Exception:
        logger.warning(
            f"Failed to put back the {args.purpose}-at-reset turn for session "
            f"{_session_id_label(args)}",
            exc_info=True,
        )


def _put_back_onto(
    newer: "CopilotTurnJobInfo", message: str
) -> tuple[str, datetime | None]:
    """A send put back after the user wrote another while it ran: both go,
    this one first, as the newer job the user set. One already put back there
    (a repeated call whose first try landed) is left as it is."""
    if newer.message.startswith(f"{message}\n\n"):
        return newer.message, newer.created_at
    return f"{message}\n\n{newer.message}", newer.created_at


def _remember_at_reset_cancel(job_id: str) -> None:
    now = datetime.now(tz=timezone.utc)
    with _at_reset_cancels_lock:
        stale = [
            key
            for key, at in _at_reset_cancels.items()
            if now - at > _AT_RESET_CANCEL_MEMORY
        ]
        for key in stale:
            del _at_reset_cancels[key]
        _at_reset_cancels[job_id] = now
    try:
        # Waited for: the cancel route holds the job's lock until this
        # returns, and a put-back that takes the lock next must find it.
        run_async(
            _share_at_reset_cancel(job_id, now),
            # The write keeps its own deadline; this one only backs it up.
            timeout=_AT_RESET_CANCEL_SHARE_TIMEOUT_SECONDS + 1,
        )
    except Exception:
        logger.warning(
            f"Could not share the cancel of at-reset job {job_id}; only this "
            "replica knows of it",
            exc_info=True,
        )


async def _share_at_reset_cancel(job_id: str, cancelled_at: datetime) -> None:
    key = f"{_AT_RESET_CANCEL_KEY_PREFIX}{job_id}"
    micros = (cancelled_at - _EPOCH) // timedelta(microseconds=1)
    async with asyncio.timeout(_AT_RESET_CANCEL_SHARE_TIMEOUT_SECONDS):
        redis = await get_redis_async()
        async with redis.pipeline(transaction=True) as pipe:
            pipe.zadd(key, {_AT_RESET_CANCEL_MEMBER: micros}, gt=True)
            pipe.expire(key, _AT_RESET_CANCEL_MEMORY)
            await pipe.execute()


async def _cancelled_after_set(args: "CopilotTurnJobArgs") -> bool:
    """Whether the user cancelled this job after it was set: setting it
    again after a cancel makes a new job, set later than the cancel."""
    if args.schedule_id is None:
        return False
    cancelled_at = await _at_reset_cancelled_at(args.schedule_id)
    if cancelled_at is None:
        return False
    return args.created_at is None or args.created_at <= cancelled_at


async def _at_reset_cancelled_at(job_id: str) -> datetime | None:
    """When the job was last cancelled, on any replica. This replica's own
    memory stands in for Redis when Redis can't be read."""
    with _at_reset_cancels_lock:
        here = _at_reset_cancels.get(job_id)
    try:
        async with asyncio.timeout(_AT_RESET_CANCEL_SHARE_TIMEOUT_SECONDS):
            redis = await get_redis_async()
            micros = await redis.zscore(
                f"{_AT_RESET_CANCEL_KEY_PREFIX}{job_id}", _AT_RESET_CANCEL_MEMBER
            )
    except Exception:
        logger.warning(
            f"Could not read the cancels of at-reset job {job_id}", exc_info=True
        )
        return here
    anywhere = None if micros is None else _EPOCH + timedelta(microseconds=micros)
    return max((at for at in (here, anywhere) if at is not None), default=None)


async def _handle_graph_not_available(
    e: Exception, args: "GraphExecutionJobArgs", start_time: float
) -> None:
    elapsed = asyncio.get_event_loop().time() - start_time
    logger.warning(
        f"Scheduled execution blocked for deleted/archived graph {args.graph_id} "
        f"(user {args.user_id}) after {elapsed:.2f}s: {e}"
    )
    # Clean up orphaned schedules for this graph
    await _cleanup_orphaned_schedules_for_graph(args.graph_id, args.user_id)


async def _cleanup_orphaned_schedules_for_graph(graph_id: str, user_id: str) -> None:
    """
    Clean up orphaned schedules for a specific graph when execution fails with GraphNotAccessibleError.
    This happens when an agent is pulled from the Marketplace or deleted
    but schedules still exist.
    """
    # Use scheduler client to access the scheduler service
    scheduler_client = get_scheduler_client()

    # Find all schedules for this graph and user
    schedules = await scheduler_client.get_execution_schedules(
        graph_id=graph_id, user_id=user_id
    )

    for schedule in schedules:
        try:
            await scheduler_client.delete_schedule(
                schedule_id=schedule.id, user_id=user_id
            )
            logger.info(
                f"Cleaned up orphaned schedule {schedule.id} for deleted/archived graph {graph_id}"
            )
        except Exception:
            logger.exception(
                f"Failed to delete orphaned schedule {schedule.id} for graph {graph_id}"
            )


def cleanup_expired_files():
    """Clean up expired files from cloud storage."""
    # Wait for completion
    run_async(cleanup_expired_files_async())


def purge_expired_recordings_job():
    """Delete brain-dump voice recordings that reached their max age."""
    run_async(_purge_expired_recordings())


async def _purge_expired_recordings() -> RecordingPurgeResult:
    db = get_database_manager_async_client()
    return await purge_expired_recordings(db.clear_brain_dump_audio_paths)


def execute_community_rebuild(user_id: str, expert_id: str | None = None):
    """Body of the per-scope ``community_rebuild_{scope_key}`` crons, which
    are no longer registered. Kept so one that fires before the hourly sweep
    removes it (``_remove_community_crons``) still loads and runs.
    """
    scope = MemoryScope.build(user_id, expert_id)
    if not _memory_scope_may_fire(scope):
        return
    result = _rebuild_scope_communities(scope)
    if not result.get("error"):
        _stamp_scope_run(scope, "community")


def _rebuild_scope_communities(scope: MemoryScope) -> dict:
    """Community rebuild of one scope, with its outcome logged.

    Sync wrapper around the async ``rebuild_communities_for_user`` so it
    can run on the APScheduler thread pool. Failures are caught inside
    the coroutine; this wrapper logs the outcome.
    """
    # The account's scope also runs the owner's saved organizations' scopes,
    # which have no crons of their own (see graphiti/maintenance.py).
    from backend.copilot.graphiti.maintenance import rebuild_all_memory_communities

    result = run_async(
        rebuild_all_memory_communities(scope.owner_user_id, expert_id=scope.expert_id),
        timeout=SCHEDULER_DREAM_OPERATION_TIMEOUT_SECONDS,
    )
    log_community_outcome(scope, result)
    return result


def _memory_scope_may_fire(scope: MemoryScope) -> bool:
    """The registry gate of a dream-system cron (``memory_scope_may_fire``),
    run on the scheduler loop. The gate bounds itself; if the bridge still
    gives up, the gate's cancellation is requested and the run skipped."""
    # A banned or closed owner's crons stay registered, and resume if the ban
    # is lifted or the owner keeps the account.
    try:
        refused = run_async(
            is_user_refused(scope.owner_user_id),
            timeout=bridge_timeout(),
            cancel_on_timeout=True,
        )
    except Exception:
        logger.warning(
            f"Memory cron of {scope_label(scope)} skipped: ban or closure unreadable"
        )
        return False
    if refused:
        logger.info(
            f"Memory cron of {scope_label(scope)} skipped: owner is banned or closed"
        )
        return False
    try:
        return run_async(
            memory_scope_may_fire(scope, _expert_scope_status),
            timeout=bridge_timeout(),
            cancel_on_timeout=True,
        )
    except concurrent.futures.TimeoutError:
        logger.warning(f"Memory cron of {scope_label(scope)} skipped: gate timed out")
        return False


def _stamp_scope_run(scope: MemoryScope, kind: ScopeRunKind) -> None:
    """Record a clean run on the scope's registry row; best-effort."""
    try:
        run_async(
            record_scope_run(scope, kind),
            timeout=bridge_timeout(),
            cancel_on_timeout=True,
        )
    except concurrent.futures.TimeoutError:
        logger.warning(f"Could not stamp the {kind} run of {scope_label(scope)}")


def _morning_briefing_crontab(user_id: str) -> str:
    """Daily 09:00-local cron, with the minute spread across the hour.

    A fixed ``0 9 * * *`` fires every user in a timezone at the same instant;
    deriving the minute from the user id spreads that batch over the hour.
    Hashed with sha256 rather than ``hash()`` because the latter is salted
    per process, which would move a user's slot on every restart.
    """
    minute = int(hashlib.sha256(user_id.encode("utf-8")).hexdigest(), 16) % 60
    return f"{minute} 9 * * *"


_POSTHOG_LIFECYCLE_JOB_ID = "sync_posthog_lifecycles"
_NO_PLAN_ACTIVITY_REPORT_JOB_ID = "report_no_plan_api_activity"
RECORDING_PURGE_JOB_ID = "purge_expired_brain_dump_recordings"


def _job_timezone_name(job: JobObj) -> str | None:
    """IANA name of a cron job's trigger timezone, if it has one."""
    if isinstance(job.trigger, CronTrigger):
        return str(job.trigger.timezone)
    return None


def execute_morning_briefing(user_id: str) -> None:
    """Per-user morning briefing cron body.

    Sync wrapper around the async ``generate_and_deliver_briefing`` so it
    can run on the APScheduler thread pool. Unlike
    ``execute_community_rebuild``, the coroutine does not guarantee it
    swallows every failure internally (DB / LLM calls can raise), so this
    wrapper must catch failures itself — an exception escaping a job body
    is fatal to that run, and one user's briefing must never affect
    scheduler health.
    """
    from backend.copilot.briefing.generate import generate_and_deliver_briefing

    try:
        result = run_async(
            generate_and_deliver_briefing(user_id),
            timeout=SCHEDULER_OPERATION_TIMEOUT_SECONDS,
        )
        logger.info("Morning briefing for user %s: %s", user_id[:12], result)
    except Exception as e:
        logger.error("Morning briefing failed for user %s: %s", user_id[:12], e)


def execute_nightly_batch_sync(
    user_id: str, expert_id: str | None = None
) -> "NightlyBatchResult | None":
    """Nightly batch-family cron body of one memory scope.

    The job is ``dream_nightly_batch_{scope_key}``. The account's jobs pass
    only ``user_id``, as they did when the crons were per user. Runs only
    while ``_memory_scope_may_fire`` lets it, and stamps ``lastNightlyRunAt``
    when the fan-out reports no error. Returns the ``NightlyBatchResult``,
    or ``None`` when a gate short-circuits.
    """
    scope = MemoryScope.build(user_id, expert_id)
    if not _memory_scope_may_fire(scope):
        return None
    result = _submit_nightly_batch(user_id, expert_id)
    if result is not None and not nightly_error_parts(result):
        _stamp_scope_run(scope, "nightly")
    return result


def _submit_nightly_batch(
    user_id: str,
    expert_id: str | None = None,
    *,
    trigger: Literal["cron", "admin"] = "cron",
) -> "NightlyBatchResult | None":
    """Flag-gated nightly batch-family fan-out of one scope, outcome logged.

    Sync wrapper for APScheduler. The body inside
    ``run_nightly_batch_submit`` sequentially invokes each enabled
    submitter (dream pass, ratification supersession sweep, plus
    future P2 / P3 / P4 / P11 stages). In real-batch mode each
    submitter enqueues to the provider's batch API and returns in
    seconds; results land asynchronously via the
    ``copilot_batch_executor`` poller. In sync_baseline mode (today),
    each submitter inlines its work and the function takes ~30-60s.

    Runtime flag gate (layer 3 of the 3-layer design): if
    ``DREAM_PASS_ENABLED`` flipped off after the cron was registered,
    this short-circuits before any submitter runs. The budget check
    inside the fan-out stays on the owner, whichever scope runs.

    Returns the typed ``NightlyBatchResult`` so the admin
    ``*_with_status`` wrapper can persist it on the JobStatus row.
    Returns ``None`` only when the runtime flag gate short-circuits
    before the submitter runs. ``trigger`` is what the dream pass's
    record says started it: the cron, or the admin wrapper.
    """
    from backend.copilot.dream.nightly_batch import NightlyBatchResult
    from backend.util.feature_flag import Flag, is_feature_enabled

    scope = MemoryScope.build(user_id, expert_id)
    if not run_async(is_feature_enabled(Flag.DREAM_PASS_ENABLED, user_id)):
        logger.info(
            "Nightly batch skipped for %s — DREAM_PASS_ENABLED flipped off",
            scope_label(scope),
        )
        return None

    from backend.copilot.graphiti.maintenance import run_all_memory_nightly

    result: NightlyBatchResult = run_async(
        run_all_memory_nightly(user_id, expert_id=expert_id, trigger=trigger),
        timeout=SCHEDULER_DREAM_OPERATION_TIMEOUT_SECONDS,
    )
    log_nightly_outcome(scope, result)
    return result


def execute_skill_learning_sync(user_id: str):
    """The account's nightly skill-learning cron body (independent of the
    dream pass); the job is ``skill_learning_nightly_{user_id}``.

    Runs only while ``_memory_scope_may_fire`` lets the account's scope, as
    the other dream-system crons do: a cron that straggles past a pause or a
    wipe of the account's memory does nothing. Runtime flag gate (layer 3):
    if ``DREAM_SKILL_LEARNING_ENABLED`` flipped off after the cron was
    registered, the body returns before any work. The pass itself never
    raises; its outcome is logged here and kept in the per-source review
    ledger.
    """
    from backend.copilot.learning.nightly import run_skill_learning_pass
    from backend.util.feature_flag import Flag, is_feature_enabled

    if not _memory_scope_may_fire(MemoryScope.for_user(user_id)):
        return None
    if not run_async(is_feature_enabled(Flag.DREAM_SKILL_LEARNING_ENABLED, user_id)):
        logger.info(
            "Skill learning skipped for user %s — flag flipped off", user_id[:12]
        )
        return None

    result = run_async(
        run_skill_learning_pass(user_id, trigger="nightly"),
        timeout=SCHEDULER_DREAM_OPERATION_TIMEOUT_SECONDS,
    )
    if result.error:
        logger.warning(
            "Skill learning errored for user %s (run %s): %s",
            user_id[:12],
            result.run_id,
            result.error,
        )
    elif result.skipped:
        logger.info(
            "Skill learning skipped for user %s (run %s): %s",
            user_id[:12],
            result.run_id,
            result.skip_reason,
        )
    else:
        logger.info(
            "Skill learning completed for user %s in %.1fs (run %s): "
            "reviewed=%d applied=%d proposed=%d",
            user_id[:12],
            result.elapsed_seconds or 0.0,
            result.run_id,
            result.reviewed,
            result.applied,
            result.proposed,
        )
    return result


# ---------------------------------------------------------------------------
# *_with_status wrappers — used by fire-and-forget admin triggers
# ---------------------------------------------------------------------------
#
# The original ``execute_*_sync`` bodies above are called from cron
# triggers and return a result that the cron-fired path just logs.
# The admin trigger pattern (POST returns 202 + job_id, frontend
# polls) needs each work body to also write status transitions to the
# Redis-backed JobStatus registry so the frontend can show
# "Consolidating..." → "Recombining..." → "Complete (3.2 min)".
#
# Rather than thread ``job_id`` through every internal call, we wrap
# the sync bodies with a thin status-recording wrapper. The wrapper
# uses ``run_async`` to call the async JobStatus helpers from this
# sync context (same bridge to the shared event loop the existing
# bodies use).
#
# The cron path keeps calling the original ``execute_*_sync`` bodies
# (no status writes). The admin path goes through these wrappers.


def execute_nightly_batch_with_status(user_id: str, job_id: str):
    """Run the nightly batch and record JobStatus transitions.

    Used by the admin trigger pattern (POST /api/admin/memory/{user}/nightly
    returns 202 + job_id; this fires asynchronously via
    ``Scheduler.schedule_immediate_nightly_batch``).
    """
    from backend.copilot.dream.job_status import (
        mark_complete,
        mark_errored,
        update_status_phase,
    )

    try:
        run_async(
            update_status_phase(kind="nightly", job_id=job_id, state="running"),
            timeout=10,
        )
    except Exception:
        # Status update failures must never crash the work body — the
        # admin frontend will just see the row stuck at "queued" until
        # mark_complete / mark_errored writes the terminal state.
        logger.warning(
            "Failed to mark nightly batch %s as running for user %s",
            job_id[:12],
            user_id[:12],
            exc_info=True,
        )

    try:
        # The admin trigger bypasses the registry gate of the cron body:
        # it runs the account's pass whatever state its scope row is in.
        result = _submit_nightly_batch(user_id, trigger="admin")
    except Exception as exc:
        logger.exception(
            "Admin-triggered nightly batch crashed for user %s job %s",
            user_id[:12],
            job_id[:12],
        )
        try:
            run_async(
                mark_errored(
                    kind="nightly",
                    job_id=job_id,
                    error=f"{type(exc).__name__}: {exc}",
                ),
                timeout=10,
            )
        except Exception:
            logger.warning(
                "Failed to record errored status for nightly %s", job_id[:12]
            )
        return

    if result is None:
        # Runtime flag gate short-circuit — record a minimal envelope
        # so the polling client sees the run completed-as-skipped.
        from backend.copilot.dream.nightly_batch import NightlyBatchResult

        now = datetime.now(timezone.utc)
        result = NightlyBatchResult(
            user_id=user_id,
            nightly_id="",
            started_at=now,
            completed_at=now,
            elapsed_seconds=0.0,
            skipped=True,
            skip_reason="dream_pass_disabled_runtime",
        )

    # The admin row must read errored for every error the result carries
    # (see ``nightly_error_parts``) — otherwise the Memory Visualizer
    # renders a failed dream as a successful nightly run (same contract as
    # the dream-pass wrapper below).
    error_parts = nightly_error_parts(result)
    if error_parts:
        try:
            run_async(
                mark_errored(
                    kind="nightly", job_id=job_id, error=" | ".join(error_parts)
                ),
                timeout=10,
            )
        except Exception:
            logger.warning(
                "Failed to mark nightly batch %s errored for user %s",
                job_id[:12],
                user_id[:12],
                exc_info=True,
            )
        return

    # The nightly fan-out is complete once every submitter has run —
    # even when the dream submitter took a provider batch path and only
    # ENQUEUED its pass (``result.dream_in_flight``). The dream batch
    # callbacks finalize ``dream_pass`` JobStatus rows only, never this
    # nightly row, so parking it at 'submitted' would leave it stuck
    # with nothing ever writing a terminal state until the 6h TTL
    # reaps it. Close it out as complete; ``dream_in_flight`` on the
    # persisted envelope tells consumers the dream's apply step is
    # still landing asynchronously via the BatchExecutor.
    try:
        run_async(
            mark_complete(kind="nightly", job_id=job_id, result=result),
            timeout=10,
        )
    except Exception:
        logger.warning(
            "Failed to mark nightly batch %s complete for user %s",
            job_id[:12],
            user_id[:12],
            exc_info=True,
        )


def execute_dream_pass_with_status(user_id: str, job_id: str, force: bool = False):
    """Run the dream pass in isolation and record JobStatus transitions.

    ``force`` has the pass's guard expire a fresh open pass of the account
    instead of skipping behind it (the admin trigger's ``?force=true``)."""
    from backend.copilot.dream.job_status import (
        mark_complete,
        mark_errored,
        update_status_phase,
    )
    from backend.copilot.dream.orchestrator import execute_dream_pass

    try:
        run_async(
            update_status_phase(kind="dream_pass", job_id=job_id, state="running"),
            timeout=10,
        )
    except Exception:
        logger.warning(
            "Failed to mark dream pass %s as running for user %s",
            job_id[:12],
            user_id[:12],
            exc_info=True,
        )

    try:
        result = run_async(
            execute_dream_pass(user_id, status_id=job_id, trigger="admin", force=force),
            timeout=SCHEDULER_DREAM_OPERATION_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.exception(
            "Admin-triggered dream pass crashed for user %s job %s",
            user_id[:12],
            job_id[:12],
        )
        try:
            run_async(
                mark_errored(
                    kind="dream_pass",
                    job_id=job_id,
                    error=f"{type(exc).__name__}: {exc}",
                ),
                timeout=10,
            )
        except Exception:
            logger.warning(
                "Failed to record errored status for dream pass %s", job_id[:12]
            )
        return

    # The Anthropic batch path returns ``DreamPassResult`` as soon as
    # the first phase submission is queued — the actual apply step
    # runs in the BatchExecutor's callback chain when phase 3 lands
    # (anywhere from minutes to ~1h later). In that case the dream
    # batch_callbacks own the final ``mark_complete`` / ``mark_errored``
    # transition; this wrapper must NOT close the row out early or
    # the GET status endpoint will report ``complete`` while the batch
    # is still processing.
    if (
        result.execution_path == "anthropic_batch"
        and not result.skipped
        and not result.error
    ):
        try:
            run_async(
                update_status_phase(
                    kind="dream_pass",
                    job_id=job_id,
                    state="submitted",
                    current_phase="consolidate",
                ),
                timeout=10,
            )
        except Exception:
            logger.warning(
                "Failed to flip dream pass %s to submitted for user %s",
                job_id[:12],
                user_id[:12],
                exc_info=True,
            )
        return

    if result.error:
        # A sync pass that returned an error result must surface as
        # errored, not complete — otherwise the Memory Visualizer renders
        # a failed dream as a successful one.
        try:
            run_async(
                mark_errored(
                    kind="dream_pass", job_id=job_id, error=result.error, result=result
                ),
                timeout=10,
            )
        except Exception:
            logger.warning(
                "Failed to mark dream pass %s errored for user %s",
                job_id[:12],
                user_id[:12],
                exc_info=True,
            )
        return

    try:
        run_async(
            mark_complete(kind="dream_pass", job_id=job_id, result=result),
            timeout=10,
        )
    except Exception:
        logger.warning(
            "Failed to mark dream pass %s complete for user %s",
            job_id[:12],
            user_id[:12],
            exc_info=True,
        )


def execute_community_rebuild_with_status(user_id: str, job_id: str):
    """Run a community rebuild and record JobStatus transitions."""
    from backend.copilot.dream.job_status import (
        mark_complete,
        mark_errored,
        update_status_phase,
    )

    try:
        run_async(
            update_status_phase(kind="rebuild", job_id=job_id, state="running"),
            timeout=10,
        )
    except Exception:
        logger.warning(
            "Failed to mark community rebuild %s as running for user %s",
            job_id[:12],
            user_id[:12],
            exc_info=True,
        )

    try:
        result = run_async(
            rebuild_communities_for_user(user_id),
            timeout=SCHEDULER_DREAM_OPERATION_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.exception(
            "Admin-triggered community rebuild crashed for user %s job %s",
            user_id[:12],
            job_id[:12],
        )
        try:
            run_async(
                mark_errored(
                    kind="rebuild",
                    job_id=job_id,
                    error=f"{type(exc).__name__}: {exc}",
                ),
                timeout=10,
            )
        except Exception:
            logger.warning(
                "Failed to record errored status for rebuild %s", job_id[:12]
            )
        return

    error = result.get("error")
    if error:
        # ``rebuild_communities_for_user`` never raises — failures land
        # in ``result['error']``. Same contract as the dream/nightly
        # wrappers above: an errored rebuild must surface as errored,
        # otherwise the Memory Visualizer toasts success on a rebuild
        # that deleted every :Community node and then crashed.
        try:
            run_async(
                mark_errored(kind="rebuild", job_id=job_id, error=error),
                timeout=10,
            )
        except Exception:
            logger.warning(
                "Failed to mark community rebuild %s errored for user %s",
                job_id[:12],
                user_id[:12],
                exc_info=True,
            )
        return

    try:
        run_async(
            mark_complete(kind="rebuild", job_id=job_id, result=result),
            timeout=10,
        )
    except Exception:
        logger.warning(
            "Failed to mark community rebuild %s complete for user %s",
            job_id[:12],
            user_id[:12],
            exc_info=True,
        )


# Each dream-system cron's body and crontab, by job-id prefix: nightly batch
# and skill learning at owner-local 03:00.
_MEMORY_CRONS: dict[str, tuple[Callable[..., object], str]] = {
    NIGHTLY_BATCH_JOB_PREFIX: (execute_nightly_batch_sync, "0 3 * * *"),
    SKILL_LEARNING_JOB_PREFIX: (execute_skill_learning_sync, "0 3 * * *"),
}
# A missed run is caught up only within this many seconds; None (the
# scheduler's default) catches it up however late. Skill learning's catch-up
# after downtime is capped to the same morning: at most one run (coalesce),
# and the pass re-checks every source's eligibility anyway.
_MEMORY_CRON_MISFIRE_GRACE: dict[str, int | None] = {
    SKILL_LEARNING_JOB_PREFIX: 6 * 3600,
}


def execute_expert_memory_cron(
    func: Callable[..., object], user_id: str, expert_id: str
) -> object:
    """A distinct reference so old binaries park expert-only job payloads."""
    return func(user_id=user_id, expert_id=expert_id)


def reconcile_memory_scope_crons() -> None:
    """System task, every ``RECONCILE_INTERVAL_MINUTES``: the dream-system
    crons back in step with the registry rows (``copilot/dream/
    scope_reconcile.py``). Safe on two schedulers at once."""
    if _scheduler_instance is None:
        logger.warning("Memory cron reconcile skipped: scheduler not running")
        return
    _scheduler_instance._reconcile_memory_crons()


def rebuild_due_communities_job() -> None:
    """System task, hourly: the weekly community rebuild of every scope that
    is due (``copilot/dream/community_sweep.py``), after removing the
    per-scope crons that did it before."""
    if _scheduler_instance is None:
        logger.warning("Community sweep skipped: scheduler not running")
        return
    _scheduler_instance._sweep_communities()


def listed_cron(job: JobObj) -> ListedCron | None:
    """The scope a dream-system job runs for, from its kwargs, and the
    timezone its trigger runs in; None when the kwargs name no scope."""
    try:
        scope = MemoryScope.build(job.kwargs["user_id"], job.kwargs.get("expert_id"))
    except (KeyError, ValueError):
        logger.warning("Memory cron %s names no memory scope; left alone", job.id)
        return None
    return ListedCron(
        job_id=job.id,
        scope=scope,
        timezone=_job_timezone_name(job),
        reconciled=job.name.endswith(RECONCILED_SUFFIX),
    )


class _SchedulerCrons:
    """``scope_reconcile.CronStore`` over this scheduler's own jobstore, off
    the event loop. Each write gives up after
    ``MEMORY_CRON_WRITE_TIMEOUT_SECONDS`` on a row another transaction holds,
    failing only its scope: cancelling the wait for it would leave the
    thread, and APScheduler's lock, held."""

    def __init__(self, scheduler: "Scheduler") -> None:
        self._scheduler = scheduler

    async def listing(self) -> list[ListedCron]:
        return await asyncio.to_thread(self._scheduler._memory_crons)

    async def add(
        self, job: DreamSystemJob, scope: MemoryScope, user_timezone: str
    ) -> None:
        """Register ``job`` of ``scope``, tagged as the reconcile's."""
        await _bounded_write(
            self._scheduler._add_memory_job,
            *_MEMORY_CRONS[job.job_id_prefix],
            job,
            scope,
            user_timezone,
            True,
        )

    async def drop(self, job: DreamSystemJob, scope: MemoryScope) -> None:
        await _bounded_write(self._scheduler._drop_memory_job, job, scope)

    async def remove(self, scope: MemoryScope) -> None:
        await _bounded_write(self._scheduler.remove_scope_memory_jobs, scope)


async def _bounded_write(call: Callable[..., object], *args: object) -> None:
    """``call`` off the event loop, its jobstore writes limited to
    ``MEMORY_CRON_WRITE_TIMEOUT_SECONDS`` (``asyncio.to_thread`` carries
    ``WRITE_TIMEOUT`` into the thread)."""
    token = WRITE_TIMEOUT.set(MEMORY_CRON_WRITE_TIMEOUT_SECONDS)
    try:
        await asyncio.to_thread(call, *args)
    finally:
        WRITE_TIMEOUT.reset(token)


def _removed(job: JobObj) -> bool:
    """Remove ``job``; False when another scheduler removed it first."""
    try:
        job.remove()
    except JobLookupError:
        return False
    return True


def _forget_dream_registration(scope: MemoryScope, job: DreamSystemJob) -> bool:
    """Bridge ``forget_registration`` onto the scheduler's event loop: whether
    the scope's row no longer records the cron. Never raises: a delete that
    cannot forget keeps its cron."""
    try:
        return run_async(
            forget_registration(scope, job),
            timeout=bridge_timeout(),
            cancel_on_timeout=True,
        )
    except Exception:
        logger.warning(
            "Failed to forget %s of %s", job.name, scope_label(scope), exc_info=True
        )
        return False


def refresh_near_expiry_credentials() -> None:
    """Keep max_instances guarding the sweep until every refresh finishes:
    people's sign-ins, then those teams and organizations own."""
    manager = IntegrationCredentialsManager()
    try:
        run_async(manager.refresh_idle_credentials(), timeout=None)
    except Exception:
        # Each sweep logs its own refresh failures; this keeps one that
        # can't even list its candidates from skipping the other.
        logger.exception("People's idle credential sweep failed")
    run_async(manager.refresh_idle_shared_credentials(), timeout=None)


def cleanup_oauth_tokens():
    """Clean up expired OAuth tokens from the database."""

    # Wait for completion
    async def _cleanup():
        db = get_database_manager_async_client()
        return await db.cleanup_expired_oauth_tokens()

    run_async(_cleanup())


def cleanup_auth_ip_events():
    """Delete sign-up and sign-in IP records past their retention."""

    async def _cleanup():
        db = get_database_manager_async_client()
        return await db.delete_expired_ip_events(config.auth_ip_event_retention_days)

    run_async(_cleanup())


def no_plan_api_activity_report():
    """Post the daily report of API activity by accounts without a plan."""
    return run_async(report_no_plan_api_activity())


def cleanup_failed_push_subscriptions():
    """Delete push subscriptions that have exceeded the failure threshold."""

    async def _cleanup():
        db = get_database_manager_async_client()
        return await db.cleanup_failed_push_subscriptions()

    run_async(_cleanup())


def check_expo_push_receipts():
    """Remove phones whose Expo delivery receipts say they are gone."""
    run_async(check_receipts())


def cleanup_platform_link_tokens():
    """Delete PlatformLinkToken rows expired beyond the retention window."""

    async def _cleanup():
        db = get_database_manager_async_client()
        return await db.cleanup_expired_platform_link_tokens()

    run_async(_cleanup())


def reconcile_stripe_tiers():
    """Reconcile all STRIPE-sourced user tiers against live Stripe state."""

    async def _reconcile():
        db = get_database_manager_async_client()
        return await db.reconcile_all_stripe_tiers()

    run_async(_reconcile(), timeout=STRIPE_RECONCILE_TIMEOUT_SECONDS)


def reconcile_paid_top_ups():
    """Activate paid top-ups whose credits were never activated."""

    async def _reconcile():
        db = get_database_manager_async_client()
        return await db.run_top_up_reconciliation()

    run_async(_reconcile(), timeout=TOP_UP_RECONCILE_TIMEOUT_SECONDS)


def resume_answered_runs():
    """Pick up runs whose last review was answered but which weren't queued again."""

    async def _resume():
        db = get_database_manager_async_client()
        return await db.resume_answered_runs()

    run_async(_resume(), timeout=RESUME_ANSWERED_RUNS_TIMEOUT_SECONDS)


def start_team_routines():
    """Start the runs of team experts' routines that are due."""
    run_async(start_due_team_routines(), timeout=TEAM_ROUTINES_TIMEOUT_SECONDS)


def send_trial_last_calls():
    """Queue the one-day reminder for trials set not to renew (SECRT-3324)."""

    async def _send():
        db = get_database_manager_async_client()
        return await db.send_trial_last_calls()

    run_async(_send(), timeout=TRIAL_LAST_CALL_TIMEOUT_SECONDS)


def sync_posthog_lifecycles():
    """Resend subscription status and lifecycle dates to PostHog (SECRT-2778).

    Only starts the sweep; it runs inside the database manager.
    """

    async def _start():
        db = get_database_manager_async_client()
        return await db.start_posthog_lifecycle_sweep()

    run_async(_start())


def erase_closed_accounts():
    """Erase the accounts closed from Settings, the paywall or by email
    (SECRT-2854).

    Only starts the sweep; it runs inside the database manager, which has the
    Prisma connection and the settings the erasure needs.
    """
    # Also stops a job persisted while the sweep was on.
    if not config.account_erasure_sweep_enabled:
        return

    async def _start():
        db = get_database_manager_async_client()
        return await db.start_account_erasure_sweep()

    run_async(_start())


def sweep_copilot_session_files():
    """Delete the Otto session files whose chat is gone (SECRT-4257).

    Runs here: the scheduler has the bucket, and asks the database manager
    which chats exist. The sweep itself refuses while switched off, also for a
    job persisted while it was on, and in a preview.

    Stopped at its timeout, so it never runs beside the next day's. It can stop
    anywhere: what is left is found again by the next run.
    """
    run_async(
        sweep_session_files(config),
        timeout=SESSION_FILE_SWEEP_TIMEOUT_SECONDS,
        cancel_on_timeout=True,
    )


def execution_accuracy_alerts():
    """Check execution accuracy and send alerts if drops are detected."""
    return report_execution_accuracy_alerts()


# The dream modules import the batch executor, whose package imports this
# module, so the dream jobs below import them where they run, as the other
# dream job bodies in this module do.


def execute_dream_pass_reaper() -> None:
    """Close the dream passes of every user that outlived their lease
    (``copilot/dream/reaper.py``). The run bounds itself, and that budget is
    what stops it: ``run_async``'s timeout frees the job thread should the
    event loop stall, but does not cancel the run."""
    from backend.copilot.dream.reaper import REAPER_BUDGET_SECONDS, reap_expired_passes

    run_async(reap_expired_passes(), timeout=REAPER_BUDGET_SECONDS + 30)


def execute_dream_pass_retention() -> None:
    """Delete the closed dream passes past their retention
    (``copilot/dream/retention.py``), bounded the same way."""
    from backend.copilot.dream.retention import (
        RETENTION_BUDGET_SECONDS,
        delete_expired_records,
    )

    run_async(
        delete_expired_records(config.dream_pass_retention_days),
        timeout=RETENTION_BUDGET_SECONDS + 60,
    )


class _SystemJobs(Protocol):
    """The call the dream pass jobs make on the scheduler, typed:
    ``BackgroundScheduler.add_job`` itself is unannotated."""

    def add_job(
        self,
        func: Callable[[], None],
        trigger: str | CronTrigger,
        *,
        id: str,
        replace_existing: bool,
        max_instances: int,
        jobstore: str,
        coalesce: bool = ...,
        minutes: int = ...,
    ) -> JobObj: ...


def _register_dream_pass_jobs(scheduler: _SystemJobs) -> None:
    """The two jobs over every user's DreamPass rows, registered once at
    start like the other system jobs: the reaper every
    ``REAPER_INTERVAL_MINUTES``, retention weekly (Sunday 05:30 UTC)."""
    from backend.copilot.dream.reaper import REAPER_INTERVAL_MINUTES

    scheduler.add_job(
        execute_dream_pass_reaper,
        id="dream_pass_reaper",
        trigger="interval",
        minutes=REAPER_INTERVAL_MINUTES,
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        jobstore=Jobstores.EXECUTION.value,
    )
    scheduler.add_job(
        execute_dream_pass_retention,
        CronTrigger(day_of_week="sun", hour=5, minute=30, timezone="UTC"),
        id="dream_pass_retention",
        replace_existing=True,
        max_instances=1,
        jobstore=Jobstores.EXECUTION.value,
    )


class _KeptScheduleJobs:
    """``add_job`` for the system jobs every start re-adds. An interval job whose
    interval is unchanged keeps its stored next run: re-added afresh, the run
    moves a whole interval past each restart, so a scheduler restarted more often
    than that never runs it."""

    def __init__(
        self,
        scheduler: BackgroundScheduler,
        stores: Mapping[str, ResilientSQLAlchemyJobStore],
    ):
        self._scheduler = scheduler
        self._stores = stores

    def add_job(
        self, func: Callable[..., object], *args: Any, **options: Any
    ) -> JobObj:
        trigger = args[0] if args else options.get("trigger")
        if trigger == "interval" and "next_run_time" not in options:
            stored = self._stored_job(options["id"], options["jobstore"])
            if stored is not None and _same_interval(stored.trigger, options):
                # None for a paused job, which stays paused.
                options["next_run_time"] = stored.next_run_time
        return self._scheduler.add_job(func, *args, **options)

    def _stored_job(self, job_id: str, jobstore: str) -> JobObj | None:
        store = self._stores.get(jobstore)
        if store is None:
            return None
        try:
            return store.lookup_job(job_id)
        except Exception as e:
            # The store creates its table at start, so a first start has none yet.
            if not _has_table(store):
                return None
            logger.warning(f"Stored job {job_id} unreadable, scheduling it afresh: {e}")
            return None


def _has_table(store: ResilientSQLAlchemyJobStore) -> bool:
    try:
        return inspect(store.engine).has_table(
            store.jobs_t.name, schema=store.jobs_t.schema
        )
    except Exception:
        # Can't tell: report the lookup failure rather than hide it.
        return True


def _same_interval(trigger: object, options: dict[str, Any]) -> bool:
    units = ("weeks", "days", "hours", "minutes", "seconds")
    interval = IntervalTrigger(
        **{unit: options[unit] for unit in units if unit in options}
    )
    return (
        isinstance(trigger, IntervalTrigger) and trigger.interval == interval.interval
    )


def ensure_embeddings_coverage():
    """
    Ensure all content types (store agents, blocks, docs) have embeddings for search.

    Processes ALL missing embeddings in batches of 10 per content type until 100% coverage.
    Missing embeddings = content invisible in hybrid search.

    Schedule: Runs every 6 hours (balanced between coverage and API costs).
    - Catches new content added between scheduled runs
    - Batch size 10 per content type: gradual processing to avoid rate limits
    - Manual trigger available via execute_ensure_embeddings_coverage endpoint
    """
    db_client = get_database_manager_client()
    stats = db_client.get_embedding_stats()

    # Check for error from get_embedding_stats() first
    if "error" in stats:
        logger.error(
            f"Failed to get embedding stats: {stats['error']} - skipping backfill"
        )
        return {
            "backfill": {"processed": 0, "success": 0, "failed": 0},
            "cleanup": {"deleted": 0},
            "error": stats["error"],
        }

    # Extract totals from new stats structure
    totals = stats.get("totals", {})
    without_embeddings = totals.get("without_embeddings", 0)
    coverage_percent = totals.get("coverage_percent", 0)

    total_processed = 0
    total_success = 0
    total_failed = 0

    if without_embeddings == 0:
        logger.info("All content has embeddings, skipping backfill")
    else:
        # Log per-content-type stats for visibility
        by_type = stats.get("by_type", {})
        for content_type, type_stats in by_type.items():
            if type_stats.get("without_embeddings", 0) > 0:
                logger.info(
                    f"{content_type}: {type_stats['without_embeddings']} items without embeddings "
                    f"({type_stats['coverage_percent']}% coverage)"
                )

        logger.info(
            f"Total: {without_embeddings} items without embeddings "
            f"({coverage_percent}% coverage) - processing all"
        )

        # Process in batches until no more missing embeddings
        while True:
            result = db_client.backfill_missing_embeddings(batch_size=100)

            total_processed += result["processed"]
            total_success += result["success"]
            total_failed += result["failed"]

            if result["processed"] == 0:
                # No more missing embeddings
                break

            if result["success"] == 0 and result["processed"] > 0:
                # All attempts in this batch failed - stop to avoid infinite loop
                logger.error(
                    f"All {result['processed']} embedding attempts failed - stopping backfill"
                )
                break

            # Small delay between batches to avoid rate limits
            sleep(1)

        logger.info(
            f"Embedding backfill completed: {total_success}/{total_processed} succeeded, "
            f"{total_failed} failed"
        )

    # Clean up orphaned embeddings for blocks and docs
    logger.info("Running cleanup for orphaned embeddings (blocks/docs)...")
    cleanup_result = db_client.cleanup_orphaned_embeddings()
    cleanup_totals = cleanup_result.get("totals", {})
    cleanup_deleted = cleanup_totals.get("deleted", 0)

    if cleanup_deleted > 0:
        logger.info(f"Cleanup completed: deleted {cleanup_deleted} orphaned embeddings")
        by_type = cleanup_result.get("by_type", {})
        for content_type, type_result in by_type.items():
            if type_result.get("deleted", 0) > 0:
                logger.info(
                    f"{content_type}: deleted {type_result['deleted']} orphaned embeddings"
                )
    else:
        logger.info("Cleanup completed: no orphaned embeddings found")

    return {
        "backfill": {
            "processed": total_processed,
            "success": total_success,
            "failed": total_failed,
        },
        "cleanup": {
            "deleted": cleanup_deleted,
        },
    }


# Monitoring functions are now imported from monitoring module


# Paused and fired-once rows are never deleted, so every scan over them is
# bounded rather than left to grow with the backlog.
_PARKED_SCAN_LIMIT = 1000

# A rolling deploy runs the outgoing pod beside this one until it exits (prod:
# ~10 s to ready, a 15 s preStop, a 300 s grace). The index is trusted only after
# a reconcile that began later, so rows that pod wrote unindexed are in it.
_SCHEDULE_INDEX_SETTLE_S = 600


def get_blocks() -> dict[str, type["AnyBlockSchema"]]:
    from backend.blocks import get_blocks as _impl

    return _impl()


async def rebuild_due_communities(
    expert_status: "ExpertStatusLookup", rebuild_timeout: float
) -> "SweepReport":
    from backend.copilot.dream.community_sweep import rebuild_due_communities as _impl

    return await _impl(expert_status, rebuild_timeout)


async def rebuild_communities_for_user(
    user_id: str,
    *,
    expert_id: str | None = None,
    force: bool = False,
    may_rebuild: Callable[[], Awaitable[bool]] | None = None,
) -> dict[str, Any]:
    from backend.copilot.graphiti.communities import (
        rebuild_communities_for_user as _impl,
    )

    return await _impl(
        user_id,
        expert_id=expert_id,
        force=force,
        may_rebuild=may_rebuild,
    )


class Jobstores(Enum):
    EXECUTION = "execution"
    BATCHED_NOTIFICATIONS = "batched_notifications"
    WEEKLY_NOTIFICATIONS = "weekly_notifications"
    MEMORY_CRON_RECONCILE = "memory_cron_reconcile"


def _record_graph_schedule_created(
    job_args: GraphExecutionJobArgs, job_obj: JobObj, *, title: str
) -> None:
    """Record a new agent/expert schedule. See ``schedule_events``."""
    if not job_args.schedule_id:
        return
    schedule_events.record_schedule_created(
        schedule_events.ScheduleCreatedRecord(
            user_id=job_args.user_id,
            schedule_id=job_args.schedule_id,
            title=title,
            target=product_analytics.schedule_target(
                expert_id=job_args.expert_id, is_copilot_turn=False
            ),
            expert_id=job_args.expert_id,
            organization_id=job_args.organization_id or None,
            cron=job_args.cron,
            graph_id=job_args.graph_id,
            next_run_time=_next_run_time_iso(job_obj) or None,
        )
    )


def _record_copilot_turn_schedule_created(
    job_args: CopilotTurnJobArgs, job_obj: JobObj, *, title: str
) -> None:
    """Record a new Autopilot/expert follow-up schedule. See ``schedule_events``."""
    if not job_args.schedule_id:
        return
    schedule_events.record_schedule_created(
        schedule_events.ScheduleCreatedRecord(
            user_id=job_args.user_id,
            schedule_id=job_args.schedule_id,
            title=title,
            target=product_analytics.schedule_target(
                expert_id=job_args.expert_id, is_copilot_turn=True
            ),
            expert_id=job_args.expert_id,
            organization_id=job_args.organization_id or None,
            cron=job_args.cron,
            run_at=job_args.run_at,
            session_id=job_args.session_id,
            next_run_time=_next_run_time_iso(job_obj) or None,
        )
    )


# A schedule create whose key holds a different schedule (HTTP 409): that
# key can never create one, so only a new key can.
_SCHEDULE_KEY_TAKEN = (
    "This conflicts with a schedule an earlier attempt made. Check your "
    "schedules before trying again."
)

# What a graph schedule create asks for, which a create sent again must match.
# The archive's mark and the skipped-runs notice are state, set later like
# ``next_run_time``.
_GRAPH_CREATE_FIELDS = set(GraphExecutionJobArgs.model_fields) - {
    "generation",
    "paused_by_expert_archive",
    "runs_skipped",
}
# What each of its runs is made of: a new name or time changes no run.
_GRAPH_RUN_FIELDS = _GRAPH_CREATE_FIELDS - {"agent_name", "cron"}


def _as_json(args: dict[str, Any]) -> str:
    """*args* as JSON text with sorted keys, for comparing two creates: in
    Python ``True == 1``, so a request sending ``1`` where the schedule holds
    ``true`` would match it."""
    return json.dumps(args, sort_keys=True)


# Patched by tests instead of ``asyncio.to_thread`` itself, which is shared.
_to_thread = asyncio.to_thread


# Private graph-job kwargs a workflow removal keeps: the receipt of the pause
# it may undo (``WorkflowRemovalReceipt``, its only reader and writer), and
# the removals whose undo arrived before their pause.
_CANCELLED_REMOVALS = "_cancelled_removals"
# ``_REMOVING_INSTALL`` marks the install-time job of a workflow being
# removed, by the removal's id; listings show it as ``removal_pending``. A
# generic resume refuses it: once the unlink commits it must stay stopped
# even if its delete never lands. So does a selected resume through any
# workflow but the one still recording the job. Undoing that removal clears it.
_REMOVAL_KWARGS = (_WORKFLOW_REMOVAL, _CANCELLED_REMOVALS, _REMOVING_INSTALL)
_MAX_CANCELLED_REMOVALS = 8


class _ExpertSelection(NamedTuple):
    """The expert schedule an owner chose to resume, as the Team page saw it."""

    expert_id: str
    workflow_id: str
    fingerprint: str


async def _installed_workflows(user_id: str, expert_id: str, graph_id: str) -> set[str]:
    installed = await experts_db().installed_workflow_ids(user_id, expert_id, graph_id)
    if installed is None:
        raise ConflictError("The expert is no longer active.")
    return installed


def _fires_alike(stored: BaseTrigger, built: BaseTrigger) -> bool:
    """Whether two cron triggers from ``_build_trigger``, which sets no start,
    end or jitter, fire at the same times. Triggers have no equality of their
    own, and a field's ignores a range's step (``0-30/5`` equals ``0-30/10``),
    so each field's text is compared, with the timezone."""
    return (
        isinstance(stored, CronTrigger)
        and isinstance(built, CronTrigger)
        and [str(field) for field in stored.fields]
        == [str(field) for field in built.fields]
        and str(stored.timezone) == str(built.timezone)
    )


def _resolve_timezone(user_timezone: str | None, user_id: str) -> str:
    if user_timezone:
        return user_timezone
    logger.warning(
        f"No timezone provided for user {user_id}, using UTC for scheduling. "
        f"Client should pass user's timezone for correct scheduling."
    )
    return "UTC"


def _build_trigger(
    *, cron: str | None, run_at: datetime | None, user_timezone: str
) -> Union[CronTrigger, DateTrigger]:
    if (cron is None) == (run_at is None):
        raise ValueError("Exactly one of `cron` or `run_at` must be provided")
    check_timezone_length(user_timezone)
    try:
        if cron is not None:
            return validate_cron(cron, user_timezone)
        return DateTrigger(run_date=run_at, timezone=user_timezone)
    except ZoneInfoNotFoundError as e:
        # A KeyError, which the API would turn into a 500, not a 400.
        raise ValueError(f"Unknown timezone {user_timezone!r}") from e


def _updated_graph_job_args(
    info: GraphExecutionJobInfo,
    *,
    name: str | None,
    cron: str | None,
    input_data: GraphInput | None,
    input_credentials: dict[str, CredentialsMetaInput] | None,
) -> GraphExecutionJobArgs:
    """The stored job args with each provided field replaced. Identity fields
    (schedule id, owner, graph, tenancy, expert) are never editable.

    New inputs or keys may fix what the skipped-runs notice is about, so the
    notice is dropped: its alert is out of date from then on, and a run of the
    edited schedule that fails the checks tells its owner again. A new name or
    time fixes nothing, and the notice stays as it was."""
    current = info.model_dump(include=set(GraphExecutionJobArgs.model_fields))
    overrides = {
        "agent_name": normalize_schedule_name(name) if name else None,
        "cron": cron,
        "input_data": input_data,
        "input_credentials": input_credentials,
    }
    edited = current | {k: v for k, v in overrides.items() if v is not None}
    if _refits(input_data, input_credentials):
        edited["runs_skipped"] = None
    return GraphExecutionJobArgs.model_validate(edited)


def _refits(
    input_data: GraphInput | None,
    input_credentials: dict[str, CredentialsMetaInput] | None,
) -> bool:
    """Whether an edit gives the schedule new inputs or keys: the only edit
    that can make a run pass the checks it failed."""
    return input_data is not None or input_credentials is not None


def _notice_state(notice: RunsSkipped | None) -> tuple[str, NoticeState] | None:
    """What the notice's writes compare the stored notice by: its generation
    and state."""
    return None if notice is None else (notice.generation, notice.state)


class _NoticeChange(BaseModel):
    """What a notice write does with the notice it read: answer without
    writing, or write *notice* (None drops it) and answer True once it lands."""

    model_config = ConfigDict(frozen=True)

    answer: bool
    write: bool = False
    notice: RunsSkipped | None = None


def _job_to_info(
    job: JobObj,
) -> Union[GraphExecutionJobInfo, CopilotTurnJobInfo, None]:
    """Materialize a polymorphic ``ScheduleInfo`` from an APScheduler job.

    Returns ``None`` if the job's kwargs don't deserialize as either kind
    (corrupted row or a schedule from a future code path).
    """
    job_kind = job.kwargs.get("kind", "graph")
    if job_kind == "graph":
        try:
            args = GraphExecutionJobArgs.model_validate(job.kwargs)
        except ValidationError:
            return None
        return GraphExecutionJobInfo.from_db(args, job)
    if job_kind == "copilot_turn":
        try:
            args = CopilotTurnJobArgs.model_validate(job.kwargs)
        except ValidationError:
            return None
        return CopilotTurnJobInfo.from_db(args, job)
    return None


def _index_entry(
    job_id: str, args: GraphExecutionJobArgs | CopilotTurnJobArgs
) -> ScheduleIndexEntry:
    """Build the index row for a schedule.

    *job_id* is passed separately because it must be the jobstore key
    (``job.id``): legacy rows can carry ``schedule_id=None`` in their kwargs
    even though the job itself is addressable.
    """
    return ScheduleIndexEntry(
        job_id=job_id,
        user_id=args.user_id,
        kind=args.kind,
        graph_id=args.graph_id if args.kind == "graph" else None,
        session_id=args.session_id if args.kind == "copilot_turn" else None,
        organization_id=args.organization_id or None,
        team_id=args.team_id,
        expert_id=args.expert_id,
    )


def _require_creator_may_run_it(
    user_id: str, organization_id: str | None, team_id: str | None
) -> None:
    """Refuse a new schedule whose creator may no longer run workflows where
    it is made: one check, asked of the database manager just before its job
    is written. Nothing is held across the validation before it, or across
    the call that asked for the schedule, so a membership change never waits
    for a create. A change that lands between this check and the write leaves
    a job that can't run: every fire checks its run again, in one call
    (`create_graph_execution`)."""
    if not run_async(
        get_database_manager_async_client().has_live_resource_access(
            user_id, organization_id, team_id, "execute"
        )
    ):
        raise ScheduleCreatorAccessRevoked(
            "You can no longer run workflows in this workspace, so the "
            "schedule wasn't created."
        )


class Scheduler(AppService):
    # Built by `run_service`, so a scheduler stopped before then has none.
    _scheduler: BackgroundScheduler | None = None
    _persistent_jobstores: dict[str, ResilientSQLAlchemyJobStore] = {}

    # Sidecar index for filtered schedule reads. ``None`` (not set up or
    # setup failed) or ``ready=False`` (backfill not yet complete) both
    # fall back to the full jobstore scan, so the index is never
    # load-bearing. Class-level defaults like the jobs cache below, so
    # every construction path has them.
    _schedule_index: ScheduleIndex | None = None
    _schedule_index_ready: bool = False
    _schedule_index_failure_version: int = 0
    _throwaway_dir: tempfile.TemporaryDirectory | None = None
    _block_load_error: Exception | None = None

    def __init__(
        self, register_system_tasks: bool = True, throwaway_jobstores: bool = False
    ):
        self.register_system_tasks = register_system_tasks
        # Test servers: jobs a real scheduler saved in the platform database
        # must not run in them, and their tests' schedules must not land there.
        self.throwaway_jobstores = throwaway_jobstores

    @property
    def scheduler(self) -> BackgroundScheduler:
        if self._scheduler is None:
            raise AttributeError("Scheduler has no APScheduler before run_service()")
        return self._scheduler

    @scheduler.setter
    def scheduler(self, scheduler: BackgroundScheduler) -> None:
        self._scheduler = scheduler

    @classmethod
    def get_port(cls) -> int:
        return config.execution_scheduler_port

    @classmethod
    def db_pool_size(cls) -> int:
        return config.scheduler_db_pool_size

    async def health_check(self) -> str:
        # Thread-safe health check with proper initialization handling
        if self._scheduler is None:
            raise UnhealthyServiceError("Scheduler is still initializing")

        # Check if we're in the middle of cleanup
        if self._shutting_down:
            return await super().health_check()

        # Normal operation - check if scheduler is running
        if not self.scheduler.running:
            raise UnhealthyServiceError("Scheduler is not running")
        if self._block_load_error is not None:
            raise UnhealthyServiceError(
                f"Loading the block registry failed: {self._block_load_error}"
            )

        return await super().health_check()

    def run_service(self):
        load_dotenv()

        # Initialize the event loop for async jobs
        global _event_loop
        _event_loop = asyncio.new_event_loop()

        # Use daemon thread since it should die with the main service
        global _event_loop_thread
        _event_loop_thread = threading.Thread(
            target=_event_loop.run_forever, daemon=True, name="SchedulerEventLoop"
        )
        _event_loop_thread.start()

        db_schema, db_url = self._jobstore_database()
        # Configure executors to limit concurrency without skipping jobs
        from apscheduler.executors.pool import ThreadPoolExecutor

        # Shared between the EXECUTION jobstore and the schedule index so
        # both live in the same pool/database.
        execution_engine = create_engine(
            url=db_url,
            pool_size=self.db_pool_size(),
            max_overflow=0,
        )
        self._schedule_index = ScheduleIndex(execution_engine, schema=db_schema)
        try:
            self._schedule_index.ensure_table()
        except Exception:
            # Two replicas racing create_all(), or a transient DB error. Keep
            # the index so writes still go through once the table exists;
            # every reconcile retries the setup.
            logger.exception(
                "Schedule index setup failed; filtered schedule reads fall back "
                "to the full jobstore scan until the backfill retries it"
            )

        self._persistent_jobstores = {
            Jobstores.EXECUTION.value: ResilientSQLAlchemyJobStore(
                engine=execution_engine,
                metadata=MetaData(schema=db_schema),
                # this one is pre-existing so it keeps the
                # default table name.
                tablename="apscheduler_jobs",
            ),
            Jobstores.BATCHED_NOTIFICATIONS.value: ResilientSQLAlchemyJobStore(
                engine=create_engine(
                    url=db_url,
                    pool_size=self.db_pool_size(),
                    max_overflow=0,
                ),
                metadata=MetaData(schema=db_schema),
                tablename="apscheduler_jobs_batched_notifications",
            ),
        }
        # Named reference so ``_get_active_jobs_cached`` can query the table
        # directly with a server-side filter — see that method for why the
        # stock ``get_all_jobs()`` isn't enough. It must stay the same
        # instance as the dict entry above: the filtered read goes through
        # ``ResilientSQLAlchemyJobStore._get_jobs``, which parks an
        # unrestorable row rather than deleting it.
        self._execution_jobstore = self._persistent_jobstores[Jobstores.EXECUTION.value]

        self.scheduler = StopSafeBackgroundScheduler(
            executors={
                "default": ThreadPoolExecutor(
                    max_workers=self.db_pool_size()
                ),  # Match DB pool size to prevent resource contention
            },
            job_defaults={
                "coalesce": True,  # Skip redundant missed jobs - just run the latest
                "max_instances": 1000,  # Effectively unlimited - never drop executions
                "misfire_grace_time": None,  # No time limit for missed jobs
            },
            jobstores={
                **self._persistent_jobstores,
                # These don't really need persistence
                Jobstores.WEEKLY_NOTIFICATIONS.value: MemoryJobStore(),
                Jobstores.MEMORY_CRON_RECONCILE.value: MemoryJobStore(),
            },
            logger=apscheduler_logger,
            timezone=ZoneInfo("UTC"),
        )

        if self.register_system_tasks:
            system_jobs = _KeptScheduleJobs(self.scheduler, self._persistent_jobstores)
            # ALERTS — empty the ten-minute debounce window. Runs every
            # minute so a condition raised at :01 goes out at :11, not at the
            # next quarter hour.
            system_jobs.add_job(
                flush_matured_alerts,
                id="flush_matured_alerts",
                trigger="interval",
                replace_existing=True,
                seconds=60,
                # Belt and braces. This only stops APScheduler double-firing
                # the RPC; the RPC returns as soon as the pass is spawned, so
                # the real guards are the in-process one in NotificationManager
                # and the per-user claim the work itself takes.
                max_instances=1,
                jobstore=Jobstores.BATCHED_NOTIFICATIONS.value,
            )

            # BRIEFINGS — hourly, because "07:30 in the user's own timezone"
            # is a different UTC hour for each of them.
            system_jobs.add_job(
                send_due_briefings,
                CronTrigger.from_crontab("30 * * * *"),
                id="send_due_briefings",
                kwargs={},
                replace_existing=True,
                max_instances=1,
                jobstore=Jobstores.WEEKLY_NOTIFICATIONS.value,
            )

            # TRIAL LAST CALL — hourly, so the one-day reminder goes out
            # within an hour of a canceled trial's last day starting.
            self.scheduler.add_job(
                send_trial_last_calls,
                CronTrigger.from_crontab("15 * * * *"),
                id="send_trial_last_calls",
                kwargs={},
                replace_existing=True,
                max_instances=1,
                jobstore=Jobstores.EXECUTION.value,
            )

            # Notification LATE EXECUTIONS ALERT
            system_jobs.add_job(
                report_late_executions,
                id="report_late_executions",
                trigger="interval",
                replace_existing=True,
                seconds=config.execution_late_notification_threshold_secs,
                jobstore=Jobstores.EXECUTION.value,
            )

            # Runs whose last answer was saved, but which weren't queued again
            system_jobs.add_job(
                resume_answered_runs,
                id="resume_answered_runs",
                trigger="interval",
                minutes=5,
                replace_existing=True,
                max_instances=1,
                jobstore=Jobstores.EXECUTION.value,
            )

            # What a team's expert does on its own: one check for all of them, as a
            # job of its own would belong to one person.
            system_jobs.add_job(
                start_team_routines,
                id="start_team_routines",
                trigger="interval",
                minutes=1,
                replace_existing=True,
                max_instances=1,
                jobstore=Jobstores.EXECUTION.value,
            )

            # Block Error Rate Monitoring
            system_jobs.add_job(
                report_block_error_rates,
                id="report_block_error_rates",
                trigger="interval",
                replace_existing=True,
                seconds=config.block_error_rate_check_interval_secs,
                jobstore=Jobstores.EXECUTION.value,
            )

            # Auth identity <-> platform User invariant. Heals any auth
            # identity that has no platform User row and pages when it had to.
            if config.auth_identity_orphan_sweep_enabled:
                system_jobs.add_job(
                    report_orphaned_auth_identities,
                    id="report_orphaned_auth_identities",
                    trigger="interval",
                    replace_existing=True,
                    max_instances=1,
                    seconds=config.auth_identity_orphan_check_interval_secs,
                    jobstore=Jobstores.EXECUTION.value,
                )

            # Account erasure: works through the closed accounts not erased
            # yet. Off by default (account_erasure_sweep_enabled).
            if config.account_erasure_sweep_enabled:
                system_jobs.add_job(
                    erase_closed_accounts,
                    id="erase_closed_accounts",
                    trigger="interval",
                    replace_existing=True,
                    max_instances=1,
                    seconds=config.account_erasure_sweep_interval_secs,
                    jobstore=Jobstores.EXECUTION.value,
                )

            # Otto session files of chats that are gone, daily. Off by default
            # (copilot_session_file_sweep), and never in a preview.
            if session_file_sweep_refusal(config) is None:
                system_jobs.add_job(
                    sweep_copilot_session_files,
                    id="sweep_copilot_session_files",
                    trigger="interval",
                    hours=24,
                    replace_existing=True,
                    max_instances=1,
                    jobstore=Jobstores.EXECUTION.value,
                )

            # Account erasures that started and did not finish, from the job
            # or the CLI. Runs whether the job is on or not.
            system_jobs.add_job(
                report_stalled_account_erasures,
                id="report_stalled_account_erasures",
                trigger="interval",
                replace_existing=True,
                max_instances=1,
                seconds=config.account_erasure_stall_check_interval_secs,
                jobstore=Jobstores.EXECUTION.value,
            )

            # Cloud Storage Cleanup - configurable interval
            system_jobs.add_job(
                cleanup_expired_files,
                id="cleanup_expired_files",
                trigger="interval",
                replace_existing=True,
                seconds=config.cloud_storage_cleanup_interval_hours
                * 3600,  # Convert hours to seconds
                jobstore=Jobstores.EXECUTION.value,
            )

            # OAuth Token Cleanup - configurable interval
            system_jobs.add_job(
                cleanup_oauth_tokens,
                id="cleanup_oauth_tokens",
                trigger="interval",
                replace_existing=True,
                seconds=config.oauth_token_cleanup_interval_hours
                * 3600,  # Convert hours to seconds
                jobstore=Jobstores.EXECUTION.value,
            )

            # Sign-in IP log retention - daily
            system_jobs.add_job(
                cleanup_auth_ip_events,
                id="cleanup_auth_ip_events",
                trigger="interval",
                hours=24,
                replace_existing=True,
                max_instances=1,
                jobstore=Jobstores.EXECUTION.value,
            )

            # Failed Push Subscription Cleanup - configurable interval
            system_jobs.add_job(
                cleanup_failed_push_subscriptions,
                id="cleanup_failed_push_subscriptions",
                trigger="interval",
                replace_existing=True,
                seconds=config.push_subscription_cleanup_interval_hours * 3600,
                jobstore=Jobstores.EXECUTION.value,
            )

            # Expo push receipts - every 15 minutes
            system_jobs.add_job(
                check_expo_push_receipts,
                id="check_expo_push_receipts",
                trigger="interval",
                minutes=15,
                replace_existing=True,
                max_instances=1,
                jobstore=Jobstores.EXECUTION.value,
            )

            # Platform Link Token Cleanup - configurable interval
            system_jobs.add_job(
                cleanup_platform_link_tokens,
                id="cleanup_platform_link_tokens",
                trigger="interval",
                replace_existing=True,
                seconds=config.platform_link_token_cleanup_interval_hours * 3600,
                jobstore=Jobstores.EXECUTION.value,
            )

            # Stripe Subscription Tier Reconciliation - configurable interval
            # Safety net for missed/lost Stripe webhooks: makes Stripe the
            # eventual source of truth for STRIPE-sourced tiers (incl. downgrades).
            system_jobs.add_job(
                reconcile_stripe_tiers,
                id="reconcile_stripe_tiers",
                trigger="interval",
                replace_existing=True,
                max_instances=1,  # Prevent overlapping sweeps
                seconds=config.stripe_tier_reconcile_interval_hours * 3600,
                jobstore=Jobstores.EXECUTION.value,
            )

            # Paid top-ups whose credits were never activated: the activation
            # failed after the charge. Activates each once Stripe confirms it.
            system_jobs.add_job(
                reconcile_paid_top_ups,
                id="reconcile_paid_top_ups",
                trigger="interval",
                replace_existing=True,
                max_instances=1,
                minutes=config.stripe_top_up_reconcile_interval_minutes,
                jobstore=Jobstores.EXECUTION.value,
            )

            # Execution Accuracy Monitoring - configurable interval
            system_jobs.add_job(
                execution_accuracy_alerts,
                id="report_execution_accuracy_alerts",
                trigger="interval",
                replace_existing=True,
                seconds=config.execution_accuracy_check_interval_hours
                * 3600,  # Convert hours to seconds
                jobstore=Jobstores.EXECUTION.value,
            )

            # Embedding Coverage - Every 6 hours
            # Ensures all approved agents have embeddings for hybrid search
            # Critical: missing embeddings = agents invisible in search
            system_jobs.add_job(
                ensure_embeddings_coverage,
                id="ensure_embeddings_coverage",
                trigger="interval",
                hours=6,
                # Due now rather than called inline below: run_service() is what
                # starts the event loop uvicorn binds the RPC port on.
                next_run_time=datetime.now(timezone.utc)
                + timedelta(
                    hours=0 if config.scheduler_startup_embedding_backfill else 6
                ),
                replace_existing=True,
                max_instances=1,  # Prevent overlapping runs
                misfire_grace_time=None,
                coalesce=True,
                jobstore=Jobstores.EXECUTION.value,
            )

            # Block Description Optimization - Every 24 hours
            # Generates concise LLM-optimized block descriptions for
            # agent generation. Only processes blocks missing descriptions.
            system_jobs.add_job(
                optimize_block_descriptions,
                id="optimize_block_descriptions",
                trigger="interval",
                hours=24,
                replace_existing=True,
                max_instances=1,
                jobstore=Jobstores.EXECUTION.value,
            )

            system_jobs.add_job(
                deliver_background_subtasks,
                id="deliver_background_subtasks",
                trigger="interval",
                seconds=5,
                replace_existing=True,
                max_instances=1,
                coalesce=True,
                jobstore=Jobstores.EXECUTION.value,
            )

            # Dream passes: close those that outlived their lease, and delete
            # the closed ones past their retention.
            _register_dream_pass_jobs(system_jobs)

            # Schedule Index Reconcile - Every 24 hours
            # Safety net for the best-effort index writes: re-adds rows a
            # failed write missed and clears rows for jobs APScheduler
            # auto-removed (fired one-shots) outside our delete path.
            system_jobs.add_job(
                reconcile_schedule_index,
                id="reconcile_schedule_index",
                trigger="interval",
                hours=24,
                replace_existing=True,
                max_instances=1,
                jobstore=Jobstores.EXECUTION.value,
            )

        self.scheduler.add_listener(job_listener, EVENT_JOB_EXECUTED | EVENT_JOB_ERROR)
        self.scheduler.add_listener(job_missed_listener, EVENT_JOB_MISSED)
        self.scheduler.add_listener(job_max_instances_listener, EVENT_JOB_MAX_INSTANCES)
        # Published before start: a system job due at start (such as the
        # schedule index reconcile) runs at once, on the scheduler's thread,
        # and reaches this instance only through _scheduler_instance.
        global _scheduler_instance
        _scheduler_instance = self
        self.scheduler.start()
        if self.register_system_tasks:
            # After start: until then get_job only sees pending jobs, not the
            # jobstore, so the "leave an unchanged job alone" check can't work.
            self._register_idle_credential_sweep()
            self._register_posthog_lifecycle_sweep()
            self._register_no_plan_activity_report()
            self._register_recording_purge()
            self._register_memory_cron_reconcile()
            self._register_community_sweep()
            # Off the startup path: a full scan of the jobstore.
            threading.Thread(
                target=self._drop_stored_misfire_graces,
                daemon=True,
                name="DropStoredMisfireGraces",
            ).start()
        self._report_parked_jobs()
        self._start_schedule_index_backfill()
        threading.Thread(
            target=self._load_blocks_once_serving,
            daemon=True,
            name="SchedulerBlockLoad",
        ).start()

        # Keep the service running since BackgroundScheduler doesn't block
        super().run_service()

    def _load_blocks_once_serving(self) -> None:
        """Load the block registry once the RPC server is up, then freeze it.

        The first add-schedule loads it inside graph validation otherwise. Not in
        ``run_service``: the server starts only after it, on the loop it hands over to.
        """
        while not (self.http_server and self.http_server.started):
            if not self.scheduler.running:
                return
            sleep(0.1)
        load_started = time.monotonic()
        try:
            block_count = len(get_blocks())
        except Exception as e:
            # Unhealthy, so the pod restarts as it did when this ran before serving.
            self._block_load_error = e
            logger.exception(f"[{self.service_name}] Loading the block registry failed")
            return
        logger.info(
            f"[{self.service_name}] Loaded {block_count} blocks in "
            f"{time.monotonic() - load_started:.1f}s"
        )
        # The serving lifespan froze the heap before the blocks existed.
        freeze_startup_heap()

    def _jobstore_database(self) -> tuple[str | None, str]:
        """Schema and URL of the jobstores and schedule index: the platform
        database, or a SQLite file of this process's own, removed at cleanup."""
        if not self.throwaway_jobstores:
            return _extract_schema_from_url(os.getenv("DIRECT_URL"))
        self._throwaway_dir = tempfile.TemporaryDirectory(
            prefix="scheduler-jobstores-", ignore_cleanup_errors=True
        )
        return None, f"sqlite:///{self._throwaway_dir.name}/jobs.sqlite"

    def _register_idle_credential_sweep(self) -> None:
        """Keep an existing daily job's overdue run or explicit pause intact."""
        job_id = "refresh_near_expiry_credentials"
        trigger = CronTrigger(hour=3, minute=0, timezone=timezone.utc)
        existing = self.scheduler.get_job(job_id, jobstore=Jobstores.EXECUTION.value)
        if (
            existing is not None
            and str(existing.trigger) == str(trigger)
            and _job_timezone_name(existing) == "UTC"
        ):
            return
        self.scheduler.add_job(
            refresh_near_expiry_credentials,
            id=job_id,
            trigger=trigger,
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            misfire_grace_time=None,
            jobstore=Jobstores.EXECUTION.value,
        )

    # Paused and fired-once rows are never deleted, so this scan is bounded
    # rather than left to grow with the backlog — startup precedes the RPC port.
    def _report_parked_jobs(self) -> None:
        """Parking is recoverable but silent — startup has to say it happened."""
        for alias, store in self._persistent_jobstores.items():
            try:
                parked = store.get_parked_job_ids(limit=_PARKED_SCAN_LIMIT)
            except Exception as e:
                logger.error(f"Could not check jobstore '{alias}' for parked jobs: {e}")
                continue
            if len(parked) == _PARKED_SCAN_LIMIT:
                logger.error(
                    f"at least {len(parked)} job(s) in jobstore '{alias}' are PARKED "
                    "and will not run until repaired; the startup scan stopped at "
                    f"its cap: {parked}"
                )
            elif parked:
                logger.error(
                    f"{len(parked)} job(s) in jobstore '{alias}' are PARKED and will "
                    f"not run until repaired: {parked}"
                )

    def _drop_stored_misfire_graces(self) -> None:
        """Put user schedules saved before the job defaults on them: their stored
        one-second grace skips any run that fires over a second late. Selected
        by function, because the memory crons' grace is deliberate."""
        dropped = 0
        token = WRITE_TIMEOUT.set(MEMORY_CRON_WRITE_TIMEOUT_SECONDS)
        try:
            # The store's own bounded read, so the scan holds no APScheduler lock.
            for job in self._execution_jobstore._get_jobs(
                statement_timeout=MEMORY_CRON_LISTING_TIMEOUT_SECONDS
            ):
                if (
                    job.func_ref not in _USER_SCHEDULE_FUNC_REFS
                    or job.misfire_grace_time is None
                ):
                    continue
                try:
                    self.scheduler.modify_job(
                        job.id,
                        jobstore=Jobstores.EXECUTION.value,
                        misfire_grace_time=None,
                    )
                except JobLookupError:
                    continue  # Deleted since the scan.
                except Exception:
                    logger.warning(
                        f"Could not drop the misfire grace of schedule {job.id}; "
                        "the next start retries it",
                        exc_info=True,
                    )
                    continue
                dropped += 1
        except Exception:
            logger.exception(
                f"Dropping stored misfire graces stopped after {dropped} schedule(s)"
            )
            return
        finally:
            WRITE_TIMEOUT.reset(token)
        logger.info(f"Dropped the misfire grace of {dropped} stored user schedule(s)")

    def cleanup(self):
        # `run_service` builds the scheduler before it starts it, and a stopped
        # scheduler's `shutdown()` raises.
        if self._scheduler is not None and self._scheduler.running:
            logger.info("⏳ Shutting down scheduler...")
            self.scheduler.shutdown(wait=True)

        global _event_loop
        if _event_loop:
            logger.info("⏳ Closing event loop...")
            _event_loop.call_soon_threadsafe(_event_loop.stop)

        global _event_loop_thread
        if _event_loop_thread:
            logger.info("⏳ Waiting for event loop thread to finish...")
            _event_loop_thread.join(timeout=SCHEDULER_OPERATION_TIMEOUT_SECONDS)

        # Explicitly: a forked service process ends in os._exit, which skips the
        # directory's own finalizer.
        if self._throwaway_dir is not None:
            self._throwaway_dir.cleanup()

        super().cleanup()

    def _persist_schedule(
        self,
        *,
        dispatch_func,
        job_args: GraphExecutionJobArgs | CopilotTurnJobArgs,
        trigger,
        name: str | None,
        replaces: list[str] | None = None,
        replace_existing: bool = True,
    ) -> JobObj:
        """Register *job_args* with APScheduler.

        Centralizes the ``add_job`` call shape so all scheduled jobs use the
        same persistence flags (jobstore, JSON-mode kwargs serialization that
        round-trips datetimes correctly, and ``id=schedule_id`` so the row is
        addressable by our generated UUID). A job already under that id is
        replaced, unless *replace_existing* is False: then
        ``ConflictingIdError`` is raised and the job is left as it was.
        """
        assert job_args.schedule_id is not None
        kwargs = job_args.model_dump(mode="json")
        _check_schedule_size(kwargs)
        # Counting the owner's schedules and what they store, and adding this
        # one, are one step: two creates that both counted the last free slot
        # would both take it (#16910). The lock holds through the index row and
        # the cache invalidation, which the next count reads. It serializes the
        # creates of one scheduler process. Rollouts recreate the scheduler, so
        # two never run at once there. A pod deleted outside a rollout, or a
        # drained node, can briefly overlap its replacement, and in that
        # window an account can go one over its limit.
        with self._schedule_capacity_lock:
            self._check_schedule_capacity(job_args, replaces=replaces)
            self._check_schedule_storage(job_args, kwargs, replaces=replaces)
            job = self.scheduler.add_job(
                dispatch_func,
                kwargs=kwargs,
                # Copilot and routine callers pass names no request model bounds.
                name=name[:MAX_SCHEDULE_NAME_LENGTH] if name else name,
                trigger=trigger,
                jobstore=Jobstores.EXECUTION.value,
                replace_existing=replace_existing,
                id=job_args.schedule_id,
            )
            # Index AFTER add_job: a pre-add row would race the read path's
            # dangling-row cleanup (row visible, job not yet persisted → row
            # deleted → schedule invisible until reconcile).
            self._upsert_schedule_index_row(job.id, job_args)
            # Invalidate the read cache so the new job shows up on the next
            # ``get_execution_schedules`` call instead of waiting up to
            # ``_JOBS_CACHE_TTL_S`` seconds for the cached list to expire.
            self._invalidate_jobs_cache()
        return job

    def _check_schedule_capacity(
        self,
        job_args: GraphExecutionJobArgs | CopilotTurnJobArgs,
        replaces: list[str] | None = None,
    ) -> None:
        """Refuse a new schedule once its owner holds the per-user limit.
        A job that replaces one under its own id, or takes the place of the
        jobs named in *replaces*, adds nothing and is always allowed."""
        assert job_args.schedule_id is not None
        if (
            self.scheduler.get_job(
                job_args.schedule_id, jobstore=Jobstores.EXECUTION.value
            )
            is not None
        ):
            return
        limit = config.max_schedules_per_user
        held = self._schedule_count(job_args.user_id, replaces=replaces)
        if held >= limit:
            raise ScheduleLimitError(
                f"You already have {held} schedules, the most one account "
                f"can have ({limit}). Delete one to add another."
            )

    def _schedule_count(self, user_id: str, replaces: list[str] | None = None) -> int:
        """How many schedules *user_id* holds, paused ones included.

        A pause clears ``next_run_time`` without giving up the schedule, so a
        paused one still counts; a spent one-shot is removed rather than
        cleared, so nothing dead does.
        """
        replaced = set(replaces or ())
        return sum(job.id not in replaced for job in self._held_jobs(user_id))

    def _check_schedule_storage(
        self,
        job_args: GraphExecutionJobArgs | CopilotTurnJobArgs,
        kwargs: dict[str, Any],
        replaces: list[str] | None = None,
    ) -> None:
        """Refuse a schedule that would take what its owner and their
        organization store in schedules past the storage limit."""
        replaced = {job_args.schedule_id, *(replaces or ())}
        held = self._held_jobs(job_args.user_id, job_args.organization_id or None)
        # Without the skipped-runs notices, the scheduler's state: an owner at
        # the limit can still make the edit that fixes a schedule.
        total = _stored_size(_without_notice(kwargs)) + sum(
            _stored_size(_without_notice(job.kwargs))
            for job in held
            if job.id not in replaced
        )
        limit = config.max_schedule_storage_bytes
        if total > limit:
            raise ScheduleLimitError(
                f"Your schedules and your organization's can store {limit:,} "
                f"bytes together, and this one would take them to {total:,}. "
                "Shorten its inputs or delete a schedule and try again."
            )

    def _held_jobs(
        self, user_id: str, organization_id: str | None = None
    ) -> list[JobObj]:
        """*user_id*'s schedules and, with an organization, every schedule
        tagged with it, paused ones included."""
        if not self._persistent_jobstores:
            # Not started through run_service, so there is no filtered scan.
            jobs = self.scheduler.get_jobs(jobstore=Jobstores.EXECUTION.value)
        else:
            jobs = self._get_schedule_jobs(
                user_id=user_id,
                graph_id=None,
                session_id=None,
                kind=None,
                organization_id=organization_id,
                include_paused=True,
            )
        # What the index holds: a briefing or memory job names its user too.
        return [
            job
            for job in jobs
            if (
                job.kwargs.get("user_id") == user_id
                or (
                    organization_id is not None
                    and job.kwargs.get("organization_id") == organization_id
                )
            )
            and _job_to_info(job) is not None
        ]

    @expose
    def add_graph_execution_schedule(
        self,
        user_id: str,
        graph_id: str,
        graph_version: int,
        cron: str,
        input_data: GraphInput,
        input_credentials: dict[str, CredentialsMetaInput],
        name: Optional[str] = None,
        user_timezone: str | None = None,
        organization_id: Optional[str] = None,
        team_id: Optional[str] = None,
        expert_id: Optional[str] = None,
        schedule_id: Optional[str] = None,
    ) -> GraphExecutionJobInfo:
        """Create a recurring agent schedule.

        *schedule_id* is the caller's key for this create, sent again with a
        retry, and becomes the schedule's id: a create sent again after its
        answer was lost gets the schedule it made, not a second one. Nothing
        is ever replaced; any other create under that id is refused with a
        ``ConflictError``.
        """
        if schedule_id is not None:
            # A UUID, so it can't take the id of a system job sharing the
            # jobstore (``ValueError`` otherwise).
            schedule_id = str(uuid.UUID(schedule_id))
        name = normalize_schedule_name(name)

        if expert_id is not None:
            expert_scope = run_async(
                experts_db().resolve_private_expert_tenancy(user_id, expert_id)
            )
            if organization_id is not None and expert_scope != (
                organization_id,
                team_id,
            ):
                raise ValueError(
                    f"Expert #{expert_id} does not belong to the requested workspace"
                )
            organization_id, team_id = expert_scope

        if not organization_id and team_id is None:
            resolved_scope = run_async(
                get_database_manager_async_client().resolve_unique_library_agent_scope(
                    user_id,
                    graph_id,
                    graph_version,
                )
            )
            if resolved_scope is None:
                raise ValueError(f"Graph #{graph_id} has no unique schedule tenant")
            organization_id, team_id = resolved_scope

        user_timezone = _resolve_timezone(user_timezone, user_id)
        trigger = _build_trigger(cron=cron, run_at=None, user_timezone=user_timezone)
        job_args = GraphExecutionJobArgs(
            generation=str(uuid.uuid4()),
            schedule_id=schedule_id or str(uuid.uuid4()),
            user_id=user_id,
            graph_id=graph_id,
            graph_version=graph_version,
            agent_name=name,
            cron=cron,
            input_data=input_data,
            input_credentials=input_credentials,
            organization_id=organization_id or "",
            team_id=team_id,
            expert_id=expert_id,
        )
        # Ahead of validation, the account's limit and the created record: a
        # create sent again adds nothing, so it is neither refused nor counted.
        if schedule_id is not None:
            replayed = self._replayed_graph_schedule(job_args, trigger)
            if replayed is not None:
                return replayed

        # Chat can also schedule a graph with no installation. Distinguish
        # that case from an installation removed while validation was in flight.
        installations = (
            run_async(_installed_workflows(user_id, expert_id, graph_id))
            if expert_id
            else set()
        )
        # Validate the graph before scheduling to prevent runtime failures
        # We don't need the return value, just want the validation to run
        run_async(
            execution_utils.validate_and_construct_node_execution_input(
                graph_id=graph_id,
                user_id=user_id,
                graph_inputs=input_data,
                graph_version=graph_version,
                graph_credentials_inputs=input_credentials,
                organization_id=organization_id,
                team_id_restriction=team_id,
            )
        )
        if expert_id is not None:
            # Each run would be refused for a key the expert was never
            # granted, and a scheduled run's refusal is only logged.
            run_async(
                execution_utils._enforce_expert_credential_scope(
                    user_id, expert_id, input_credentials
                )
            )
        _require_creator_may_run_it(user_id, organization_id, team_id)

        try:
            with (
                workflow_creation_lock(user_id, expert_id)
                if expert_id
                else nullcontext()
            ) as lease:
                if expert_id and installations != run_async(
                    _installed_workflows(user_id, expert_id, graph_id)
                ):
                    raise ConflictError("Installed workflows changed. Please retry.")
                if expert_id and lease is not None and installations:
                    owned = lease
                    schema, url = _platform_database()
                    guard = active_installation(
                        url,
                        schema,
                        expert_id,
                        installations,
                        require_unpaused=False,
                        held=lambda: lease_held(owned),
                    )
                else:
                    guard = nullcontext()
                with guard:
                    job = self._persist_schedule(
                        dispatch_func=execute_graph,
                        job_args=job_args,
                        trigger=trigger,
                        name=name,
                        replace_existing=False,
                    )
        except ConflictingIdError:
            # Sent again while this copy validated, and that one got in first.
            replayed = self._replayed_graph_schedule(job_args, trigger)
            if replayed is None:  # And deleted again since.
                raise ConflictError(_SCHEDULE_KEY_TAKEN) from None
            return replayed
        except ScheduleLimitError:
            # The account's limit, perhaps filled by that other copy getting
            # in between this one's lookup of its key and its count.
            replayed = self._replayed_graph_schedule(job_args, trigger)
            if replayed is None:
                raise
            return replayed
        logger.info(
            f"Added job {job.id} with cron schedule '{cron}' in timezone "
            f"{user_timezone}"
        )
        _record_graph_schedule_created(
            job_args, job, title=name or "Scheduled agent run"
        )
        return GraphExecutionJobInfo.from_db(job_args, job)

    def _replayed_graph_schedule(
        self, job_args: GraphExecutionJobArgs, trigger: CronTrigger | DateTrigger
    ) -> GraphExecutionJobInfo | None:
        """The schedule an earlier attempt at this create made under its key,
        or None when there is none yet.

        A key names one create by one account. Anything else under it,
        another account's schedule included, is a ``ConflictError``: never
        answered with, and never replaced.
        """
        assert job_args.schedule_id is not None
        job = self.scheduler.get_job(
            job_args.schedule_id, jobstore=Jobstores.EXECUTION.value
        )
        if job is None:
            return None
        info = _job_to_info(job)
        if not (
            isinstance(info, GraphExecutionJobInfo)
            and _as_json(info.model_dump(mode="json", include=_GRAPH_CREATE_FIELDS))
            == _as_json(job_args.model_dump(mode="json", include=_GRAPH_CREATE_FIELDS))
            and _fires_alike(job.trigger, trigger)
        ):
            raise ConflictError(_SCHEDULE_KEY_TAKEN)
        # A create can persist its job and stop before indexing it; repair without replacing a later create's row.
        self._upsert_schedule_index_row(job.id, info, replace_existing=False)
        logger.info(f"Create of schedule {job.id} was sent again; answered with it")
        return info

    @expose
    def add_copilot_turn_schedule(
        self,
        user_id: str,
        message: str,
        session_id: str | None = None,
        cron: str | None = None,
        run_at: datetime | None = None,
        name: Optional[str] = None,
        user_timezone: str | None = None,
        cap_retry_count: int = 0,
        expert_lookup_retry_count: int = 0,
        plan_lookup_retry_count: int = 0,
        limits_retry_count: int = 0,
        organization_id: str | None = None,
        team_id: str | None = None,
        expert_id: str | None = None,
        routine_id: str | None = None,
        credential_pins: CredentialPins | None = None,
        routine_schedule_id: str | None = None,
        usage_wait_count: int = 0,
        plan_ended_wait_count: int = 0,
        rollout_wait_count: int = 0,
        purpose: Literal["followup", "resume", "send"] = "followup",
        schedule_id: str | None = None,
        created_at: datetime | None = None,
        replaces_schedule_ids: list[str] | None = None,
        permissions: CopilotPermissions | None = None,
        plan_hold: bool = False,
    ) -> CopilotTurnJobInfo:
        """Schedule a copilot turn at a future time.

        When *session_id* is ``None`` the executor creates a fresh chat
        at fire time in the persisted Otto or expert scope and routes
        the turn into it. Otherwise the turn resumes the named (existing)
        session with its full history, after re-validating that scope.

        The ``*_retry_count`` arguments are set internally to bound their
        respective transient retry paths; normal callers should leave them at 0.

        *purpose* ``"resume"`` / ``"send"`` marks a chat's turn at the budget
        reset; it comes with the chat's own *schedule_id*
        (``at_reset_schedule_id``), so adding it again replaces the earlier
        job. *created_at* is passed only when putting a job back, to keep when
        it was first set; a job put back after the user set a newer one
        under the same id while it ran doesn't overwrite that one (see
        ``_put_back_onto``).

        *replaces_schedule_ids* names jobs this one takes the place of, so a
        routine given a new cadence is not refused for its own current jobs.

        *permissions* is the filter of the turn making the schedule; every
        fire runs under it.

        *plan_hold* marks the hourly re-check of a held follow-up, held for
        an ended plan or for organizations off for its owner, which isn't
        recorded as a new follow-up.
        """
        # Mirror add_graph_execution_schedule: validate the expert scope at
        # creation (active, owned, PRIVATE) and pin the schedule to the
        # owner's personal tenancy, instead of persisting a job that can only
        # ever skip at fire time.
        if expert_id is not None:
            organization_id, team_id = run_async(
                experts_db().resolve_private_expert_tenancy(user_id, expert_id)
            )

        if purpose != "followup" and schedule_id and created_at is not None:
            newer = self._newer_at_reset_job(schedule_id, created_at)
            if newer is not None and purpose == "resume":
                # Set again while this one ran: the newer resume stands.
                return newer
            if newer is not None:
                message, created_at = _put_back_onto(newer, message)

        user_timezone = _resolve_timezone(user_timezone, user_id)
        trigger = _build_trigger(cron=cron, run_at=run_at, user_timezone=user_timezone)
        job_args = CopilotTurnJobArgs(
            schedule_id=schedule_id or str(uuid.uuid4()),
            user_id=user_id,
            session_id=session_id,
            message=message,
            cron=cron,
            run_at=run_at,
            cap_retry_count=cap_retry_count,
            expert_lookup_retry_count=expert_lookup_retry_count,
            plan_lookup_retry_count=plan_lookup_retry_count,
            limits_retry_count=limits_retry_count,
            usage_wait_count=usage_wait_count,
            plan_ended_wait_count=plan_ended_wait_count,
            rollout_wait_count=rollout_wait_count,
            user_timezone=user_timezone,
            organization_id=organization_id,
            team_id=team_id,
            expert_id=expert_id,
            routine_id=routine_id,
            credential_pins=credential_pins or {},
            routine_schedule_id=routine_schedule_id,
            purpose=purpose,
            created_at=created_at or datetime.now(timezone.utc),
            permissions=permissions,
        )
        if purpose != "followup":
            default_name = AT_RESET_JOB_NAMES[purpose]
        elif session_id:
            default_name = f"copilot turn (session {session_id[:8]})"
        else:
            default_name = "copilot turn (new chat)"
        job = self._persist_schedule(
            dispatch_func=execute_copilot_turn,
            job_args=job_args,
            trigger=trigger,
            name=name or default_name,
            replaces=replaces_schedule_ids,
        )
        session_label = session_id[:12] if session_id else "<new>"
        logger.info(
            f"Added copilot-turn job {job.id} ({trigger.__class__.__name__}) "
            f"for session {session_label} in timezone {user_timezone}"
        )
        # The feed and the schedule metrics count a follow-up when it is set,
        # and each time a refused fire is retried, but not each hourly
        # re-check of one held for an ended plan or for organizations off,
        # which would count it every hour for up to 90 days. An at-reset turn,
        # put back under its own id whenever it can't fire yet, is never
        # counted.
        if purpose == "followup" and not plan_hold:
            _record_copilot_turn_schedule_created(
                job_args, job, title=name or message[:80] or "Follow-up"
            )
        return CopilotTurnJobInfo.from_db(job_args, job)

    def _newer_at_reset_job(
        self, schedule_id: str, than: datetime
    ) -> CopilotTurnJobInfo | None:
        """The job under *schedule_id*, if it was set after *than*."""
        job = self.scheduler.get_job(schedule_id, jobstore=Jobstores.EXECUTION.value)
        info = _job_to_info(job) if job else None
        if not isinstance(info, CopilotTurnJobInfo) or info.created_at is None:
            return None
        return info if info.created_at > than else None

    @expose
    def cancel_at_reset_turn(
        self, user_id: str, session_id: str, kind: AtResetKind
    ) -> bool:
        """Remove a chat's resume or send at the budget reset, if it has one.

        Idempotent and quiet when there is nothing to remove: the chat route
        calls this whenever the user sends a message, so a missing job is the
        usual case rather than an error. Returns whether a job was removed.
        """
        job_id = at_reset_schedule_id(kind, session_id)
        job = self.scheduler.get_job(job_id, jobstore=Jobstores.EXECUTION.value)
        info = _job_to_info(job) if job else None
        if job is not None and (info is None or info.user_id != user_id):
            return False
        # Remembered even with no job to remove: it may be running right
        # now, about to fire or to put itself back.
        _remember_at_reset_cancel(job_id)
        if job is None:
            return False
        job.remove()
        # Its index row stays for the next listing to drop. The chat's next
        # turn at reset reuses this id, and that drop puts back the row of a
        # job set again meanwhile, which a delete here would not.
        self._invalidate_jobs_cache()
        logger.info(f"Removed {kind}-at-reset job for session {session_id[:12]}")
        return True

    @expose
    def delete_graph_execution_schedule(
        self,
        schedule_id: str,
        user_id: str,
        organization_id: str | None = None,
        team_ids: list[str] | None = None,
        paused_by_removal: str | None = None,
        graph_id: str | None = None,
        generation: str | None = None,
    ) -> Union[GraphExecutionJobInfo, CopilotTurnJobInfo]:
        """Delete a schedule by id, regardless of kind.

        Endpoint name kept for wire back-compat; the client binding is
        ``SchedulerClient.delete_schedule`` and accepts both graph and
        copilot-turn schedules.

        Workflow removal passes *paused_by_removal*, the receipt of the pause
        it made, the workflow's *graph_id* and the *generation* of the job it
        paused: it deletes only after the unlink commits, by when the id may
        belong to a newer job. Only that job, still paused and carrying no
        other removal's receipt, is deleted, or the install-time job this
        removal marked whatever receipt it carries; any other is reported not
        found.
        A job stored before generations has none, so a legacy job is matched
        by graph instead.
        """
        with self._jobstore_locked():
            job, info = self._authorized_job(
                schedule_id,
                user_id,
                action="delete",
                organization_id=organization_id,
                team_ids=team_ids,
            )
            if paused_by_removal is not None:
                receipt = WorkflowRemovalReceipt.read(job.kwargs)
                if not (
                    isinstance(info, GraphExecutionJobInfo)
                    and job.next_run_time is None
                    and (graph_id is None or info.graph_id == graph_id)
                    and info.generation == generation
                    and (
                        receipt is None
                        or receipt.removal_id == paused_by_removal
                        # Its own install-time job, still paused under the
                        # receipt of another installation's removal.
                        or job.kwargs.get(_REMOVING_INSTALL) == paused_by_removal
                    )
                ):
                    logger.info(
                        f"Not deleting job {schedule_id}: it is no longer the "
                        "schedule the workflow removal paused"
                    )
                    raise NotFoundError(f"Job #{schedule_id} not found.")
            logger.info(f"Deleting job {schedule_id} (kind={info.kind})")
            job.remove()
        self._delete_schedule_index_row(schedule_id)
        # Invalidate the read cache so the deletion shows up immediately
        # on the next ``get_execution_schedules`` call.
        self._invalidate_jobs_cache()
        return info

    @expose
    def get_execution_schedule(
        self,
        schedule_id: str,
        user_id: str,
        organization_id: str | None = None,
        team_ids: list[str] | None = None,
    ) -> Union[GraphExecutionJobInfo, CopilotTurnJobInfo]:
        _, info = self._authorized_job(
            schedule_id,
            user_id,
            action="view",
            organization_id=organization_id,
            team_ids=team_ids,
        )
        return info

    @expose
    def update_graph_execution_schedule(
        self,
        schedule_id: str,
        user_id: str,
        name: Optional[str] = None,
        cron: Optional[str] = None,
        user_timezone: Optional[str] = None,
        input_data: Optional[GraphInput] = None,
        input_credentials: Optional[dict[str, CredentialsMetaInput]] = None,
        organization_id: str | None = None,
        team_ids: list[str] | None = None,
    ) -> GraphExecutionJobInfo:
        """Change an agent schedule's name, timing or inputs in place.

        The job keeps its id, owner, graph and tenancy, so every reference to
        it (Library links, the schedule index, run attribution) stays valid.
        Trigger, kwargs and name land in one ``modify_job`` call, which the
        jobstore writes as a single row update: a concurrent reader sees the
        old schedule or the new one, never a mix. Omitted fields keep their
        current value, and a paused schedule stays paused.

        New inputs are checked against the graph before the jobstore lock is
        taken, since the check reads the database. The job is then read again
        under the lock and the write built from that read, so a pause or
        resume landing in between keeps its next run time and its archive
        mark, and that write is what the size limits are checked against.
        """
        if _refits(input_data, input_credentials):
            self._validate_schedule_inputs(
                schedule_id,
                user_id,
                name,
                cron,
                input_data,
                input_credentials,
                organization_id=organization_id,
                team_ids=team_ids,
            )
        # Measured and written under the lock _persist_schedule holds, so two
        # edits or a create can't both take the last of the storage budget.
        with self._schedule_capacity_lock:
            _, info = self._authorized_graph_job(
                schedule_id, user_id, organization_id=organization_id, team_ids=team_ids
            )
            measured = _updated_graph_job_args(
                info,
                name=name,
                cron=cron,
                input_data=input_data,
                input_credentials=input_credentials,
            )
            self._check_schedule_storage(
                measured, measured.model_dump(mode="json"), replaces=[schedule_id]
            )
            with self._jobstore_locked():
                job, info = self._authorized_graph_job(
                    schedule_id,
                    user_id,
                    organization_id=organization_id,
                    team_ids=team_ids,
                )
                job_args = _updated_graph_job_args(
                    info,
                    name=name,
                    cron=cron,
                    input_data=input_data,
                    input_credentials=input_credentials,
                )
                kwargs = job_args.model_dump(mode="json")
                # Measured on the owner's payload alone: the removal
                # bookkeeping below is the scheduler's state, so a schedule
                # near the limit still takes an edit that doesn't grow it.
                _check_schedule_size(kwargs)
                # Editing a schedule leaves its pause in place. The receipt
                # and the cancelled removals are private job state, so the
                # public model omits them.
                for private in _REMOVAL_KWARGS:
                    if private in job.kwargs:
                        kwargs[private] = job.kwargs[private]
                changes: dict[str, Any] = {"kwargs": kwargs}
                if name:
                    changes["name"] = job_args.agent_name
                if cron is not None or user_timezone:
                    trigger = _build_trigger(
                        cron=job_args.cron,
                        run_at=None,
                        user_timezone=user_timezone or info.timezone,
                    )
                    changes["trigger"] = trigger
                    if job.next_run_time is not None:
                        changes["next_run_time"] = trigger.get_next_fire_time(
                            None, datetime.now(timezone.utc)
                        )
                updated = self.scheduler.modify_job(
                    schedule_id, jobstore=Jobstores.EXECUTION.value, **changes
                )
            self._invalidate_jobs_cache()
        logger.info(
            f"Updated job {schedule_id}: cron '{job_args.cron}' in timezone "
            f"{_timezone_from_job(updated)}"
        )
        return GraphExecutionJobInfo.from_db(job_args, updated)

    def _validate_schedule_inputs(
        self,
        schedule_id: str,
        user_id: str,
        name: str | None,
        cron: str | None,
        input_data: GraphInput | None,
        input_credentials: dict[str, CredentialsMetaInput] | None,
        *,
        organization_id: str | None = None,
        team_ids: list[str] | None = None,
    ) -> None:
        """Check the edit against the size limits, a field left out at its
        stored value, and its inputs against the schedule's graph. Runs
        without the jobstore lock, which would hold up every pause, resume and
        fire while the check reads the database."""
        _, info = self._authorized_graph_job(
            schedule_id, user_id, organization_id=organization_id, team_ids=team_ids
        )
        merged = _updated_graph_job_args(
            info,
            name=name,
            cron=cron,
            input_data=input_data,
            input_credentials=input_credentials,
        )
        _check_schedule_size(merged.model_dump(mode="json"))
        run_async(
            execution_utils.validate_and_construct_node_execution_input(
                graph_id=merged.graph_id,
                user_id=user_id,
                graph_inputs=merged.input_data,
                graph_version=merged.graph_version,
                graph_credentials_inputs=merged.input_credentials,
                organization_id=merged.organization_id,
                team_id_restriction=merged.team_id,
            )
        )
        if merged.expert_id is not None:
            # As at creation, on the keys each run will carry after the edit.
            run_async(
                execution_utils._enforce_expert_credential_scope(
                    user_id, merged.expert_id, merged.input_credentials
                )
            )

    def _authorized_graph_job(
        self,
        schedule_id: str,
        user_id: str,
        *,
        organization_id: str | None = None,
        team_ids: list[str] | None = None,
    ) -> tuple[JobObj, GraphExecutionJobInfo]:
        job, info = self._authorized_job(
            schedule_id,
            user_id,
            action="update",
            organization_id=organization_id,
            team_ids=team_ids,
        )
        if not isinstance(info, GraphExecutionJobInfo):
            raise NotFoundError(f"Workflow schedule #{schedule_id} not found.")
        return job, info

    def _authorized_job(
        self,
        schedule_id: str,
        user_id: str,
        *,
        action: str,
        organization_id: str | None = None,
        team_ids: list[str] | None = None,
    ) -> tuple[JobObj, Union[GraphExecutionJobInfo, CopilotTurnJobInfo]]:
        """Load a schedule and check *user_id* owns it.

        Shared by delete/pause/resume so all three authorize identically:
        kwargs that parse as neither kind carry no `user_id` field to
        authorize against, so acting on them would let any caller who can
        guess a schedule_id mutate corrupted rows. Surface 404 rather than
        a distinct error so the shape can't be probed by timing either.
        """
        job = self.scheduler.get_job(schedule_id, jobstore=Jobstores.EXECUTION.value)
        if not job:
            raise NotFoundError(f"Job #{schedule_id} not found.")
        info = _job_to_info(job)
        if info is None:
            logger.warning(
                f"Refusing {action} for job {schedule_id} with unrecognized "
                f"kwargs shape (no parseable user_id to authorize against)"
            )
            raise NotFoundError(f"Job #{schedule_id} has invalid schedule data.")
        if info.user_id != user_id:
            raise NotAuthorizedError("User ID does not match the job's user ID")
        if organization_id is not None and not (
            info.organization_id == organization_id
            and (info.team_id is None or info.team_id in (team_ids or []))
        ):
            raise NotFoundError(f"Job #{schedule_id} not found.")
        return job, info

    def _jobstore_locked(self) -> AbstractContextManager[Any]:
        """APScheduler's jobstore lock, held from a read of a job to the write
        built from it. Pause, resume and both edits hold it, so none of them
        writes back state another has changed meanwhile. Reentrant: APScheduler
        takes it again inside ``modify_job``, and for each pass over due jobs.

        The lock is per process. While two scheduler processes overlap, as
        when a pod and its replacement both run, they can still race on one
        schedule. The skipped-runs notice's writes also compare the stored row
        (``_change_runs_skipped``), so they never write back over the other's.

        ``_jobstores_lock`` is private to APScheduler 3.11, and
        ``scheduler_shutdown_test`` fails if an upgrade renames it."""
        return self.scheduler._jobstores_lock

    @expose
    def pause_execution_schedule(
        self,
        schedule_id: str,
        user_id: str,
        for_expert_archive: bool = False,
        removal_id: str | None = None,
        generation: str | None = None,
        removing_install: bool = False,
        removal_workflow: str | None = None,
    ) -> bool:
        """Suspend a schedule without discarding it.

        APScheduler persists a pause as ``next_run_time = NULL``, which
        ``get_execution_schedules`` already skips — so a paused schedule
        disappears from every read path while keeping its trigger, inputs
        and credentials intact for ``resume_execution_schedule``. Returns
        whether this call stopped a running schedule, so callers don't
        double-log.

        *for_expert_archive* is the archive flow pausing a graph schedule for
        re-hire: it marks the job ``paused_by_expert_archive``, but never one
        that was already paused, since that pause was someone else's. Any
        other pause clears the mark, even on a job already paused, so the
        schedule stays paused when the expert is hired again.

        Workflow removal passes the *generation* of the job it listed, None
        for a job stored before generations, and a job under the id with any
        other is reported not found: a delayed pause must leave a replacement
        alone. It marks the workflow's
        install-time job with *removing_install*.

        *removal_workflow* is the installation being removed. The receipt
        records it, and a removal takes over an earlier receipt only from an
        attempt on that same installation: one that failed, since a committed
        removal unlinked its installation. A receipt a committed removal of
        another installation left behind is never handed to a later removal,
        whose undo would restart a job the owner had already stopped. It stays
        on the job, so if that removal failed its delayed undo still restarts
        the job.
        """
        # The mark goes back with the job's other kwargs, which an edit or
        # another pause could change between the read and the write.
        took_over = False
        with self._jobstore_locked():
            job, info = self._authorized_job(schedule_id, user_id, action="pause")
            # A removal always names the generation it listed, None for a
            # legacy job, so a delayed pause of a legacy job never stops a
            # newer one created under the same id.
            if (removal_id or generation is not None) and (
                not isinstance(info, GraphExecutionJobInfo)
                or info.generation != generation
            ):
                raise NotFoundError(f"Workflow schedule #{schedule_id} changed.")
            running = job.next_run_time is not None
            changes: dict[str, Any] = {"next_run_time": None} if running else {}
            if isinstance(info, GraphExecutionJobInfo):
                marked = for_expert_archive and (
                    running or info.paused_by_expert_archive
                )
                # Keep the rollback receipt private to this job, in the same
                # write as the pause. A later owner action supersedes it.
                kwargs = dict(job.kwargs)
                receipt = WorkflowRemovalReceipt.read(kwargs)
                if not removal_id:
                    kwargs.pop(_WORKFLOW_REMOVAL, None)
                if removal_id and removal_id in kwargs.get(_CANCELLED_REMOVALS, ()):
                    # Its removal already gave up and undid this pause before
                    # it landed. Pausing now would stop an installed workflow.
                    return False
                if removal_id and receipt and receipt.removal_id == removal_id:
                    return not receipt.paused_by_expert_archive
                if removal_id and (running or info.paused_by_expert_archive):
                    kwargs[_WORKFLOW_REMOVAL] = WorkflowRemovalReceipt(
                        removal_id=removal_id,
                        paused_by_expert_archive=info.paused_by_expert_archive,
                        removal_workflow=removal_workflow,
                    ).stored()
                elif (
                    removal_id
                    and receipt
                    and (
                        (
                            # Two-entry receipts carry no installation and
                            # never match here.
                            removal_workflow is not None
                            and receipt.removal_workflow == removal_workflow
                        )
                        # Only a removal of the installation that owns the
                        # job marks it, so an attempt the marker names was
                        # on this same installation.
                        or (
                            removing_install
                            and receipt.removal_id == kwargs.get(_REMOVING_INSTALL)
                        )
                    )
                ):
                    # An earlier attempt on this installation paused it and
                    # its undo may yet arrive. Take its receipt over, so only
                    # this removal can undo it: a late undo from the attempt
                    # that failed can't restart a removed workflow. Any other
                    # receipt stays as it is, for its own undo: its removal
                    # may have committed, or may yet undo its pause.
                    kwargs[_WORKFLOW_REMOVAL] = WorkflowRemovalReceipt(
                        removal_id=removal_id,
                        paused_by_expert_archive=receipt.paused_by_expert_archive,
                        removal_workflow=removal_workflow,
                    ).stored()
                    took_over = not receipt.paused_by_expert_archive
                if removal_id and removing_install:
                    kwargs[_REMOVING_INSTALL] = removal_id
                if marked != info.paused_by_expert_archive:
                    kwargs["paused_by_expert_archive"] = marked
                if kwargs != job.kwargs:
                    changes["kwargs"] = kwargs
            if not changes:
                return False
            logger.info(
                f"Pausing job {schedule_id} (kind={info.kind}, "
                f"for_expert_archive={for_expert_archive}, was_running={running})"
            )
            self.scheduler.modify_job(
                schedule_id, jobstore=Jobstores.EXECUTION.value, **changes
            )
        self._invalidate_jobs_cache()
        return running or took_over

    @expose
    def resume_expert_schedule(
        self,
        user_id: str,
        expert_id: str,
        workflow_id: str,
        schedule_id: str,
        fingerprint: str,
    ) -> bool:
        """Resume one selected workflow, never a replacement at the same id.

        *fingerprint* is the ``GraphExecutionJobInfo.fingerprint`` the owner
        was shown; an edit or a new job under the id makes it stale."""
        selection = _ExpertSelection(expert_id, workflow_id, fingerprint)
        return run_async(
            self._resume_expert_schedule(user_id, schedule_id, selection),
            cancel_on_timeout=True,
        )

    async def _resume_expert_schedule(
        self, user_id: str, schedule_id: str, selection: "_ExpertSelection"
    ) -> bool:
        # Acquire at the writer. An RPC delayed past an uninstall must inspect
        # the current installation, even when the caller has timed out. The
        # wait holds one of the Scheduler's shared RPC threads, so it is as
        # short as a create's and gives up at once on a removal's lease: the
        # owner retries the ConflictError (a 409).
        async with workflow_trigger_lock(
            user_id,
            selection.expert_id,
            CREATE_LEASE_WAIT_SECONDS,
            yield_to_removal=True,
        ) as lock:
            expert = await experts_db().get_expert(user_id, selection.expert_id)
            workflow = (
                next(
                    (w for w in expert.workflows if w.id == selection.workflow_id),
                    None,
                )
                if expert
                else None
            )
            if (
                not expert
                or expert.is_archived
                or expert.schedules_paused_at is not None
                or workflow is None
                or not workflow.graph_id
                or not await lock.refresh()
            ):
                raise ConflictError("This workflow is no longer active on the expert.")
            graph_id = workflow.graph_id
            # A removal that committed unlinked the workflow recording this job.
            owns_install = workflow.schedule_id == schedule_id
            # Removal sweeps every schedule for the graph. Its other
            # installations must still exist when the job is written, even
            # if a Redis lease expires during the sweep.
            installations = {w.id for w in expert.workflows if w.graph_id == graph_id}

            def resume_if_active() -> bool:
                # Lock and write on the same worker. Waiting on PostgreSQL
                # must not block the scheduler loop or Redis heartbeat.
                schema, url = _platform_database()
                with active_installation(
                    url,
                    schema,
                    selection.expert_id,
                    installations,
                    require_unpaused=True,
                    held=lambda: lease_held(lock),
                ):
                    return self._resume_schedule(
                        schedule_id,
                        user_id,
                        expected=(selection.expert_id, graph_id, selection.fingerprint),
                        owns_install=owns_install,
                    )

            # Cancelling the RPC cannot interrupt an active worker. Keep the
            # lease and heartbeat until the job write has actually finished.
            write = asyncio.create_task(_to_thread(resume_if_active))
            cancelled = False
            while not write.done():
                try:
                    await asyncio.shield(write)
                except asyncio.CancelledError:
                    cancelled = True
            if cancelled:
                raise asyncio.CancelledError
            return write.result()

    @expose
    def resume_execution_schedule(
        self,
        schedule_id: str,
        user_id: str,
        only_if_paused_by_expert_archive: bool = False,
        undo_removal: str | None = None,
    ) -> bool:
        """Reverse of ``pause_execution_schedule``.

        APScheduler recomputes ``next_run_time`` from the trigger, so fires
        missed while paused are NOT backfilled — a re-hired expert picks up
        at her next cadence instead of replaying the whole archived window.
        Returns False when the schedule was not paused.

        Re-hiring passes *only_if_paused_by_expert_archive*, which resumes
        a schedule only if the archive paused it (the job's
        ``paused_by_expert_archive`` mark) and otherwise returns False. Every
        resume clears the mark.
        """
        return self._resume_schedule(
            schedule_id,
            user_id,
            only_if_paused_by_expert_archive,
            undo_removal=undo_removal,
        )

    def _resume_schedule(
        self,
        schedule_id: str,
        user_id: str,
        only_if_paused_by_expert_archive: bool = False,
        *,
        expected: tuple[str, str, str] | None = None,
        undo_removal: str | None = None,
        owns_install: bool = False,
    ) -> bool:
        """*expected* is the expert, graph and fingerprint of a selected
        recurring schedule, compared under the write lock: a deleted
        schedule's id can be reused, even by the same owner.

        *owns_install* says the selected workflow still records this job as
        its install-time schedule. Only then may a selected resume restart a
        job marked by a removal: one whose unlink committed belongs to no
        workflow any more, even if the expert has another installation of
        the same graph."""
        with self._jobstore_locked():
            job, info = self._authorized_job(schedule_id, user_id, action="resume")
            if expected is not None and not (
                isinstance(info, GraphExecutionJobInfo)
                and info.cron
                and (info.expert_id, info.graph_id, info.fingerprint) == expected
            ):
                raise NotFoundError(f"Workflow schedule #{schedule_id} changed.")
            if undo_removal is not None:
                held = WorkflowRemovalReceipt.read(job.kwargs)
                if held is None or held.removal_id != undo_removal:
                    # Its pause has not landed (it may still be on its way),
                    # or a later pause superseded it, or the job was already
                    # paused. Either way it is not this removal's to restart,
                    # and a pause with this receipt arriving later must not
                    # land.
                    self._cancel_removal(job, info, undo_removal)
                    return False
                removing = job.kwargs.get(_REMOVING_INSTALL)
                if removing and removing != undo_removal:
                    # Another installation's removal paused this job, and the
                    # removal of the installation that owns it is under way.
                    # That removal decides now: hand it the receipt, so the
                    # job stays stopped if its unlink commits and its own
                    # undo restarts it if not.
                    kwargs = {
                        **job.kwargs,
                        _WORKFLOW_REMOVAL: WorkflowRemovalReceipt(
                            removal_id=removing,
                            paused_by_expert_archive=held.paused_by_expert_archive,
                        ).stored(),
                    }
                    self.scheduler.modify_job(
                        schedule_id, jobstore=Jobstores.EXECUTION.value, kwargs=kwargs
                    )
                    self._invalidate_jobs_cache()
                    return False
            if job.next_run_time is not None:
                return False
            marked = (
                isinstance(info, GraphExecutionJobInfo)
                and info.paused_by_expert_archive
            )
            if only_if_paused_by_expert_archive and not marked:
                return False
            if (
                undo_removal is None
                and job.kwargs.get(_REMOVING_INSTALL)
                and not (expected is not None and owns_install)
            ):
                # Only the removal's own undo, or the Team page's resume
                # through the installation that still owns the job (its
                # removal failed), restarts it.
                raise ConflictError(
                    f"Schedule #{schedule_id} belongs to a workflow being removed."
                )
            kwargs = dict(job.kwargs)
            receipt = WorkflowRemovalReceipt.read(kwargs)
            kwargs.pop(_WORKFLOW_REMOVAL, None)
            kwargs.pop(_REMOVING_INSTALL, None)
            restore_mark = bool(
                undo_removal and receipt and receipt.paused_by_expert_archive
            )
            if restore_mark:
                # A re-hire may still be restoring triggers. Give it back
                # the archive mark without starting this schedule ourselves.
                kwargs["paused_by_expert_archive"] = True
                self.scheduler.modify_job(
                    schedule_id, jobstore=Jobstores.EXECUTION.value, kwargs=kwargs
                )
            else:
                # Resuming computes the next fire time from the stored trigger. The
                # check changes the end date of the trigger it is given, so it gets
                # a copy, and the next fire time below comes from the stored one.
                if isinstance(job.trigger, CronTrigger):
                    check_cron_fires(copy.copy(job.trigger), info.cron or "")
                logger.info(f"Resuming job {schedule_id} (kind={info.kind})")
                # APScheduler's ``resume_job``, with the mark cleared in the same
                # write: a trigger with no next fire time removes the job.
                next_run_time = job.trigger.get_next_fire_time(
                    None, datetime.now(self.scheduler.timezone)
                )
                if next_run_time is None:
                    self.scheduler.remove_job(
                        schedule_id, jobstore=Jobstores.EXECUTION.value
                    )
                else:
                    changes: dict[str, Any] = {"next_run_time": next_run_time}
                    if kwargs != job.kwargs or marked:
                        kwargs["paused_by_expert_archive"] = False
                        changes["kwargs"] = kwargs
                    self.scheduler.modify_job(
                        schedule_id, jobstore=Jobstores.EXECUTION.value, **changes
                    )
        self._invalidate_jobs_cache()
        return not restore_mark

    def _cancel_removal(
        self,
        job: JobObj,
        info: Union[GraphExecutionJobInfo, CopilotTurnJobInfo],
        removal_id: str,
    ) -> None:
        """Record that *removal_id*'s pause was undone, so it can't land late,
        and hand an install-time job it marked back to the owner.

        Held under the jobstore lock. A removal pauses only graph jobs, and
        keeps the newest few ids: a removal's pause and its undo are seconds
        apart, so an id older than that is long settled."""
        if not isinstance(info, GraphExecutionJobInfo):
            return
        cancelled = list(job.kwargs.get(_CANCELLED_REMOVALS, ()))
        kwargs = dict(job.kwargs)
        if kwargs.get(_REMOVING_INSTALL) == removal_id:
            # The workflow stays installed: its job is the owner's again.
            del kwargs[_REMOVING_INSTALL]
        if removal_id not in cancelled:
            kwargs[_CANCELLED_REMOVALS] = [*cancelled, removal_id][
                -_MAX_CANCELLED_REMOVALS:
            ]
        if kwargs == job.kwargs:
            return
        self.scheduler.modify_job(
            job.id, jobstore=Jobstores.EXECUTION.value, kwargs=kwargs
        )
        self._invalidate_jobs_cache()

    @expose
    def mark_runs_skipped(
        self, user_id: str, fired: GraphExecutionJobArgs, runs_skipped: RunsSkipped
    ) -> bool:
        """Write a graph schedule's skipped-runs notice, before its alert is
        raised (``schedule_skips``).

        Written only while what its runs are made of, and its notice, are as
        *fired* read them: one given other inputs or keys since would carry a
        notice about ones it no longer has, one a newer run already wrote is
        that run's, and one a run that started since released is over, its
        problem one that run no longer had. A new name or time since changes
        neither. Returns whether it was written, and True for a write sent
        again after its answer was lost, so a retrying client can send it."""
        if fired.schedule_id is None:
            return False
        fired_fields = _as_json(
            fired.model_dump(mode="json", include=_GRAPH_RUN_FIELDS)
        )

        def mark(info: GraphExecutionJobInfo) -> _NoticeChange:
            stored = info.model_dump(mode="json", include=_GRAPH_RUN_FIELDS)
            if _as_json(stored) != fired_fields:
                return _NoticeChange(answer=False)
            if _notice_state(info.runs_skipped) == _notice_state(runs_skipped):
                return _NoticeChange(answer=True)
            if _notice_state(info.runs_skipped) != _notice_state(fired.runs_skipped):
                return _NoticeChange(answer=False)
            return _NoticeChange(answer=True, write=True, notice=runs_skipped)

        return self._change_runs_skipped(fired.schedule_id, user_id, mark)

    @expose
    def confirm_runs_skipped(
        self, schedule_id: str, user_id: str, generation: str
    ) -> bool:
        """The notice's alert is raised: mark it ``told``. False once a newer
        run has replaced the notice, a run has released it, an edit has
        dropped it, or the schedule is gone."""

        def confirm(info: GraphExecutionJobInfo) -> _NoticeChange:
            notice = info.runs_skipped
            stored = _notice_state(notice)
            if stored == (generation, "told"):
                return _NoticeChange(answer=True)
            if notice is None or stored != (generation, "raising"):
                return _NoticeChange(answer=False)
            told = notice.model_copy(update={"state": "told"})
            return _NoticeChange(answer=True, write=True, notice=told)

        return self._change_runs_skipped(schedule_id, user_id, confirm)

    @expose
    def release_runs_skipped(
        self, schedule_id: str, user_id: str, generation: str
    ) -> bool:
        """A run started: mark the notice of *generation* ``released``, so a
        skip after the run starts a new period and tells the owner again.
        Kept rather than dropped: a notice write sent again from before the
        run, its first answer lost, then finds the notice changed and is
        refused, where a dropped one would be written back. True once
        released, for a release sent again too, and when an edit has dropped
        the notice; False while a newer notice stands."""

        def release(info: GraphExecutionJobInfo) -> _NoticeChange:
            notice = info.runs_skipped
            stored = _notice_state(notice)
            if stored is None or stored == (generation, "released"):
                return _NoticeChange(answer=True)
            if notice is None or stored[0] != generation:
                return _NoticeChange(answer=False)
            released = notice.model_copy(update={"state": "released"})
            return _NoticeChange(answer=True, write=True, notice=released)

        return self._change_runs_skipped(schedule_id, user_id, release)

    @expose
    def skipped_runs_alerts_current(
        self, user_id: str, alerts: list[ScheduleSkippedAlertRef]
    ) -> list[bool]:
        """Whether each of a user's skipped-runs alerts still tells them
        something true, in order: its schedule's notice names its generation,
        and no run of the schedule started since the alert was raised. The
        alert engine asks right before it sends or briefs them
        (``still_current``), and resolves the rest unsent: an alert a newer
        problem replaced, one whose notice a run released or an edit dropped,
        and one whose schedule is gone. Nothing else withdraws them.

        A run that started since is the schedule working again, even when its
        release of the notice never landed: that notice is released here, so
        a skip after it starts a new period and tells its owner again. So
        this writes as well as reads, the release only: one a run would have
        sent, which is safe to send again, as is asking again.

        The notices are read last, after the database, so each answer is as
        of a moment as close to the send as this call can make it."""
        ran = self._schedules_run_since(user_id, alerts) if alerts else []
        answers = []
        # Each notice read holds the jobstore lock, as every job read does.
        with limited_reads(_RUNS_SKIPPED_WRITE_TIMEOUT_SECONDS):
            for alert, ran_since in zip(alerts, ran, strict=True):
                if not self._notice_names(alert.schedule_id, user_id, alert.generation):
                    answers.append(False)
                elif ran_since:
                    self._release_after_a_run(user_id, alert)
                    answers.append(False)
                else:
                    answers.append(True)
        return answers

    def _notice_names(self, schedule_id: str, user_id: str, generation: str) -> bool:
        """Whether the schedule, as *user_id* has it, has a notice naming
        *generation* that no run has released."""
        try:
            _, info = self._authorized_graph_job(schedule_id, user_id)
        except (NotFoundError, NotAuthorizedError):
            return False
        notice = info.runs_skipped
        return (
            notice is not None
            and notice.generation == generation
            and notice.state != "released"
        )

    def _schedules_run_since(
        self, user_id: str, alerts: list[ScheduleSkippedAlertRef]
    ) -> list[bool]:
        """For each alert, whether a run of its schedule started since it was
        raised, from the executions the runs created. Raises when the database
        doesn't answer in time, so no alert is called current unasked; it is
        a read, so it is cancelled there. How long it took, answered or not,
        goes on the request's Sentry transaction as
        ``schedule_skips.run_lookup_ms``, so a lookup nearing its limit
        shows there."""
        started = time.monotonic()
        try:
            return run_async(
                get_database_manager_async_client().get_schedules_run_since(
                    user_id, [(alert.schedule_id, alert.raised_at) for alert in alerts]
                ),
                timeout=_RUN_LOOKUP_TIMEOUT_SECONDS,
                cancel_on_timeout=True,
            )
        finally:
            tracing.set_timing(
                "schedule_skips.run_lookup_ms", (time.monotonic() - started) * 1000
            )
            tracing.set_data("schedule_skips.run_lookup_alerts", len(alerts))

    def _release_after_a_run(
        self, user_id: str, alert: ScheduleSkippedAlertRef
    ) -> None:
        """Release a notice whose period a run ended, as that run would have.
        Best effort: if this fails too, the next skip in this process sends
        the release first (``schedule_skips.owe_release``)."""
        try:
            self.release_runs_skipped(alert.schedule_id, user_id, alert.generation)
        except Exception:
            schedule_skips.owe_release(alert.schedule_id, alert.generation)
            logger.warning(
                f"Could not release the skipped-runs notice of schedule "
                f"{alert.schedule_id} after its run; its next skip tries again",
                exc_info=True,
            )

    def _change_runs_skipped(
        self,
        schedule_id: str,
        user_id: str,
        decide: Callable[[GraphExecutionJobInfo], "_NoticeChange"],
    ) -> bool:
        """Apply *decide* to the schedule's notice as stored. The jobstore lock
        orders this process's writers, but it is per process, and a pod and
        its replacement can overlap. So the write lands only while the stored
        row is the one *decide* read; losing that race reads the row again and
        decides again. An edit another process saved meanwhile, or the next
        run time a tick wrote, is never written back over.

        Losing every attempt is no answer, not a refusal: it raises, as a
        write that waited out ``_RUNS_SKIPPED_WRITE_TIMEOUT_SECONDS`` does, and
        the caller handles it as a call that got no answer."""
        for _ in range(_RUNS_SKIPPED_WRITE_ATTEMPTS):
            with (
                self._jobstore_locked(),
                limited_reads(_RUNS_SKIPPED_WRITE_TIMEOUT_SECONDS),
            ):
                try:
                    job, info, read = self._stored_graph_job(schedule_id, user_id)
                except NotFoundError:
                    return False
                change = decide(info)
                if not change.write:
                    return change.answer
                notice = (
                    change.notice.model_dump(mode="json") if change.notice else None
                )
                # Private to APScheduler 3.11, like ``_lookup_jobstore`` below:
                # ``scheduler_shutdown_test`` fails if an upgrade renames it.
                job._modify(kwargs={**job.kwargs, "runs_skipped": notice})
                written = write_job_if_unchanged(
                    self._execution_store(),
                    job,
                    read,
                    timeout=_RUNS_SKIPPED_WRITE_TIMEOUT_SECONDS,
                )
            if written:
                self._invalidate_jobs_cache()
                return True
        raise ConflictError(
            f"The skipped-runs notice of schedule #{schedule_id} changed under "
            f"each of {_RUNS_SKIPPED_WRITE_ATTEMPTS} writes; none landed"
        )

    def _stored_graph_job(
        self, schedule_id: str, user_id: str
    ) -> tuple[JobObj, GraphExecutionJobInfo, bytes]:
        """The graph schedule *user_id* owns, and the stored row it was read
        from. Authorized as every other write is, then read as stored, for a
        write that must land on that row alone. The first read is the one
        every write's authorization makes (``_authorized_job``), so the write
        races in ``scheduler_write_race_test`` stop the notice's writes where
        they stop every other; the second gives the bytes to compare."""
        self._authorized_graph_job(schedule_id, user_id)
        stored = stored_job(self._execution_store(), schedule_id)
        info = _job_to_info(stored[0]) if stored else None
        if (
            stored is None
            or not isinstance(info, GraphExecutionJobInfo)
            or info.user_id != user_id
        ):
            raise NotFoundError(f"Workflow schedule #{schedule_id} not found.")
        return stored[0], info, stored[1]

    def _execution_store(self) -> SQLAlchemyJobStore:
        """The schedules' jobstore, SQLAlchemy's wherever the service runs.
        ``_lookup_jobstore`` is private to APScheduler 3.11, and
        ``scheduler_shutdown_test`` fails if an upgrade renames it."""
        return cast(
            SQLAlchemyJobStore,
            self.scheduler._lookup_jobstore(Jobstores.EXECUTION.value),
        )

    @expose
    def update_copilot_turn_cron(
        self, schedule_id: str, user_id: str, cron: str
    ) -> CopilotTurnJobInfo:
        """Give a repeating follow-up a new cadence, in place.

        The job keeps its id, which is what its failure streak, its notes and
        Resume all name it by. A paused one stays paused: changing how often it
        runs is not the same thing as starting it again. A routine's jobs are
        not changed here; its row owns their crons. Read and written under
        the jobstore lock, so a pause landing in between is kept.
        """
        with self._jobstore_locked():
            job, info = self._authorized_job(schedule_id, user_id, action="reschedule")
            if not isinstance(info, CopilotTurnJobInfo) or info.cron is None:
                raise NotFoundError(f"Job #{schedule_id} is not a repeating follow-up.")
            if info.routine_id is not None:
                raise NotFoundError(f"Job #{schedule_id} belongs to a routine.")
            # The zone the dialog showed its times in: a follow-up saved before
            # user_timezone existed keeps its zone on the trigger alone.
            trigger = _build_trigger(
                cron=cron,
                run_at=None,
                user_timezone=info.user_timezone or info.timezone,
            )
            args = CopilotTurnJobArgs.model_validate(job.kwargs).model_copy(
                update={"cron": cron}
            )
            changes: dict[str, object] = {
                "trigger": trigger,
                "kwargs": args.model_dump(mode="json"),
            }
            if job.next_run_time is not None:
                changes["next_run_time"] = trigger.get_next_fire_time(
                    None, datetime.now(timezone.utc)
                )
            logger.info(f"Changing the cadence of job {schedule_id}")
            updated = self.scheduler.modify_job(
                schedule_id, jobstore=Jobstores.EXECUTION.value, **changes
            )
        self._invalidate_jobs_cache()
        return CopilotTurnJobInfo.from_db(args, updated)

    @expose
    def get_graph_execution_schedules(
        self,
        graph_id: str | None = None,
        user_id: str | None = None,
        organization_id: str | None = None,
        team_ids: list[str] | None = None,
        include_paused: bool = False,
    ) -> list[GraphExecutionJobInfo]:
        """Return graph-kind schedules only (typed for legacy callers).

        Thin wrapper over :meth:`get_execution_schedules` with
        ``kind="graph"``. We cast the result list because the polymorphic
        path returns ``GraphExecutionJobInfo | CopilotTurnJobInfo`` but
        the ``kind`` filter guarantees only the graph branch lands here.
        """
        return [
            info
            for info in self.get_execution_schedules(
                graph_id=graph_id,
                user_id=user_id,
                kind="graph",
                organization_id=organization_id,
                team_ids=team_ids,
                include_paused=include_paused,
            )
            if isinstance(info, GraphExecutionJobInfo)
        ]

    # Two cached reads of the EXECUTION jobstore (``_read_job_list``):
    # ``_get_jobs_cached`` unpickles every row, paused and fired-once included,
    # for the ``include_paused=True`` lookups; ``_get_active_jobs_cached`` filters
    # ``next_run_time IS NOT NULL`` in SQL, since the table keeps paused and
    # fired rows forever. Mutations call ``_invalidate_jobs_cache``.
    _JOBS_CACHE_TTL_S = 5.0
    # Process-wide; guards both lists and the version. A threading lock because
    # APScheduler's thread and the Pyro RPC workers both read.
    _jobs_cache_lock = threading.Lock()
    # Held from a create's count of its owner's schedules through its
    # add_job, index row and cache invalidation.
    _schedule_capacity_lock = threading.RLock()
    # Bumped by every invalidation. A read that started before one must not
    # write its result back: it may predate the mutation.
    _jobs_cache_version: int = 0
    _job_lists: "dict[str, _JobList] | None" = None

    def _get_jobs_cached(self) -> list[JobObj]:
        return self._read_job_list(
            "all", lambda: self.scheduler.get_jobs(jobstore=Jobstores.EXECUTION.value)
        )

    def _get_active_jobs_cached(self) -> list[JobObj]:
        return self._read_job_list(
            "active",
            lambda: self._execution_jobstore._get_jobs(
                self._execution_jobstore.jobs_t.c.next_run_time.isnot(None)
            ),
            # The one scheduler metric with an alert on it. Only an accepted
            # read sets it, so an invalidated one cannot overwrite a newer count.
            on_accept=lambda jobs: SCHEDULER_JOBS.labels(
                job_type="execution", status="scheduled"
            ).set(len(jobs)),
        )

    def _read_job_list(
        self,
        key: Literal["all", "active"],
        fetch: Callable[[], list[JobObj]],
        on_accept: Callable[[list[JobObj]], None] | None = None,
    ) -> list[JobObj]:
        """The cached list for *key*, with at most one fetch in flight.

        Callers of a cold or invalidated list wait for that one fetch. An
        expired list is returned as it is while a background fetch replaces
        it, so no caller waits a scan that an older list can answer.
        """
        with self._jobs_cache_lock:
            entry = self._job_list(key)
            if entry.jobs is not None and time.monotonic() < entry.expires_at:
                return entry.jobs
            stale = entry.jobs
            version = self._jobs_cache_version
            pending = entry.refresh
            starts_refresh = pending is None
            if pending is None:
                pending = entry.refresh = Future()
        if starts_refresh:
            args = (entry, pending, version, fetch, on_accept)
            if stale is None:
                self._refresh_job_list(*args)
            else:
                pending.add_done_callback(_log_refresh_failure)
                threading.Thread(
                    target=self._refresh_job_list,
                    args=args,
                    daemon=True,
                    name="ScheduleListRefresh",
                ).start()
        return stale if stale is not None else pending.result()

    def _refresh_job_list(
        self,
        entry: "_JobList",
        pending: "Future[list[JobObj]]",
        version: int,
        fetch: Callable[[], list[JobObj]],
        on_accept: Callable[[list[JobObj]], None] | None,
    ) -> None:
        try:
            jobs = fetch()
        except BaseException as e:
            with self._jobs_cache_lock:
                if entry.refresh is pending:
                    entry.refresh = None
            pending.set_exception(e)
            return
        try:
            with self._jobs_cache_lock:
                if entry.refresh is pending:
                    entry.refresh = None
                if self._jobs_cache_version == version:
                    entry.jobs = jobs
                    entry.expires_at = time.monotonic() + self._JOBS_CACHE_TTL_S
                    if on_accept is not None:
                        on_accept(jobs)
        finally:
            # Waiters block on this; nothing after the fetch may strand them.
            pending.set_result(jobs)

    def _job_list(self, key: Literal["all", "active"]) -> "_JobList":
        """The caller holds ``_jobs_cache_lock``."""
        if self._job_lists is None:
            self._job_lists = {"all": _JobList(), "active": _JobList()}
        return self._job_lists[key]

    def _invalidate_jobs_cache(self) -> None:
        with self._jobs_cache_lock:
            # Dropping the in-flight fetch too sends the next caller to a fresh
            # read rather than to one that began before this write.
            for entry in (self._job_lists or {}).values():
                entry.jobs = None
                entry.expires_at = 0.0
                entry.refresh = None
            self._jobs_cache_version += 1

    # --- schedule index (see backend/executor/schedule_index.py) ---
    #
    # The index narrows filtered reads to a handful of point lookups
    # instead of unpickling the whole jobstore. It is candidates-only:
    # every job it nominates still flows through the same predicate as
    # the full-scan path, so index staleness can hide a schedule at
    # worst (healed by backfill/reconcile), never leak or corrupt one.

    def _get_schedule_jobs(
        self,
        *,
        user_id: str | None,
        graph_id: str | None,
        session_id: str | None,
        kind: str | None,
        organization_id: str | None,
        include_paused: bool = False,
    ) -> list[JobObj]:
        """Jobs to run the ``get_execution_schedules`` predicate over.

        Index-narrowed when a usable index exists and an identity filter
        was given; the full (cached) jobstore scan otherwise.
        """
        full_scan = (
            self._get_jobs_cached if include_paused else self._get_active_jobs_cached
        )
        index = self._schedule_index
        with self._jobs_cache_lock:
            ready = self._schedule_index_ready
            failure_version = self._schedule_index_failure_version
        if index is None or not ready:
            return full_scan()
        try:
            job_ids = index.candidate_job_ids(
                user_id=user_id,
                graph_id=graph_id,
                session_id=session_id,
                kind=kind,
                organization_id=organization_id,
            )
        except Exception:
            logger.warning(
                "Schedule index query failed; falling back to full scan",
                exc_info=True,
            )
            return full_scan()
        if job_ids is None:  # no identity filter — trusted-global listing
            return full_scan()

        jobs: list[JobObj] = []
        dangling: list[str] = []
        for job_id in job_ids:
            try:
                job = self.scheduler.get_job(job_id, jobstore=Jobstores.EXECUTION.value)
            except Exception:
                logger.warning(
                    "Schedule %s could not be loaded; falling back to full scan",
                    job_id,
                    exc_info=True,
                )
                return full_scan()
            if job is None:
                dangling.append(job_id)
                continue
            if job.next_run_time is None and not include_paused:
                continue
            jobs.append(job)
        with self._jobs_cache_lock:
            ready = (
                self._schedule_index_ready
                and self._schedule_index_failure_version == failure_version
            )
        if not ready:
            return full_scan()
        if self.scheduler.running:
            self._delete_schedule_index_rows(dangling)
            self._restore_reused_index_rows(dangling)
        return jobs

    def _upsert_schedule_index_row(
        self,
        job_id: str,
        job_args: GraphExecutionJobArgs | CopilotTurnJobArgs,
        *,
        replace_existing: bool = True,
    ) -> None:
        """Keep successful mutations visible through full scans after an index failure."""
        index = self._schedule_index
        if index is None:
            return
        try:
            entry = _index_entry(job_id, job_args)
            if replace_existing:
                index.upsert(entry)
            else:
                index.insert_if_missing(entry)
        except Exception:
            with self._jobs_cache_lock:
                self._schedule_index_ready = False
                self._schedule_index_failure_version += 1
            logger.exception(
                f"Failed to index schedule {job_id}; filtered listings will "
                "use the full jobstore scan until a successful reconcile"
            )

    def _delete_schedule_index_row(self, job_id: str) -> None:
        self._delete_schedule_index_rows([job_id])

    def _delete_schedule_index_rows(self, job_ids: list[str]) -> None:
        if self._schedule_index is None or not job_ids:
            return
        try:
            self._schedule_index.delete_many(job_ids)
        except Exception:
            logger.warning("Failed to remove stale schedule index rows", exc_info=True)

    def _restore_reused_index_rows(self, job_ids: list[str]) -> None:
        """Put back the row of any job set again under one of *job_ids*, the
        rows just dropped for having no job.

        A chat's turn at the budget reset reuses its id, so a new one can be
        set between a listing finding the old job gone and the drop, and the
        drop would hide it from the chat's listings until the next reconcile.
        Every schedule is added before its row is written, so reading the job
        after the drop catches each such row.
        """
        for job_id in job_ids:
            try:
                job = self.scheduler.get_job(job_id, jobstore=Jobstores.EXECUTION.value)
            except Exception:
                logger.warning(
                    "Could not load job %s to check its dropped index row",
                    job_id,
                    exc_info=True,
                )
                continue
            info = _job_to_info(job) if job else None
            if info is not None:
                self._upsert_schedule_index_row(job_id, info)

    def _mark_schedule_index_ready(self, failure_version: int) -> None:
        with self._jobs_cache_lock:
            if self._schedule_index_failure_version == failure_version:
                self._schedule_index_ready = True

    def _reconcile_schedule_index(self) -> None:
        """Rebuild the index from a full jobstore scan (startup + daily)."""
        index = self._schedule_index
        if index is None:
            return
        if not self.scheduler.running:
            # BaseScheduler.shutdown() flips the state outside the jobstore
            # lock, after which get_jobs()/get_job() answer "nothing" for
            # everything. Reconciling on that view would wipe the shared
            # index for every replica.
            logger.warning("Scheduler is not running; skipping index reconcile")
            return
        # Idempotent; repairs a table whose creation failed at startup.
        index.ensure_table()
        with self._jobs_cache_lock:
            failure_version = self._schedule_index_failure_version
        jobs = self.scheduler.get_jobs(jobstore=Jobstores.EXECUTION.value)
        if not jobs and failure_version:
            return
        entries = []
        for job in jobs:
            info = _job_to_info(job)
            if info is None:
                # System/maintenance jobs and corrupted rows aren't
                # user-listable, so they don't get index rows either.
                continue
            entries.append(_index_entry(job.id, info))
        index.upsert_many(entries)

        # Clear rows whose job is gone — but verify each against the live
        # jobstore first: a schedule added while this scan ran is in the
        # index and not in our snapshot, and must survive.
        stale = index.all_job_ids() - {e.job_id for e in entries}
        if not self.scheduler.running or (not jobs and stale):
            # A shutdown raced the scan, or the raw scan came back empty while
            # the index still has rows: neither is evidence the rows are
            # stale, so keep them for the next reconcile. (Test the raw scan,
            # not `entries`: a jobstore holding only system jobs is a
            # legitimate empty listing whose stale rows must still go.)
            logger.warning(
                "Skipping stale-row sweep: scan returned %d jobs against %d "
                "index rows (running=%s)",
                len(jobs),
                len(stale),
                self.scheduler.running,
            )
            self._mark_schedule_index_ready(failure_version)
            return
        confirmed_gone = []
        for job_id in stale:
            try:
                if (
                    self.scheduler.get_job(job_id, jobstore=Jobstores.EXECUTION.value)
                    is None
                ):
                    confirmed_gone.append(job_id)
            except Exception:
                # A row that cannot be reconstituted is not proof the job is
                # gone; leave it for the full scan's own cleanup.
                logger.warning(
                    "Could not load job %s while reconciling the index",
                    job_id,
                    exc_info=True,
                )
        if not self.scheduler.running:
            return
        index.delete_many(confirmed_gone)
        self._restore_reused_index_rows(confirmed_gone)

        self._mark_schedule_index_ready(failure_version)
        logger.info(
            f"Schedule index reconciled: {len(entries)} rows, "
            f"{len(confirmed_gone)} stale rows removed"
        )

    def _start_schedule_index_backfill(self) -> None:
        if self._schedule_index is None:
            return

        def _run():
            try:
                sleep(_SCHEDULE_INDEX_SETTLE_S)
                self._reconcile_schedule_index()
            except Exception:
                logger.exception(
                    "Schedule index backfill failed; filtered schedule reads "
                    "will use the full jobstore scan until the next reconcile"
                )

        threading.Thread(target=_run, daemon=True, name="ScheduleIndexBackfill").start()

    @expose
    def execute_reconcile_schedule_index(self):
        """Manually trigger a schedule index rebuild."""
        return reconcile_schedule_index()

    @expose
    def get_execution_schedules(
        self,
        graph_id: str | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
        kind: str | None = None,
        organization_id: str | None = None,
        team_ids: list[str] | None = None,
        include_paused: bool = False,
    ) -> list[Union[GraphExecutionJobInfo, CopilotTurnJobInfo]]:
        """Return schedules of both kinds, filtered by the given fields.

        *kind* may be ``"graph"``, ``"copilot_turn"``, or ``None`` for all.
        Graph-only filters (*graph_id*) silently skip copilot-turn rows;
        copilot-only filters (*session_id*) silently skip graph rows.

        With *organization_id* (from a membership-verified RequestContext)
        the org/team visibility rules apply instead of strict ownership:
        own legacy untagged schedules + org-home schedules + schedules of
        teams in *team_ids* (resolved by the caller, who has async DB access). Expert
        and Copilot-turn schedules remain owner-only for scoped calls. Trusted global callers
        that provide neither *user_id* nor *organization_id* receive all jobs.

        Paused jobs (``next_run_time is None``) are hidden by default —
        excluded at the SQL level via ``_get_active_jobs_cached`` rather than
        filtered out afterwards — which is what keeps a fired expert's
        suspended schedules out of every user-facing listing. *include_paused*
        is for the lifecycle callers that have to find them again to resume
        them; that path reads the unfiltered ``_get_jobs_cached`` instead.
        Fired one-shot jobs share the same null marker, so they resurface too
        — filter by kind/id if that matters to the caller.
        """
        jobs: list[JobObj] = self._get_schedule_jobs(
            user_id=user_id,
            graph_id=graph_id,
            session_id=session_id,
            kind=kind,
            organization_id=organization_id,
            include_paused=include_paused,
        )
        results: list[Union[GraphExecutionJobInfo, CopilotTurnJobInfo]] = []
        for job in jobs:
            info = _job_to_info(job)
            if info is None:
                continue
            if kind is not None and info.kind != kind:
                continue
            if not _visible_to(info, user_id, organization_id, team_ids):
                continue
            if graph_id is not None and (
                not isinstance(info, GraphExecutionJobInfo) or info.graph_id != graph_id
            ):
                continue
            if session_id is not None and (
                not isinstance(info, CopilotTurnJobInfo)
                or info.session_id != session_id
            ):
                continue
            results.append(info)
        return results

    @expose
    def get_graph_schedule_next_runs(
        self, user_id: str, graph_id: str | None = None
    ) -> dict[str, str] | None:
        """Each of *user_id*'s graphs' earliest next run, in UTC ISO format, read
        from the schedule index without loading any schedule. None while the
        index cannot answer, so the caller lists the schedules instead."""
        index = self._schedule_index
        store = self._persistent_jobstores.get(Jobstores.EXECUTION.value)
        with self._jobs_cache_lock:
            ready = self._schedule_index_ready
            failure_version = self._schedule_index_failure_version
        if index is None or store is None or not ready:
            return None
        try:
            runs = index.earliest_next_runs(
                store.jobs_t, user_id=user_id, graph_id=graph_id
            )
        except Exception:
            logger.warning("Schedule index next-run query failed", exc_info=True)
            return None
        with self._jobs_cache_lock:
            still_ready = (
                self._schedule_index_ready
                and self._schedule_index_failure_version == failure_version
            )
        # A write that failed under the query leaves the index short of a
        # schedule, which the caller would render as "not scheduled".
        if not still_ready:
            return None
        return {
            run_graph_id: datetime.fromtimestamp(timestamp, tz=timezone.utc).isoformat()
            for run_graph_id, timestamp in runs.items()
        }

    @expose
    def get_graph_execution_schedule(
        self,
        schedule_id: str,
        user_id: str,
        organization_id: str | None = None,
        team_ids: list[str] | None = None,
    ) -> GraphExecutionJobInfo | None:
        """One graph schedule, paused ones included, if *user_id* may see it
        under the rules :meth:`get_execution_schedules` applies."""
        try:
            job = self.scheduler.get_job(
                schedule_id, jobstore=Jobstores.EXECUTION.value
            )
        except UnreadableJobError:
            # Answer for this one schedule as the listing did; the row is kept,
            # and a listing parks it and reports the restore failure.
            logger.error(
                f"Schedule {schedule_id} is unreadable; answering as absent",
                exc_info=True,
            )
            return None
        info = _job_to_info(job) if job else None
        if not isinstance(info, GraphExecutionJobInfo):
            return None
        return info if _visible_to(info, user_id, organization_id, team_ids) else None

    @expose
    def execute_flush_matured_alerts(self):
        flush_matured_alerts()

    @expose
    def execute_send_due_briefings(self):
        send_due_briefings()

    @expose
    def get_parked_jobs(
        self, limit: int | None = _PARKED_SCAN_LIMIT
    ) -> dict[str, list[str]]:
        """Job ids the scheduler could not restore, per jobstore.

        Bounded by default: paused and fired-once rows accumulate forever and
        each one read here is deserialized. Pass ``limit=None`` for the whole
        set, accepting a scan proportional to that backlog.
        """
        return {
            alias: store.get_parked_job_ids(limit=limit)
            for alias, store in self._persistent_jobstores.items()
        }

    @expose
    def reconcile_parked_jobs(self) -> dict[str, list[str]]:
        """Make repaired rows resumable again, per jobstore.

        For a repair made without ``jobstore_backfill``, which already does
        this for the rows it rewrites.
        """
        return {
            alias: store.reconcile_repaired_jobs()
            for alias, store in self._persistent_jobstores.items()
        }

    @expose
    def execute_report_late_executions(self):
        return report_late_executions()

    @expose
    def execute_report_block_error_rates(self):
        return report_block_error_rates()

    @expose
    def execute_report_orphaned_auth_identities(self):
        """Manually trigger the auth-identity invariant check and heal."""
        return report_orphaned_auth_identities()

    @expose
    def execute_report_no_plan_api_activity(self):
        """Manually post yesterday's report of no-plan API activity."""
        return no_plan_api_activity_report()

    @expose
    def execute_report_stalled_account_erasures(self):
        """Manually trigger the check for stalled account erasures."""
        return report_stalled_account_erasures()

    @expose
    def execute_cleanup_expired_files(self):
        """Manually trigger cleanup of expired cloud storage files."""
        return cleanup_expired_files()

    @expose
    def execute_cleanup_oauth_tokens(self):
        """Manually trigger cleanup of expired OAuth tokens."""
        return cleanup_oauth_tokens()

    @expose
    def execute_report_execution_accuracy_alerts(self):
        """Manually trigger execution accuracy alert checking."""
        return execution_accuracy_alerts()

    @expose
    def execute_ensure_embeddings_coverage(self):
        """Manually trigger embedding backfill for approved store agents."""
        return ensure_embeddings_coverage()

    # --- Memory crons and the community sweep ---

    @expose
    def remove_scope_memory_jobs(self, scope: MemoryScope) -> list[str]:
        """Remove every dream-system cron of one memory scope (``jobs_for``:
        an expert's has no skill-learning cron); returns the job ids removed.
        The ids derive from the scope, so a caller can only ever reach that
        scope's crons. The registry calls this when it pauses or wipes a
        scope."""
        jobs = [
            self.scheduler.get_job(
                job.job_id(scope), jobstore=Jobstores.EXECUTION.value
            )
            for job in jobs_for(scope)
        ]
        removed = [job.id for job in jobs if job is not None and _removed(job)]
        if removed:
            logger.info("Removed the memory crons of %s", scope_label(scope))
        return removed

    def _reconcile_memory_crons(self) -> None:
        """One reconcile pass (``reconcile_memory_scope_crons``), its listing
        of the dream-system crons included, under
        ``MEMORY_CRON_RECONCILE_TIMEOUT_SECONDS``."""
        try:
            report = run_async(
                reconcile(_SchedulerCrons(self)),
                timeout=MEMORY_CRON_RECONCILE_TIMEOUT_SECONDS,
                cancel_on_timeout=True,
            )
        except concurrent.futures.TimeoutError:
            logger.warning(
                "Memory cron reconcile cut off; the next pass carries on after "
                "the last scope it took"
            )
            return
        if report.restored or report.dropped or report.removed or report.failed:
            logger.info(
                "Memory cron reconcile: restored %d, took back %d, removed the "
                "crons of %d scopes, %d failed",
                len(report.restored),
                len(report.dropped),
                len(report.removed),
                len(report.failed),
            )

    def _memory_crons(self) -> list[ListedCron]:
        """Every dream-system cron that names a scope, with its timezone."""
        return [
            cron
            for job in self._memory_jobs()
            if (cron := listed_cron(job)) is not None
        ]

    def _memory_jobs(self) -> list[JobObj]:
        """Every dream-system cron in the EXECUTION jobstore, in one read
        filtered by job-id prefix and stopped by the database after
        ``MEMORY_CRON_LISTING_TIMEOUT_SECONDS``."""
        ids = self._execution_jobstore.jobs_t.c.id
        return self._execution_jobstore._get_jobs(
            or_(
                *(
                    ids.startswith(f"{job.job_id_prefix}_", autoescape=True)
                    for job in DREAM_SYSTEM_JOBS
                )
            ),
            statement_timeout=MEMORY_CRON_LISTING_TIMEOUT_SECONDS,
        )

    def _add_memory_job(
        self,
        func: Callable[..., object],
        crontab: str,
        job: DreamSystemJob,
        scope: MemoryScope,
        user_timezone: str,
        reconciled: bool = False,
    ) -> JobObj:
        """Add, or replace, one dream-system cron of ``scope``; tagged as the
        reconcile's when it registers it (``RECONCILED_SUFFIX``)."""
        tag = RECONCILED_SUFFIX if reconciled else ""
        kwargs: dict[str, object] = {**memory_job_kwargs(scope)}
        if scope.expert_id is not None:
            kwargs["func"] = func
            func = execute_expert_memory_cron
        added = self.scheduler.add_job(
            func,
            kwargs=kwargs,
            trigger=CronTrigger.from_crontab(crontab, timezone=user_timezone),
            id=job.job_id(scope),
            name=f"{job.name} for {scope_label(scope)}{tag}",
            jobstore=Jobstores.EXECUTION.value,
            replace_existing=True,
            max_instances=1,
            misfire_grace_time=_MEMORY_CRON_MISFIRE_GRACE.get(job.job_id_prefix),
        )
        logger.info(
            "Registered %s job %s for %s in tz %s",
            job.name,
            added.id,
            scope_label(scope),
            user_timezone,
        )
        return added

    def _delete_account_memory_job(self, user_id: str, job: DreamSystemJob) -> bool:
        """Remove one of the account's crons, the registry forgetting it
        first: the reconcile restores a cron a row records, and takes back
        only one it registered itself once the row stops recording it, so the
        record goes before the job. A forget that fails keeps the job, and
        says so. The next ``ensure_scope_scheduled`` registers it again."""
        scope = MemoryScope.for_user(user_id)
        existing = self.scheduler.get_job(
            job.job_id(scope), jobstore=Jobstores.EXECUTION.value
        )
        if not existing:
            return False
        if not _forget_dream_registration(scope, job):
            logger.warning(
                "Kept %s job for user %s: the registry could not forget it",
                job.name,
                user_id[:12],
            )
            return False
        _removed(existing)
        logger.info("Removed %s job for user %s", job.name, user_id[:12])
        return True

    def _drop_memory_job(self, job: DreamSystemJob, scope: MemoryScope) -> None:
        """Remove one dream-system cron of ``scope`` if it is there."""
        try:
            self.scheduler.remove_job(
                job.job_id(scope), jobstore=Jobstores.EXECUTION.value
            )
        except JobLookupError:
            pass

    @expose
    def execute_community_rebuild_pass(self, user_id: str, force: bool = False) -> dict:
        """Manually trigger a community rebuild for one user (bypasses cron).

        Set ``force=True`` to bypass the activity gate inside
        ``rebuild_communities_for_user`` — useful for admin debugging
        when you want to rebuild even on an unchanged graph.
        """
        return run_async(
            rebuild_communities_for_user(user_id, force=force),
            timeout=SCHEDULER_DREAM_OPERATION_TIMEOUT_SECONDS,
        )

    def _register_posthog_lifecycle_sweep(self) -> None:
        """Daily PostHog lifecycle sweep: the safety net behind the webhook and
        signup hooks, and what moves a trial that ran out on the clock on.

        Cron rather than an interval, because replace_existing re-arms an
        interval from every restart. An unchanged job isn't re-registered
        either: replacing it recomputes ``next_run_time``, so a restart after
        04:15 but before the overdue run fires would skip that day's sweep.
        Left in place, the overdue run fires on start (``coalesce``, no
        misfire limit).
        """
        trigger = CronTrigger.from_crontab("15 4 * * *")
        existing = self.scheduler.get_job(
            _POSTHOG_LIFECYCLE_JOB_ID, jobstore=Jobstores.EXECUTION.value
        )
        if existing is not None and str(existing.trigger) == str(trigger):
            return
        self.scheduler.add_job(
            sync_posthog_lifecycles,
            trigger,
            id=_POSTHOG_LIFECYCLE_JOB_ID,
            replace_existing=True,
            max_instances=1,
            jobstore=Jobstores.EXECUTION.value,
        )

    def _register_no_plan_activity_report(self) -> None:
        """Daily just after the UTC day it reports ends, wherever it can list
        anyone. Registered like the PostHog sweep, so a restart after 00:05
        can't push that day's overdue report to tomorrow."""
        if not no_plan_report_enabled():
            return
        trigger = CronTrigger(hour=0, minute=5, timezone=ZoneInfo("UTC"))
        existing = self.scheduler.get_job(
            _NO_PLAN_ACTIVITY_REPORT_JOB_ID, jobstore=Jobstores.EXECUTION.value
        )
        if existing is not None and str(existing.trigger) == str(trigger):
            return
        self.scheduler.add_job(
            no_plan_api_activity_report,
            trigger,
            id=_NO_PLAN_ACTIVITY_REPORT_JOB_ID,
            replace_existing=True,
            max_instances=1,
            jobstore=Jobstores.EXECUTION.value,
        )

    def _register_recording_purge(self) -> None:
        """The brain-dump recording sweep, which keeps "deleted within 48
        hours" by running every ``RECORDING_PURGE_INTERVAL``.

        Registered like the PostHog sweep: replacing an interval job re-arms
        it at start + interval, so restarts closer together than the
        interval would postpone the sweep indefinitely. An unchanged job is
        left with the next run it has, and an overdue run fires on start.
        """
        trigger = IntervalTrigger(
            seconds=int(RECORDING_PURGE_INTERVAL.total_seconds()),
            timezone=timezone.utc,
        )
        existing = self.scheduler.get_job(
            RECORDING_PURGE_JOB_ID, jobstore=Jobstores.EXECUTION.value
        )
        if existing is not None and str(existing.trigger) == str(trigger):
            return
        self.scheduler.add_job(
            purge_expired_recordings_job,
            trigger,
            id=RECORDING_PURGE_JOB_ID,
            replace_existing=True,
            max_instances=1,
            jobstore=Jobstores.EXECUTION.value,
        )

    def _register_memory_cron_reconcile(self) -> None:
        """The memory cron reconcile (``reconcile_memory_scope_crons``), the
        level-triggered backstop of the registry's pause, resume and ensure
        (``copilot/dream/scope_reconcile.py``), every
        ``RECONCILE_INTERVAL_MINUTES``.

        Each process starts with an immediate pass. Keep the job in memory
        so an old scheduler cannot park it during a rolling deploy.
        Overlapping passes replay the same bounded, idempotent work.
        """
        trigger = IntervalTrigger(minutes=RECONCILE_INTERVAL_MINUTES)
        self.scheduler.add_job(
            reconcile_memory_scope_crons,
            trigger,
            id=_MEMORY_CRON_RECONCILE_JOB_ID,
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            next_run_time=datetime.now(ZoneInfo("UTC")),
            jobstore=Jobstores.MEMORY_CRON_RECONCILE.value,
        )

    def _register_community_sweep(self) -> None:
        """The hourly community sweep (``rebuild_due_communities_job``),
        process-local like the reconcile, with a pass at start so a deploy
        removes the old per-scope crons at once."""
        self.scheduler.add_job(
            rebuild_due_communities_job,
            IntervalTrigger(hours=1),
            id=_COMMUNITY_SWEEP_JOB_ID,
            replace_existing=True,
            max_instances=1,
            coalesce=True,
            next_run_time=datetime.now(ZoneInfo("UTC")),
            jobstore=Jobstores.MEMORY_CRON_RECONCILE.value,
        )

    def _sweep_communities(self) -> None:
        try:
            removed = self._remove_community_crons()
        except Exception:
            logger.warning(
                "Could not remove the per-scope community crons", exc_info=True
            )
        else:
            if removed:
                logger.info(f"Removed {removed} per-scope community rebuild crons")
        try:
            run_async(
                rebuild_due_communities(
                    _expert_scope_status, SCHEDULER_DREAM_OPERATION_TIMEOUT_SECONDS
                ),
                timeout=COMMUNITY_SWEEP_TIMEOUT_SECONDS,
                cancel_on_timeout=True,
            )
        except concurrent.futures.TimeoutError:
            logger.warning("Community sweep cut off; the next run takes the rest")

    def _remove_community_crons(self) -> int:
        """Remove every per-scope community rebuild cron from the EXECUTION
        jobstore, a batch of ids at a time; how many it removed. Each goes
        through ``remove_job``, which holds APScheduler's jobstore lock, so a
        dispatch pass never loses a row it is about to update, and gives up
        after ``MEMORY_CRON_WRITE_TIMEOUT_SECONDS`` on a row another
        transaction holds rather than keep that lock."""
        ids = self._execution_jobstore.jobs_t.c.id
        query = (
            select(ids)
            .where(ids.startswith(f"{COMMUNITY_REBUILD_JOB_PREFIX}_", autoescape=True))
            .limit(COMMUNITY_CRON_REMOVAL_BATCH)
        )
        removed = 0
        token = WRITE_TIMEOUT.set(MEMORY_CRON_WRITE_TIMEOUT_SECONDS)
        try:
            while True:
                with self._execution_jobstore.engine.connect() as connection:
                    batch = connection.execute(query).scalars().all()
                for job_id in batch:
                    try:
                        self.scheduler.remove_job(job_id, Jobstores.EXECUTION.value)
                        removed += 1
                    except JobLookupError:
                        pass
                if len(batch) < COMMUNITY_CRON_REMOVAL_BATCH:
                    return removed
        finally:
            WRITE_TIMEOUT.reset(token)

    # --- Morning briefing ---
    #
    # Daily per-user cron at user-local 09:00. The job body's flag gate and
    # idempotency (per local calendar date) live inside
    # ``generate_and_deliver_briefing`` itself, so — unlike community
    # rebuild — there's no registration-time flag check here.

    @expose
    def add_morning_briefing_schedule(
        self,
        user_id: str,
        user_timezone: str = "UTC",
    ) -> dict:
        """Register a daily morning briefing for one user.

        Re-registration with an unchanged timezone is a no-op rather than a
        ``replace_existing`` write: APScheduler recomputes ``next_run_time``
        on the replace path, so replacing a job whose 09:00 fire is already
        overdue (e.g. after a scheduler restart) would push it to tomorrow
        and lose that day's briefing entirely.
        """
        if not user_timezone:
            user_timezone = "UTC"

        job_id = f"morning_briefing_{user_id}"
        existing = self.scheduler.get_job(job_id, jobstore=Jobstores.EXECUTION.value)
        if existing is not None and _job_timezone_name(existing) == user_timezone:
            return {
                "id": existing.id,
                "user_id": user_id,
                "user_timezone": user_timezone,
                "next_run_time": (
                    existing.next_run_time.isoformat()
                    if existing.next_run_time
                    else None
                ),
                "skipped": True,
                "reason": "already_registered",
            }

        job = self.scheduler.add_job(
            execute_morning_briefing,
            kwargs={"user_id": user_id},
            trigger=CronTrigger.from_crontab(
                _morning_briefing_crontab(user_id), timezone=user_timezone
            ),
            id=job_id,
            name=f"Morning briefing for {user_id[:12]}",
            jobstore=Jobstores.EXECUTION.value,
            replace_existing=True,
            max_instances=1,
        )
        logger.info(
            "Registered morning briefing job %s for user %s in tz %s",
            job.id,
            user_id[:12],
            user_timezone,
        )
        return {
            "id": job.id,
            "user_id": user_id,
            "user_timezone": user_timezone,
            "next_run_time": (
                job.next_run_time.isoformat() if job.next_run_time else None
            ),
        }

    @expose
    def remove_morning_briefing_schedule(self, user_id: str) -> dict:
        """Delete one user's morning-briefing cron.

        Deliberately not routed through ``delete_graph_execution_schedule``:
        that path authorizes via ``_job_to_info``, which parses only graph and
        copilot-turn kwargs and would reject this job's ``{"user_id": ...}``
        shape as corrupt. The job id embeds the user id, so it is self-scoping.
        """
        job_id = f"morning_briefing_{user_id}"
        job = self.scheduler.get_job(job_id, jobstore=Jobstores.EXECUTION.value)
        if job is None:
            return {"id": job_id, "user_id": user_id, "removed": False}
        job.remove()
        self._invalidate_jobs_cache()
        logger.info(f"Removed morning briefing job {job_id} for user {user_id[:12]}")
        return {"id": job_id, "user_id": user_id, "removed": True}

    # --- Dream nightly batch (P-0.2 + P-0.4 consolidated) ---
    #
    # ONE per-user cron at user-local 03:00 fans out all batch-family
    # work (dream pass, ratification supersession sweep, plus future
    # P2 / P3 / P4 / P11 submitters). The separate dream-pass and
    # ratification-pass crons that previously existed are gone — both
    # are now submitters inside this nightly cron's body.
    #
    # In real-batch mode this cron returns in seconds (each submitter
    # just enqueues to the provider's batch API; results land hours
    # later via the ``copilot_batch_executor`` poller). In
    # sync_baseline mode (today, until P0.1 adapter stubs are filled
    # in) each submitter inlines its work.
    #
    # ``execute_ratification_pass_now`` remains as an admin-callable
    # sync endpoint because ratification is Cypher-only and finishes in
    # seconds (no batch SLA to amortise). The dream pass + nightly fan-
    # out moved to fire-and-forget + JobStatus polling — see
    # ``schedule_immediate_*`` below — so their old sync ``_now``
    # methods were removed in Step 9 of the providers rollout.

    @expose
    def add_nightly_batch_schedule(
        self,
        user_id: str,
        user_timezone: str = "UTC",
    ) -> dict:
        """The account's nightly batch cron: the scope-keyed method for
        ``MemoryScope.for_user(user_id)``, whose job id is unchanged."""
        return self.add_scope_nightly_batch_schedule(
            MemoryScope.for_user(user_id), user_timezone
        )

    @expose
    def add_scope_nightly_batch_schedule(
        self,
        scope: MemoryScope,
        user_timezone: str = "UTC",
    ) -> dict:
        """Register the nightly batch-family fan-out cron of one memory scope.

        Gated by ``Flag.DREAM_PASS_ENABLED`` for the scope's owner. When
        the flag is off the call is a no-op — returns a structured
        "skipped" dict matching the shape of a successful registration.
        Defense-in-depth: the registry in ``copilot/dream/registry.py``
        already gates this, but direct callers (admin endpoint, ad-hoc
        scripts) bypass it. Only adds the job: the registry row that lets
        it fire is the registry's to write.
        """
        from backend.util.feature_flag import Flag, is_feature_enabled

        user_timezone = user_timezone or "UTC"
        if not run_async(
            is_feature_enabled(Flag.DREAM_PASS_ENABLED, scope.owner_user_id)
        ):
            logger.info(
                "Nightly batch registration skipped for %s — "
                "DREAM_PASS_ENABLED flag is off.",
                scope_label(scope),
            )
            return memory_job_skipped(scope, user_timezone, "dream_pass_disabled")
        job = self._add_memory_job(
            *_MEMORY_CRONS[NIGHTLY_BATCH_JOB_PREFIX],
            dream_system_job(NIGHTLY_BATCH_JOB_PREFIX),
            scope,
            user_timezone,
        )
        return memory_job_result(scope, job.id, job.next_run_time, user_timezone)

    @expose
    def delete_nightly_batch_schedule(self, user_id: str) -> bool:
        """Remove the account's nightly batch cron."""
        return self._delete_account_memory_job(
            user_id, dream_system_job(NIGHTLY_BATCH_JOB_PREFIX)
        )

    @expose
    def add_skill_learning_schedule(
        self,
        user_id: str,
        user_timezone: str = "UTC",
    ) -> dict:
        """The account's nightly skill-learning cron: the scope-keyed method
        for ``MemoryScope.for_user(user_id)``, whose job id is unchanged."""
        return self.add_scope_skill_learning_schedule(
            MemoryScope.for_user(user_id), user_timezone
        )

    @expose
    def add_scope_skill_learning_schedule(
        self,
        scope: MemoryScope,
        user_timezone: str = "UTC",
    ) -> dict:
        """Register the nightly skill-learning cron of an account's scope.

        Gated by ``Flag.DREAM_SKILL_LEARNING_ENABLED`` for the owner,
        independent of the dream pass gate. An expert's scope has no such
        cron (one pass reviews the account's skills and its experts'), so it
        is refused. Fires at 03:00 owner-local. A cron already registered in
        that timezone is kept as it is, its next run included, so an overdue
        run is not pushed back a day, and reported as registered. A missed
        run is caught up only the same morning
        (``_MEMORY_CRON_MISFIRE_GRACE``): at most one run, and the pass
        re-checks every source's eligibility, so a stale proposal is never
        applied by a catch-up run. Only adds the job: the registry row that
        lets it fire is the registry's to write.
        """
        from backend.util.feature_flag import Flag, is_feature_enabled

        user_timezone = user_timezone or "UTC"
        if scope.is_expert:
            return memory_job_skipped(scope, user_timezone, "account_only")
        if not run_async(
            is_feature_enabled(Flag.DREAM_SKILL_LEARNING_ENABLED, scope.owner_user_id)
        ):
            logger.info(
                "Skill learning registration skipped for %s — "
                "DREAM_SKILL_LEARNING_ENABLED flag is off.",
                scope_label(scope),
            )
            return memory_job_skipped(scope, user_timezone, "skill_learning_disabled")
        job = dream_system_job(SKILL_LEARNING_JOB_PREFIX)
        existing = self.scheduler.get_job(
            job.job_id(scope), jobstore=Jobstores.EXECUTION.value
        )
        if existing is not None and _job_timezone_name(existing) == user_timezone:
            return memory_job_result(
                scope, existing.id, existing.next_run_time, user_timezone
            )
        added = self._add_memory_job(
            *_MEMORY_CRONS[SKILL_LEARNING_JOB_PREFIX], job, scope, user_timezone
        )
        return memory_job_result(scope, added.id, added.next_run_time, user_timezone)

    @expose
    def delete_skill_learning_schedule(self, user_id: str) -> bool:
        """Remove the account's nightly skill-learning cron."""
        return self._delete_account_memory_job(
            user_id, dream_system_job(SKILL_LEARNING_JOB_PREFIX)
        )

    @expose
    def execute_skill_learning_now(self, user_id: str) -> dict:
        """Run one skill-learning pass synchronously (owner/admin trigger)."""
        from backend.copilot.learning.nightly import run_skill_learning_pass

        result = run_async(
            run_skill_learning_pass(user_id, trigger="admin"),
            timeout=SCHEDULER_DREAM_OPERATION_TIMEOUT_SECONDS,
        )
        return result.model_dump(mode="json")

    @expose
    def schedule_held_wake(
        self, user_id: str, session_id: str, delay_seconds: float
    ) -> None:
        """Wake the chat's answered cards in *delay_seconds*. Keyed by chat, so
        each later answer moves the one job, and stored, so it runs after a
        restart however late."""
        self.scheduler.add_job(
            execute_held_wake,
            kwargs={"user_id": user_id, "session_id": session_id},
            trigger="date",
            run_date=datetime.now(timezone.utc) + timedelta(seconds=delay_seconds),
            id=f"held_wake_{session_id}",
            jobstore=Jobstores.EXECUTION.value,
            replace_existing=True,
        )

    # ---- Fire-and-forget admin triggers (JobStatus-aware) -------------------
    #
    # The ``schedule_immediate_*`` methods schedule the matching
    # ``*_with_status`` wrapper to run on the APScheduler thread pool
    # at the current time, then return immediately. The admin route
    # writes the initial ``state="queued"`` row before calling these;
    # the wrapper writes ``running`` / phase transitions / ``complete``
    # / ``errored``. The admin frontend polls a GET endpoint to render
    # progress without holding an HTTP connection open for minutes.

    @expose
    def schedule_immediate_nightly_batch(self, user_id: str, job_id: str) -> dict:
        """Schedule a one-shot nightly batch run keyed by ``job_id``.

        The admin endpoint that calls this has already written an
        initial ``state="queued"`` JobStatus row, so this method just
        adds the APScheduler job and returns immediately. The wrapper
        body is responsible for advancing the status row.
        """
        import datetime as _dt

        scheduler_job_id = f"adhoc_nightly_{job_id}"
        self.scheduler.add_job(
            execute_nightly_batch_with_status,
            kwargs={"user_id": user_id, "job_id": job_id},
            trigger="date",
            run_date=_dt.datetime.now(_dt.timezone.utc),
            id=scheduler_job_id,
            jobstore=Jobstores.EXECUTION.value,
            replace_existing=False,
            max_instances=1,
        )
        logger.info(
            "Scheduled immediate nightly batch %s for user %s",
            job_id[:12],
            user_id[:12],
        )
        return {"scheduled": True, "job_id": job_id, "kind": "nightly"}

    @expose
    def schedule_immediate_dream_pass(
        self, user_id: str, job_id: str, force: bool = False
    ) -> dict[str, Any]:
        """Schedule a one-shot dream pass run keyed by ``job_id``; ``force``
        goes to the pass's guard (see ``execute_dream_pass_with_status``)."""
        import datetime as _dt

        scheduler_job_id = f"adhoc_dream_{job_id}"
        self.scheduler.add_job(
            execute_dream_pass_with_status,
            kwargs={"user_id": user_id, "job_id": job_id, "force": force},
            trigger="date",
            run_date=_dt.datetime.now(_dt.timezone.utc),
            id=scheduler_job_id,
            jobstore=Jobstores.EXECUTION.value,
            replace_existing=False,
            max_instances=1,
        )
        logger.info(
            "Scheduled immediate dream pass %s for user %s",
            job_id[:12],
            user_id[:12],
        )
        return {"scheduled": True, "job_id": job_id, "kind": "dream_pass"}

    @expose
    def schedule_immediate_community_rebuild(self, user_id: str, job_id: str) -> dict:
        """Schedule a one-shot community rebuild run keyed by ``job_id``."""
        import datetime as _dt

        scheduler_job_id = f"adhoc_rebuild_{job_id}"
        self.scheduler.add_job(
            execute_community_rebuild_with_status,
            kwargs={"user_id": user_id, "job_id": job_id},
            trigger="date",
            run_date=_dt.datetime.now(_dt.timezone.utc),
            id=scheduler_job_id,
            jobstore=Jobstores.EXECUTION.value,
            replace_existing=False,
            max_instances=1,
        )
        logger.info(
            "Scheduled immediate community rebuild %s for user %s",
            job_id[:12],
            user_id[:12],
        )
        return {"scheduled": True, "job_id": job_id, "kind": "rebuild"}

    @expose
    def execute_ratification_pass_now(self, user_id: str) -> dict:
        """Run the ratification sweep in isolation (admin debug endpoint).

        Bypasses the nightly batch cron and runs only the ratification
        supersession sweep. Useful for testing ratification logic
        without waiting for / running the full nightly fan-out.
        """
        from backend.copilot.dream.ratification import run_ratification_pass

        result = run_async(run_ratification_pass(user_id))
        return result.model_dump(mode="json")


def _check_schedule_size(kwargs: dict[str, Any]) -> None:
    """Refuse a schedule whose stored job would exceed the configured size.

    The skipped-runs notice isn't counted: it is the scheduler's state, not
    the owner's, so a schedule near the limit still takes the edit that fixes
    it. The notice is a few short fields, so it can't grow."""
    kwargs = _without_notice(kwargs)
    size = len(json_dumps(kwargs).encode())
    limit = config.max_schedule_payload_bytes
    if size > limit:
        raise ValueError(
            f"This schedule is too large to save: {size:,} bytes, over the "
            f"limit of {limit:,}. Shorten its inputs or message and try again."
        )
    values = _json_value_count(kwargs)
    value_limit = config.max_schedule_payload_values
    if values > value_limit:
        raise ValueError(
            f"This schedule has too many items to save: {values:,}, over the "
            f"limit of {value_limit:,}. Shorten its inputs or message and try again."
        )


def _without_notice(kwargs: dict[str, Any]) -> dict[str, Any]:
    """A schedule's stored kwargs less its skipped-runs notice."""
    return {key: value for key, value in kwargs.items() if key != "runs_skipped"}


def _json_value_count(data: Any) -> int:
    """How many values JSON data holds, containers included."""
    count, pending = 0, [data]
    while pending:
        value = pending.pop()
        count += 1
        if isinstance(value, dict):
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return count


_STORED_VALUE_BYTES = 64


def _stored_size(data: Any) -> int:
    """JSON data's size as Python holds it: each string's own size, and a fixed
    size for every other value."""
    size, pending = 0, [data]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            size += sys.getsizeof(value)
            continue
        size += _STORED_VALUE_BYTES
        if isinstance(value, dict):
            pending.extend(value)
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return size


_USER_SCHEDULE_FUNC_REFS = frozenset(
    obj_to_ref(func) for func in (execute_graph, execute_copilot_turn)
)


class _JobList:
    """One cached job list, when it expires, and the fetch replacing it."""

    def __init__(self) -> None:
        self.jobs: list[JobObj] | None = None
        self.expires_at = 0.0
        self.refresh: Future[list[JobObj]] | None = None


def _log_refresh_failure(refresh: "Future[list[JobObj]]") -> None:
    if (error := refresh.exception()) is not None:
        logger.warning(
            "Background schedule list refresh failed; serving the expired list",
            exc_info=error,
        )


def _visible_to(
    info: GraphExecutionJobInfo | CopilotTurnJobInfo,
    user_id: str | None,
    organization_id: str | None,
    team_ids: list[str] | None,
) -> bool:
    """With *organization_id* (from a membership-verified context): the
    org-home schedules there, those of teams in *team_ids*, and the caller's
    own legacy ones that name no organization. An Otto turn's schedule and an
    expert's stay their owner's. Without either id, a trusted global caller
    sees every schedule."""
    owner_only = isinstance(info, CopilotTurnJobInfo) or info.expert_id is not None
    if owner_only and user_id is not None and info.user_id != user_id:
        return False
    if organization_id is not None:
        # GraphExecutionJobArgs defaults organization_id to "" — normalise so
        # untagged rows never match an org clause.
        info_org = info.organization_id or None
        own_legacy = info.user_id == user_id and info_org is None
        in_org = info_org == organization_id and (
            info.team_id is None or info.team_id in (team_ids or [])
        )
        return own_legacy or in_org
    return user_id is None or info.user_id == user_id


class SchedulerClient(AppServiceClient):
    @classmethod
    def get_service_type(cls):
        return Scheduler

    add_execution_schedule = endpoint_to_async(Scheduler.add_graph_execution_schedule)
    add_copilot_turn_schedule = endpoint_to_async(Scheduler.add_copilot_turn_schedule)
    cancel_at_reset_turn = endpoint_to_async(Scheduler.cancel_at_reset_turn)
    delete_schedule = endpoint_to_async(Scheduler.delete_graph_execution_schedule)
    get_execution_schedule = endpoint_to_async(Scheduler.get_execution_schedule)
    update_execution_schedule = endpoint_to_async(
        Scheduler.update_graph_execution_schedule
    )
    pause_schedule = endpoint_to_async(Scheduler.pause_execution_schedule)
    resume_schedule = endpoint_to_async(Scheduler.resume_execution_schedule)
    resume_expert_schedule = endpoint_to_async(Scheduler.resume_expert_schedule)
    mark_runs_skipped = endpoint_to_async(Scheduler.mark_runs_skipped)
    confirm_runs_skipped = endpoint_to_async(Scheduler.confirm_runs_skipped)
    release_runs_skipped = endpoint_to_async(Scheduler.release_runs_skipped)
    skipped_runs_alerts_current = endpoint_to_async(
        Scheduler.skipped_runs_alerts_current
    )
    update_copilot_turn_cron = endpoint_to_async(Scheduler.update_copilot_turn_cron)
    # Graph-only typed list — for legacy callers that need GraphExecutionJobInfo.
    get_graph_execution_schedules = endpoint_to_async(
        Scheduler.get_graph_execution_schedules
    )
    # Polymorphic list — preferred for new callers; returns both kinds.
    get_execution_schedules = endpoint_to_async(Scheduler.get_execution_schedules)
    get_graph_execution_schedule = endpoint_to_async(
        Scheduler.get_graph_execution_schedule
    )
    get_graph_schedule_next_runs = endpoint_to_async(
        Scheduler.get_graph_schedule_next_runs
    )

    get_parked_jobs = endpoint_to_async(Scheduler.get_parked_jobs)
    reconcile_parked_jobs = endpoint_to_async(Scheduler.reconcile_parked_jobs)

    remove_scope_memory_jobs = endpoint_to_async(Scheduler.remove_scope_memory_jobs)
    execute_community_rebuild_pass = endpoint_to_async(
        Scheduler.execute_community_rebuild_pass
    )

    add_morning_briefing_schedule = endpoint_to_async(
        Scheduler.add_morning_briefing_schedule
    )
    remove_morning_briefing_schedule = endpoint_to_async(
        Scheduler.remove_morning_briefing_schedule
    )

    add_nightly_batch_schedule = endpoint_to_async(Scheduler.add_nightly_batch_schedule)
    add_scope_nightly_batch_schedule = endpoint_to_async(
        Scheduler.add_scope_nightly_batch_schedule
    )
    delete_nightly_batch_schedule = endpoint_to_async(
        Scheduler.delete_nightly_batch_schedule
    )
    add_skill_learning_schedule = endpoint_to_async(
        Scheduler.add_skill_learning_schedule
    )
    add_scope_skill_learning_schedule = endpoint_to_async(
        Scheduler.add_scope_skill_learning_schedule
    )
    delete_skill_learning_schedule = endpoint_to_async(
        Scheduler.delete_skill_learning_schedule
    )
    execute_skill_learning_now = endpoint_to_async(Scheduler.execute_skill_learning_now)

    # Ratification stays synchronous — Cypher-only, finishes in seconds.
    # The admin viz "Ratification" button still calls this directly.
    execute_ratification_pass_now = endpoint_to_async(
        Scheduler.execute_ratification_pass_now
    )

    # Fire-and-forget admin triggers — the admin route writes an
    # initial JobStatus row, calls these, and returns 202 immediately.
    # Frontend polls the JobStatus GET endpoint to render progress.
    schedule_immediate_nightly_batch = endpoint_to_async(
        Scheduler.schedule_immediate_nightly_batch
    )
    schedule_immediate_dream_pass = endpoint_to_async(
        Scheduler.schedule_immediate_dream_pass
    )
    schedule_immediate_community_rebuild = endpoint_to_async(
        Scheduler.schedule_immediate_community_rebuild
    )
    schedule_held_wake = endpoint_to_async(Scheduler.schedule_held_wake)
