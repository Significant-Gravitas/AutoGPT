import asyncio
import logging
from typing import List

from autogpt_libs.auth import requires_admin_user
from autogpt_libs.auth.models import User as AuthUser
from fastapi import APIRouter, HTTPException, Query, Security
from prisma.enums import AgentExecutionStatus
from pydantic import BaseModel

from backend.api.features.admin.model import (
    AgentDiagnosticsResponse,
    ExecutionDiagnosticsResponse,
)
from backend.api.features.experts import experts_db
from backend.data.diagnostics import (
    FailedExecutionDetail,
    OrphanedScheduleDetail,
    RunningExecutionDetail,
    ScheduleDetail,
    ScheduleHealthMetrics,
    cleanup_all_stuck_queued_executions,
    cleanup_orphaned_executions_bulk,
    cleanup_orphaned_schedules_bulk,
    get_agent_diagnostics,
    get_all_orphaned_execution_ids,
    get_all_schedules_details,
    get_all_stuck_queued_execution_ids,
    get_execution_diagnostics,
    get_failed_executions_count,
    get_failed_executions_details,
    get_invalid_executions_details,
    get_long_running_executions_details,
    get_orphaned_executions_details,
    get_orphaned_schedules_details,
    get_running_executions_details,
    get_schedule_health_metrics,
    get_stuck_queued_executions_details,
    stop_all_long_running_executions,
)
from backend.data.execution import get_graph_execution_owners, get_graph_executions
from backend.executor.utils import (
    ExecutionNotRequeuedError,
    add_graph_execution,
    send_graph_execution_cancels,
    stop_graph_execution,
)
from backend.util.concurrency import gather_bounded

logger = logging.getLogger(__name__)

# How many runs the bulk stop stops at a time.
STOP_CONCURRENCY = 4
# The most the bulk stop waits, under the web proxy's 30 s limit; a run still
# stopping past it has been sent its cancel, and the response lists it.
STOP_DEADLINE_SECONDS = 20.0
# A run that wasn't running ends at its stop's first read; one that has started
# since is waited on this long, then listed as still stopping.
IDLE_STOP_WAIT_SECONDS = 1.0

router = APIRouter(
    prefix="/admin",
    tags=["diagnostics", "admin"],
    dependencies=[Security(requires_admin_user)],
)


class RunningExecutionsListResponse(BaseModel):
    """Response model for list of running executions"""

    executions: List[RunningExecutionDetail]
    total: int


class FailedExecutionsListResponse(BaseModel):
    """Response model for list of failed executions"""

    executions: List[FailedExecutionDetail]
    total: int


class StopExecutionRequest(BaseModel):
    """Request model for stopping a single execution"""

    execution_id: str


class StopExecutionsRequest(BaseModel):
    """Request model for stopping multiple executions"""

    execution_ids: List[str]


class StopExecutionResponse(BaseModel):
    """Response model for stop execution operations"""

    success: bool
    stopped_count: int = 0
    still_stopping: list[str] = []
    message: str


class RequeueExecutionResponse(BaseModel):
    """Response model for requeue execution operations"""

    success: bool
    requeued_count: int = 0
    message: str


@router.get(
    "/diagnostics/executions",
    response_model=ExecutionDiagnosticsResponse,
    summary="Get Execution Diagnostics",
)
async def get_execution_diagnostics_endpoint():
    """
    Get comprehensive diagnostic information about execution status.

    Returns all execution metrics including:
    - Current state (running, queued)
    - Orphaned executions (>24h old, likely not in executor)
    - Failure metrics (1h, 24h, rate)
    - Long-running detection (stuck >1h, >24h)
    - Stuck queued detection
    - Throughput metrics (completions/hour)
    - RabbitMQ queue depths
    """
    logger.info("Getting execution diagnostics")

    diagnostics = await get_execution_diagnostics()

    response = ExecutionDiagnosticsResponse(
        running_executions=diagnostics.running_count,
        queued_executions_db=diagnostics.queued_db_count,
        queued_executions_rabbitmq=diagnostics.rabbitmq_queue_depth,
        cancel_queue_depth=diagnostics.cancel_queue_depth,
        orphaned_running=diagnostics.orphaned_running,
        orphaned_queued=diagnostics.orphaned_queued,
        failed_count_1h=diagnostics.failed_count_1h,
        failed_count_24h=diagnostics.failed_count_24h,
        failure_rate_24h=diagnostics.failure_rate_24h,
        stuck_running_24h=diagnostics.stuck_running_24h,
        stuck_running_1h=diagnostics.stuck_running_1h,
        oldest_running_hours=diagnostics.oldest_running_hours,
        stuck_queued_1h=diagnostics.stuck_queued_1h,
        queued_never_started=diagnostics.queued_never_started,
        invalid_queued_with_start=diagnostics.invalid_queued_with_start,
        invalid_running_without_start=diagnostics.invalid_running_without_start,
        completed_1h=diagnostics.completed_1h,
        completed_24h=diagnostics.completed_24h,
        throughput_per_hour=diagnostics.throughput_per_hour,
        timestamp=diagnostics.timestamp,
    )

    logger.info(
        f"Execution diagnostics: running={diagnostics.running_count}, "
        f"queued_db={diagnostics.queued_db_count}, "
        f"orphaned={diagnostics.orphaned_running + diagnostics.orphaned_queued}, "
        f"failed_24h={diagnostics.failed_count_24h}"
    )

    return response


@router.get(
    "/diagnostics/agents",
    response_model=AgentDiagnosticsResponse,
    summary="Get Agent Diagnostics",
)
async def get_agent_diagnostics_endpoint():
    """
    Get diagnostic information about agents.

    Returns:
        - agents_with_active_executions: Number of unique agents with running/queued executions
        - timestamp: Current timestamp
    """
    logger.info("Getting agent diagnostics")

    diagnostics = await get_agent_diagnostics()

    response = AgentDiagnosticsResponse(
        agents_with_active_executions=diagnostics.agents_with_active_executions,
        timestamp=diagnostics.timestamp,
    )

    logger.info(
        f"Agent diagnostics: with_active_executions={diagnostics.agents_with_active_executions}"
    )

    return response


@router.get(
    "/diagnostics/executions/running",
    response_model=RunningExecutionsListResponse,
    summary="List Running Executions",
)
async def list_running_executions(
    limit: int = 100,
    offset: int = 0,
):
    """
    Get detailed list of running and queued executions (recent, likely active).

    Args:
        limit: Maximum number of executions to return (default 100)
        offset: Number of executions to skip (default 0)

    Returns:
        List of running executions with details
    """
    logger.info(f"Listing running executions (limit={limit}, offset={offset})")

    executions = await get_running_executions_details(limit=limit, offset=offset)

    # Get total count for pagination
    diagnostics = await get_execution_diagnostics()
    total = diagnostics.running_count + diagnostics.queued_db_count

    return RunningExecutionsListResponse(executions=executions, total=total)


@router.get(
    "/diagnostics/executions/orphaned",
    response_model=RunningExecutionsListResponse,
    summary="List Orphaned Executions",
)
async def list_orphaned_executions(
    limit: int = 100,
    offset: int = 0,
):
    """
    Get detailed list of orphaned executions (>24h old, likely not in executor).

    Args:
        limit: Maximum number of executions to return (default 100)
        offset: Number of executions to skip (default 0)

    Returns:
        List of orphaned executions with details
    """
    logger.info(f"Listing orphaned executions (limit={limit}, offset={offset})")

    executions = await get_orphaned_executions_details(limit=limit, offset=offset)

    # Get total count for pagination
    diagnostics = await get_execution_diagnostics()
    total = diagnostics.orphaned_running + diagnostics.orphaned_queued

    return RunningExecutionsListResponse(executions=executions, total=total)


@router.get(
    "/diagnostics/executions/failed",
    response_model=FailedExecutionsListResponse,
    summary="List Failed Executions",
)
async def list_failed_executions(
    limit: int = Query(100, ge=1, le=1000),
    offset: int = Query(0, ge=0),
    hours: int = Query(24, ge=1, le=8760),
):
    """
    Get detailed list of failed executions.

    Args:
        limit: Maximum number of executions to return (default 100)
        offset: Number of executions to skip (default 0)
        hours: Number of hours to look back (default 24)

    Returns:
        List of failed executions with error details
    """
    logger.info(
        f"Listing failed executions (limit={limit}, offset={offset}, hours={hours})"
    )

    executions = await get_failed_executions_details(
        limit=limit, offset=offset, hours=hours
    )

    # Get total count for pagination
    # Always count actual total for given hours parameter
    total = await get_failed_executions_count(hours=hours)

    return FailedExecutionsListResponse(executions=executions, total=total)


@router.get(
    "/diagnostics/executions/long-running",
    response_model=RunningExecutionsListResponse,
    summary="List Long-Running Executions",
)
async def list_long_running_executions(
    limit: int = 100,
    offset: int = 0,
):
    """
    Get detailed list of long-running executions (RUNNING status >24h).

    Args:
        limit: Maximum number of executions to return (default 100)
        offset: Number of executions to skip (default 0)

    Returns:
        List of long-running executions with details
    """
    logger.info(f"Listing long-running executions (limit={limit}, offset={offset})")

    executions = await get_long_running_executions_details(limit=limit, offset=offset)

    # Get total count for pagination
    diagnostics = await get_execution_diagnostics()
    total = diagnostics.stuck_running_24h

    return RunningExecutionsListResponse(executions=executions, total=total)


@router.get(
    "/diagnostics/executions/stuck-queued",
    response_model=RunningExecutionsListResponse,
    summary="List Stuck Queued Executions",
)
async def list_stuck_queued_executions(
    limit: int = 100,
    offset: int = 0,
):
    """
    Get detailed list of stuck queued executions (QUEUED >1h, never started).

    Args:
        limit: Maximum number of executions to return (default 100)
        offset: Number of executions to skip (default 0)

    Returns:
        List of stuck queued executions with details
    """
    logger.info(f"Listing stuck queued executions (limit={limit}, offset={offset})")

    executions = await get_stuck_queued_executions_details(limit=limit, offset=offset)

    # Get total count for pagination
    diagnostics = await get_execution_diagnostics()
    total = diagnostics.stuck_queued_1h

    return RunningExecutionsListResponse(executions=executions, total=total)


@router.get(
    "/diagnostics/executions/invalid",
    response_model=RunningExecutionsListResponse,
    summary="List Invalid Executions",
)
async def list_invalid_executions(
    limit: int = 100,
    offset: int = 0,
):
    """
    Get detailed list of executions in invalid states (READ-ONLY).

    Invalid states indicate data corruption and require manual investigation:
    - QUEUED but has startedAt (impossible - can't start while queued)
    - RUNNING but no startedAt (impossible - can't run without starting)

    ⚠️ NO BULK ACTIONS PROVIDED - These need case-by-case investigation.

    Each invalid execution likely has a different root cause (crashes, race conditions,
    DB corruption). Investigate the execution history and logs to determine appropriate
    action (manual cleanup, status fix, or leave as-is if system recovered).

    Args:
        limit: Maximum number of executions to return (default 100)
        offset: Number of executions to skip (default 0)

    Returns:
        List of invalid state executions with details
    """
    logger.info(f"Listing invalid state executions (limit={limit}, offset={offset})")

    executions = await get_invalid_executions_details(limit=limit, offset=offset)

    # Get total count for pagination
    diagnostics = await get_execution_diagnostics()
    total = (
        diagnostics.invalid_queued_with_start
        + diagnostics.invalid_running_without_start
    )

    return RunningExecutionsListResponse(executions=executions, total=total)


@router.post(
    "/diagnostics/executions/requeue",
    response_model=RequeueExecutionResponse,
    summary="Requeue Stuck Execution",
)
async def requeue_single_execution(
    request: StopExecutionRequest,  # Reuse same request model (has execution_id)
    user: AuthUser = Security(requires_admin_user),
):
    """
    Requeue a stuck QUEUED execution (admin only).

    Uses add_graph_execution with existing graph_exec_id to requeue.

    ⚠️ WARNING: Only use for stuck executions. This will re-execute and may cost credits.

    Args:
        request: Contains execution_id to requeue

    Returns:
        Success status and message
    """
    logger.info(f"Admin {user.user_id} requeueing execution {request.execution_id}")

    # Get the execution (validation - must be QUEUED)
    executions = await get_graph_executions(
        graph_exec_id=request.execution_id,
        statuses=[AgentExecutionStatus.QUEUED],
    )

    if not executions:
        raise HTTPException(
            status_code=404,
            detail="Execution not found or not in QUEUED status",
        )

    execution = executions[0]

    # Use add_graph_execution in requeue mode. ``bypass_paywall=True``
    # because admins are recovering stuck executions on behalf of users
    # who may now be on NO_TIER — the original run was already gated.
    try:
        await add_graph_execution(
            graph_id=execution.graph_id,
            user_id=execution.user_id,
            graph_version=execution.graph_version,
            graph_exec_id=request.execution_id,  # Requeue existing execution
            bypass_paywall=True,
            admin_requeue=True,
        )
    except ExecutionNotRequeuedError as e:
        return RequeueExecutionResponse(
            success=False,
            requeued_count=0,
            message=str(e),
        )
    except experts_db.ExpertPrivateTenancyNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail="The expert workspace is still being set up. Try again shortly.",
        ) from e
    except experts_db.ExpertNotFoundError as e:
        raise HTTPException(status_code=404, detail="Expert not found") from e

    return RequeueExecutionResponse(
        success=True,
        requeued_count=1,
        message="Execution requeued successfully",
    )


@router.post(
    "/diagnostics/executions/requeue-bulk",
    response_model=RequeueExecutionResponse,
    summary="Requeue Multiple Stuck Executions",
)
async def requeue_multiple_executions(
    request: StopExecutionsRequest,  # Reuse same request model (has execution_ids)
    user: AuthUser = Security(requires_admin_user),
):
    """
    Requeue multiple stuck QUEUED executions (admin only).

    Uses add_graph_execution with existing graph_exec_id to requeue.

    ⚠️ WARNING: Only use for stuck executions. This will re-execute and may cost credits.

    Args:
        request: Contains list of execution_ids to requeue

    Returns:
        Number of executions requeued and success message
    """
    logger.info(
        f"Admin {user.user_id} requeueing {len(request.execution_ids)} executions"
    )

    # Get executions by ID list (must be QUEUED)
    executions = await get_graph_executions(
        execution_ids=request.execution_ids,
        statuses=[AgentExecutionStatus.QUEUED],
    )

    if not executions:
        return RequeueExecutionResponse(
            success=False,
            requeued_count=0,
            message="No QUEUED executions found to requeue",
        )

    # Requeue all executions in parallel using add_graph_execution.
    # ``bypass_paywall=True``: admin recovery on behalf of users who may
    # be on NO_TIER — original runs were already gated.
    async def requeue_one(exec) -> bool:
        try:
            await add_graph_execution(
                graph_id=exec.graph_id,
                user_id=exec.user_id,
                graph_version=exec.graph_version,
                graph_exec_id=exec.id,  # Requeue existing
                bypass_paywall=True,
                admin_requeue=True,
            )
            return True
        except ExecutionNotRequeuedError as e:
            logger.info(f"Did not requeue {exec.id}: {e}")
            return False
        except Exception as e:
            logger.error(f"Failed to requeue {exec.id}: {e}")
            return False

    results = await asyncio.gather(
        *[requeue_one(exec) for exec in executions], return_exceptions=False
    )

    requeued_count = sum(1 for success in results if success)

    return RequeueExecutionResponse(
        success=requeued_count > 0,
        requeued_count=requeued_count,
        message=f"Requeued {requeued_count} of {len(request.execution_ids)} executions",
    )


@router.post(
    "/diagnostics/executions/stop",
    response_model=StopExecutionResponse,
    summary="Stop Single Execution",
)
async def stop_single_execution(
    request: StopExecutionRequest,
    user: AuthUser = Security(requires_admin_user),
):
    """
    Stop a single execution (admin only).

    Uses robust stop_graph_execution which cascades to children and waits for termination.

    Args:
        request: Contains execution_id to stop

    Returns:
        Success status and message
    """
    logger.info(f"Admin {user.user_id} stopping execution {request.execution_id}")

    # Get the execution to find its owner user_id (required by stop_graph_execution)
    executions = await get_graph_executions(
        graph_exec_id=request.execution_id,
    )

    if not executions:
        raise HTTPException(status_code=404, detail="Execution not found")

    execution = executions[0]

    # Use robust stop_graph_execution (cascades to children, waits for termination)
    await stop_graph_execution(
        user_id=execution.user_id,
        graph_exec_id=request.execution_id,
        wait_timeout=15.0,
        cascade=True,
    )

    return StopExecutionResponse(
        success=True,
        stopped_count=1,
        message="Execution stopped successfully",
    )


@router.post(
    "/diagnostics/executions/stop-bulk",
    response_model=StopExecutionResponse,
    summary="Stop Multiple Executions",
)
async def stop_multiple_executions(
    request: StopExecutionsRequest,
    user: AuthUser = Security(requires_admin_user),
):
    """
    Stop multiple active executions (admin only).

    Uses robust stop_graph_execution which cascades to children and waits for termination.

    Args:
        request: Contains list of execution_ids to stop

    Returns:
        Number of executions stopped and success message
    """

    logger.info(
        f"Admin {user.user_id} stopping {len(request.execution_ids)} executions"
    )

    runs = await get_graph_execution_owners(request.execution_ids)

    if not runs:
        return StopExecutionResponse(
            success=False,
            stopped_count=0,
            message="No executions found",
        )

    stopped: dict[str, bool] = {}

    async def stop_one(exec_id: str, wait_timeout: float) -> None:
        try:
            await stop_graph_execution(
                user_id=runs[exec_id].user_id,
                graph_exec_id=exec_id,
                wait_timeout=wait_timeout,
                cascade=True,
            )
            stopped[exec_id] = True
        except TimeoutError:
            pass  # Its cancel has gone out, so it's listed as still stopping.
        except Exception as e:
            logger.error(f"Failed to stop execution {exec_id}: {e}")
            stopped[exec_id] = False

    running = [
        r for r, run in runs.items() if run.status == AgentExecutionStatus.RUNNING
    ]
    idle = [r for r, run in runs.items() if run.status != AgentExecutionStatus.RUNNING]
    # Any other run ignores its cancel, so only its stop ends it, with no wait;
    # those stops come first, so the deadline can cut off only running runs.
    await gather_bounded(
        (stop_one(r, IDLE_STOP_WAIT_SECONDS) for r in idle), STOP_CONCURRENCY
    )
    try:
        async with asyncio.timeout(STOP_DEADLINE_SECONDS):
            await send_graph_execution_cancels(running)
            await gather_bounded((stop_one(r, 15.0) for r in running), STOP_CONCURRENCY)
    except TimeoutError:
        logger.warning(
            f"Admin {user.user_id}'s bulk stop stopped waiting after "
            f"{STOP_DEADLINE_SECONDS:.0f}s"
        )

    still_stopping = [r for r in runs if r not in stopped]
    stopped_count = sum(stopped.values())
    message = f"Stopped {stopped_count} of {len(request.execution_ids)} executions"
    if still_stopping:
        message += f"; {len(still_stopping)} still stopping"
    return StopExecutionResponse(
        success=stopped_count > 0,
        stopped_count=stopped_count,
        still_stopping=still_stopping,
        message=message,
    )


@router.post(
    "/diagnostics/executions/cleanup-orphaned",
    response_model=StopExecutionResponse,
    summary="Cleanup Orphaned Executions",
)
async def cleanup_orphaned_executions(
    request: StopExecutionsRequest,
    user: AuthUser = Security(requires_admin_user),
):
    """
    Cleanup orphaned executions by directly updating DB status (admin only).
    For executions in DB but not actually running in executor (old/stale records).

    Args:
        request: Contains list of execution_ids to cleanup

    Returns:
        Number of executions cleaned up and success message
    """
    logger.info(
        f"Admin {user.user_id} cleaning up {len(request.execution_ids)} orphaned executions"
    )

    cleaned_count = await cleanup_orphaned_executions_bulk(
        request.execution_ids, user.user_id
    )

    return StopExecutionResponse(
        success=cleaned_count > 0,
        stopped_count=cleaned_count,
        message=f"Cleaned up {cleaned_count} of {len(request.execution_ids)} orphaned executions",
    )


# ============================================================================
# SCHEDULE DIAGNOSTICS ENDPOINTS
# ============================================================================


class SchedulesListResponse(BaseModel):
    """Response model for list of schedules"""

    schedules: List[ScheduleDetail]
    total: int


class OrphanedSchedulesListResponse(BaseModel):
    """Response model for list of orphaned schedules"""

    schedules: List[OrphanedScheduleDetail]
    total: int


class ScheduleCleanupRequest(BaseModel):
    """Request model for cleaning up schedules"""

    schedule_ids: List[str]


class ScheduleCleanupResponse(BaseModel):
    """Response model for schedule cleanup operations"""

    success: bool
    deleted_count: int = 0
    message: str


@router.get(
    "/diagnostics/schedules",
    response_model=ScheduleHealthMetrics,
    summary="Get Schedule Diagnostics",
)
async def get_schedule_diagnostics_endpoint():
    """
    Get comprehensive diagnostic information about schedule health.

    Returns schedule metrics including:
    - Total schedules (user vs system)
    - Orphaned schedules by category
    - Upcoming executions
    """
    logger.info("Getting schedule diagnostics")

    diagnostics = await get_schedule_health_metrics()

    logger.info(
        f"Schedule diagnostics: total={diagnostics.total_schedules}, "
        f"user={diagnostics.user_schedules}, "
        f"orphaned={diagnostics.total_orphaned}"
    )

    return diagnostics


@router.get(
    "/diagnostics/schedules/all",
    response_model=SchedulesListResponse,
    summary="List All User Schedules",
)
async def list_all_schedules(
    limit: int = 100,
    offset: int = 0,
):
    """
    Get detailed list of all user schedules (excludes system monitoring jobs).

    Args:
        limit: Maximum number of schedules to return (default 100)
        offset: Number of schedules to skip (default 0)

    Returns:
        List of schedules with details
    """
    logger.info(f"Listing all schedules (limit={limit}, offset={offset})")

    schedules = await get_all_schedules_details(limit=limit, offset=offset)

    # Get total count
    diagnostics = await get_schedule_health_metrics()
    total = diagnostics.user_schedules

    return SchedulesListResponse(schedules=schedules, total=total)


@router.get(
    "/diagnostics/schedules/orphaned",
    response_model=OrphanedSchedulesListResponse,
    summary="List Orphaned Schedules",
)
async def list_orphaned_schedules():
    """
    Get detailed list of orphaned schedules with orphan reasons.

    Returns:
        List of orphaned schedules categorized by orphan type
    """
    logger.info("Listing orphaned schedules")

    schedules = await get_orphaned_schedules_details()

    return OrphanedSchedulesListResponse(schedules=schedules, total=len(schedules))


@router.post(
    "/diagnostics/schedules/cleanup-orphaned",
    response_model=ScheduleCleanupResponse,
    summary="Cleanup Orphaned Schedules",
)
async def cleanup_orphaned_schedules(
    request: ScheduleCleanupRequest,
    user: AuthUser = Security(requires_admin_user),
):
    """
    Cleanup orphaned schedules by deleting from scheduler (admin only).

    Args:
        request: Contains list of schedule_ids to delete

    Returns:
        Number of schedules deleted and success message
    """
    logger.info(
        f"Admin {user.user_id} cleaning up {len(request.schedule_ids)} orphaned schedules"
    )

    deleted_count = await cleanup_orphaned_schedules_bulk(
        request.schedule_ids, user.user_id
    )

    return ScheduleCleanupResponse(
        success=deleted_count > 0,
        deleted_count=deleted_count,
        message=f"Deleted {deleted_count} of {len(request.schedule_ids)} orphaned schedules",
    )


@router.post(
    "/diagnostics/executions/stop-all-long-running",
    response_model=StopExecutionResponse,
    summary="Stop ALL Long-Running Executions",
)
async def stop_all_long_running_executions_endpoint(
    user: AuthUser = Security(requires_admin_user),
):
    """
    Stop ALL long-running executions (RUNNING >24h) by sending cancel signals (admin only).
    Operates on entire dataset, not limited to pagination.

    Returns:
        Number of executions stopped and success message
    """
    logger.info(f"Admin {user.user_id} stopping ALL long-running executions")

    stopped_count = await stop_all_long_running_executions(user.user_id)

    return StopExecutionResponse(
        success=stopped_count > 0,
        stopped_count=stopped_count,
        message=f"Stopped {stopped_count} long-running executions",
    )


@router.post(
    "/diagnostics/executions/cleanup-all-orphaned",
    response_model=StopExecutionResponse,
    summary="Cleanup ALL Orphaned Executions",
)
async def cleanup_all_orphaned_executions(
    user: AuthUser = Security(requires_admin_user),
):
    """
    Cleanup ALL orphaned executions (>24h old) by directly updating DB status.
    Operates on all executions, not just paginated results.

    Returns:
        Number of executions cleaned up and success message
    """
    logger.info(f"Admin {user.user_id} cleaning up ALL orphaned executions")

    # Fetch all orphaned execution IDs
    execution_ids = await get_all_orphaned_execution_ids()

    if not execution_ids:
        return StopExecutionResponse(
            success=True,
            stopped_count=0,
            message="No orphaned executions to cleanup",
        )

    cleaned_count = await cleanup_orphaned_executions_bulk(execution_ids, user.user_id)

    return StopExecutionResponse(
        success=cleaned_count > 0,
        stopped_count=cleaned_count,
        message=f"Cleaned up {cleaned_count} orphaned executions",
    )


@router.post(
    "/diagnostics/executions/cleanup-all-stuck-queued",
    response_model=StopExecutionResponse,
    summary="Cleanup ALL Stuck Queued Executions",
)
async def cleanup_all_stuck_queued_executions_endpoint(
    user: AuthUser = Security(requires_admin_user),
):
    """
    Cleanup ALL stuck queued executions (QUEUED >1h) by updating DB status (admin only).
    Operates on entire dataset, not limited to pagination.

    Returns:
        Number of executions cleaned up and success message
    """
    logger.info(f"Admin {user.user_id} cleaning up ALL stuck queued executions")

    cleaned_count = await cleanup_all_stuck_queued_executions(user.user_id)

    return StopExecutionResponse(
        success=cleaned_count > 0,
        stopped_count=cleaned_count,
        message=f"Cleaned up {cleaned_count} stuck queued executions",
    )


@router.post(
    "/diagnostics/executions/requeue-all-stuck",
    response_model=RequeueExecutionResponse,
    summary="Requeue ALL Stuck Queued Executions",
)
async def requeue_all_stuck_executions(
    user: AuthUser = Security(requires_admin_user),
):
    """
    Requeue ALL stuck queued executions (QUEUED >1h) by publishing to RabbitMQ.
    Operates on all executions, not just paginated results.

    Uses add_graph_execution with existing graph_exec_id to requeue.

    ⚠️ WARNING: This will re-execute ALL stuck executions and may cost significant credits.

    Returns:
        Number of executions requeued and success message
    """
    logger.info(f"Admin {user.user_id} requeueing ALL stuck queued executions")

    # Fetch all stuck queued execution IDs
    execution_ids = await get_all_stuck_queued_execution_ids()

    if not execution_ids:
        return RequeueExecutionResponse(
            success=True,
            requeued_count=0,
            message="No stuck queued executions to requeue",
        )

    # Get stuck executions by ID list (must be QUEUED)
    executions = await get_graph_executions(
        execution_ids=execution_ids,
        statuses=[AgentExecutionStatus.QUEUED],
    )

    # Requeue all in parallel using add_graph_execution.
    # ``bypass_paywall=True``: admin recovery on behalf of users who may
    # be on NO_TIER — original runs were already gated.
    async def requeue_one(exec) -> bool:
        try:
            await add_graph_execution(
                graph_id=exec.graph_id,
                user_id=exec.user_id,
                graph_version=exec.graph_version,
                graph_exec_id=exec.id,  # Requeue existing
                bypass_paywall=True,
                admin_requeue=True,
            )
            return True
        except ExecutionNotRequeuedError as e:
            logger.info(f"Did not requeue {exec.id}: {e}")
            return False
        except Exception as e:
            logger.error(f"Failed to requeue {exec.id}: {e}")
            return False

    results = await asyncio.gather(
        *[requeue_one(exec) for exec in executions], return_exceptions=False
    )

    requeued_count = sum(1 for success in results if success)

    return RequeueExecutionResponse(
        success=requeued_count > 0,
        requeued_count=requeued_count,
        message=f"Requeued {requeued_count} stuck executions",
    )
