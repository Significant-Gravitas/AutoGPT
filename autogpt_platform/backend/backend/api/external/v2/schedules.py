"""
V2 External API - Schedules Endpoints

Provides endpoints for managing execution schedules.
"""

import logging
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Security
from prisma.enums import APIKeyPermission
from starlette import status

from backend.api.features.experts import experts_db
from backend.api.features.schedule_visibility import visible_graph_schedules
from backend.data import graph as graph_db
from backend.data.tenancy import get_user_team_ids
from backend.data.user import get_user_by_id
from backend.executor.scheduler import GraphExecutionJobInfo
from backend.util.clients import get_scheduler_client
from backend.util.exceptions import NotAuthorizedError, NotFoundError
from backend.util.timezone_utils import get_user_timezone_or_utc

from .library.helpers import assert_inputs_match
from .models import AgentRunSchedule, AgentRunScheduleCreateRequest
from .pagination import Page, PageRequest, page_request
from .tenancy import (
    TenantContext,
    require_paid_resource_permission,
    require_resource_permission,
    within_tenant,
)

logger = logging.getLogger(__name__)

schedules_router = APIRouter(tags=["schedules"])


# ============================================================================
# Endpoints
# ============================================================================


@schedules_router.get(
    path="",
    summary="List run schedules",
    operation_id="listGraphRunSchedules",
)
async def list_all_schedules(
    graph_id: Optional[str] = Query(default=None, description="Filter by graph ID"),
    page: PageRequest = Depends(page_request),
    auth: TenantContext = Security(
        require_resource_permission(APIKeyPermission.READ_SCHEDULE)
    ),
) -> Page[AgentRunSchedule]:
    """List schedules for the authenticated user.

    A paused schedule is listed with no `next_run_time`.
    """
    schedules = await _visible_schedules(auth, graph_id=graph_id)
    return page.slice([AgentRunSchedule.from_internal(s) for s in schedules])


@schedules_router.delete(
    path="/{schedule_id}",
    summary="Delete run schedule",
    operation_id="deleteGraphRunSchedule",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_schedule(
    schedule_id: str,
    auth: TenantContext = Security(
        require_resource_permission(APIKeyPermission.WRITE_SCHEDULE)
    ),
) -> None:
    """Delete an execution schedule."""
    # The scheduler deletes by user id alone, so the org is checked here: a
    # schedule the key's org cannot see must not be deletable through it.
    await _assert_schedule_in_tenant(schedule_id, auth)

    try:
        await get_scheduler_client().delete_schedule(
            schedule_id=schedule_id,
            user_id=auth.user_id,
        )
    except (NotFoundError, NotAuthorizedError):
        # Another account's schedule, though the key may see it listed, gets
        # the same 404 as a missing one, as on the internal routes.
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Schedule #{schedule_id} not found",
        )


@schedules_router.post(
    path="",
    summary="Create run schedule",
    operation_id="createGraphRunSchedule",
    status_code=status.HTTP_201_CREATED,
)
async def create_schedule(
    request: AgentRunScheduleCreateRequest,
    auth: TenantContext = Security(
        require_paid_resource_permission(
            APIKeyPermission.WRITE_SCHEDULE, APIKeyPermission.RUN_AGENT
        )
    ),
) -> AgentRunSchedule:
    """Create a new execution schedule for a graph."""
    graph_id = request.graph_id
    version = request.graph_version
    if version is None:
        version = await graph_db.get_active_graph_version(
            graph_id,
            auth.user_id,
            organization_id=auth.organization_id,
            team_id=auth.team_id_restriction,
        )
    graph = await graph_db.get_graph(
        graph_id=graph_id,
        version=version,
        user_id=auth.user_id,
        organization_id=auth.organization_id,
        team_id=auth.team_id_restriction,
    )
    if not graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Graph #{graph_id} v{request.graph_version} not found.",
        )
    assert_inputs_match(graph.input_schema, request.inputs)

    # Determine timezone
    if request.timezone:
        user_timezone = request.timezone
    else:
        user = await get_user_by_id(auth.user_id)
        user_timezone = get_user_timezone_or_utc(user.timezone if user else None)

    result = await get_scheduler_client().add_execution_schedule(
        user_id=auth.user_id,
        graph_id=graph_id,
        graph_version=graph.version,
        name=request.name,
        cron=request.cron,
        input_data=request.inputs,
        input_credentials=request.credentials_inputs,
        user_timezone=user_timezone,
        organization_id=auth.organization_id,
        team_id=auth.team_id,
        # As on the internal route: a graph one hired expert installed runs as
        # that expert's, under its budget and pause.
        expert_id=await experts_db.resolve_expert_for_graph(auth.user_id, graph_id),
    )

    return AgentRunSchedule.from_internal(result)


async def _visible_schedules(
    auth: TenantContext, graph_id: Optional[str] = None
) -> list[GraphExecutionJobInfo]:
    """The schedules the internal routes show: paused ones included, except
    those an archived expert's removal paused, which only a re-hire may touch.

    Of those, only the ones the credential reaches (`within_tenant`): the
    scheduler keeps a schedule the caller owns even when it belongs to another
    org, and the org's home schedules beside a team's, so the rule is applied
    here rather than trusted there.
    """
    schedules = await get_scheduler_client().get_graph_execution_schedules(
        user_id=auth.user_id,
        graph_id=graph_id,
        organization_id=auth.organization_id,
        team_ids=await _reached_team_ids(auth),
        include_paused=True,
    )
    return within_tenant(await visible_graph_schedules(schedules, auth.user_id), auth)


async def _assert_schedule_in_tenant(schedule_id: str, auth: TenantContext) -> None:
    """404 for a schedule the credentials cannot reach: one `_visible_schedules`
    would not list.

    The scheduler deletes by user id alone, so this is the delete's guard.
    """
    schedule = await get_scheduler_client().get_graph_execution_schedule(
        schedule_id=schedule_id,
        user_id=auth.user_id,
        organization_id=auth.organization_id,
        team_ids=await _reached_team_ids(auth),
    )
    visible = (
        await visible_graph_schedules([schedule], auth.user_id) if schedule else []
    )
    if not within_tenant(visible, auth):
        raise NotFoundError(f"Schedule #{schedule_id} not found")


async def _reached_team_ids(auth: TenantContext) -> list[str]:
    """The teams whose schedules the scheduler returns for the credential: the
    one it is pinned to, or each of its owner's in the organization."""
    if auth.team_id_restriction is not None:
        return [auth.team_id_restriction]
    return await get_user_team_ids(auth.user_id, auth.organization_id)
