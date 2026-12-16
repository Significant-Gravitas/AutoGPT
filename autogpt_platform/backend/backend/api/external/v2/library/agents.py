"""V2 External API - Library Agent Endpoints"""

import logging
from typing import Annotated, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, Security
from prisma.enums import APIKeyPermission
from starlette import status

from backend.api.features.library import db as library_db
from backend.api.features.library.model import LibraryAgent as InternalLibraryAgent
from backend.api.features.library.model import LibraryAgentSort
from backend.data import graph as graph_db
from backend.data.tenancy import writable_organization_ids
from backend.executor import utils as execution_utils
from backend.util.exceptions import NotFoundError

from ..errors import ErrorResponse
from ..idempotency import (
    idempotency_key,
    idempotent_run,
    replayed_run,
    request_fingerprint,
)
from ..integrations.helpers import get_credential_requirements
from ..models import (
    AgentGraphRun,
    AgentRunRequest,
    CredentialRequirement,
    LibraryAgent,
    LibraryAgentUpdateRequest,
)
from ..pagination import Page, PageRequest, page_request
from ..rate_limit import enforce, graph_exec_limiter
from ..tenancy import (
    TenantContext,
    in_tenant,
    pinned_scope,
    reaches_or_shared,
    require_paid_resource_permission,
    require_resource_permission,
    within_tenant,
)
from .helpers import assert_can_pay, assert_inputs_match

logger = logging.getLogger(__name__)

agents_router = APIRouter(tags=["library"])


# ============================================================================
# Endpoints
# ============================================================================


@agents_router.get(
    path="/agents",
    summary="List library agents",
    operation_id="listLibraryAgents",
)
async def list_library_agents(
    published: Optional[bool] = Query(
        default=None,
        description="Filter by marketplace publish status",
    ),
    favorite: Optional[bool] = Query(
        default=None,
        description="Filter by `isFavorite` attribute",
    ),
    page: PageRequest = Depends(page_request),
    auth: TenantContext = Security(
        require_resource_permission(APIKeyPermission.READ_LIBRARY)
    ),
) -> Page[LibraryAgent]:
    """List agents in the user's library, oldest first."""
    # Creation order, not the default last-updated: every run bumps an agent's
    # updatedAt, which reshuffled the pages while a client walked them.
    result = await library_db.list_library_agents(
        user_id=auth.user_id,
        sort_by=LibraryAgentSort.CREATED_AT,
        page=page.page,
        page_size=page.limit,
        published=published,
        favorite=favorite,
        organization_id=auth.organization_id,
        team_id_restriction=auth.team_id_restriction,
    )

    return page.paged(
        [LibraryAgent.from_internal(a) for a in within_tenant(result.agents, auth)],
        total_count=result.pagination.total_items,
    )


@agents_router.get(
    path="/agents/{agent_id}",
    summary="Get library agent",
    operation_id="getLibraryAgent",
)
async def get_library_agent(
    agent_id: str,
    auth: TenantContext = Security(
        require_resource_permission(APIKeyPermission.READ_LIBRARY)
    ),
) -> LibraryAgent:
    """Get detailed information about a specific agent in the user's library."""
    return LibraryAgent.from_internal(await _agent_in_tenant(agent_id, auth))


@agents_router.patch(
    path="/agents/{agent_id}",
    summary="Update library agent",
    operation_id="updateLibraryAgent",
)
async def update_library_agent(
    request: LibraryAgentUpdateRequest,
    agent_id: str,
    auth: TenantContext = Security(
        require_resource_permission(APIKeyPermission.WRITE_LIBRARY)
    ),
) -> LibraryAgent:
    """Update properties of a library agent."""
    await _agent_in_tenant(agent_id, auth)
    organization_id, team_id = pinned_scope(auth)
    if request.folder_id:
        in_tenant(
            await library_db.get_folder(
                folder_id=request.folder_id,
                user_id=auth.user_id,
                organization_id=organization_id,
                team_id_restriction=team_id,
            ),
            auth,
            f"Folder #{request.folder_id}",
        )

    # Only this organization's entries may give way to the chosen version.
    organization_ids = (
        await writable_organization_ids(auth.user_id, auth.organization_id)
        if request.graph_version is not None
        else None
    )
    updated = await library_db.update_library_agent(
        library_agent_id=agent_id,
        user_id=auth.user_id,
        auto_update_version=request.auto_update_version,
        graph_version=request.graph_version,
        is_favorite=request.is_favorite,
        is_archived=request.is_archived,
        folder_id=request.folder_id,
        organization_id=organization_id,
        team_id_restriction=team_id,
        organization_ids=organization_ids,
    )
    return LibraryAgent.from_internal(updated)


@agents_router.delete(
    path="/agents/{agent_id}",
    summary="Delete library agent",
    operation_id="deleteLibraryAgent",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_library_agent(
    agent_id: str,
    auth: TenantContext = Security(
        require_resource_permission(APIKeyPermission.WRITE_LIBRARY)
    ),
) -> None:
    """Remove an agent from the user's library."""
    await _agent_in_tenant(agent_id, auth)
    organization_id, team_id = pinned_scope(auth)
    await library_db.delete_library_agent(
        library_agent_id=agent_id,
        user_id=auth.user_id,
        organization_id=organization_id,
        team_id_restriction=team_id,
    )


@agents_router.post(
    path="/agents/{agent_id}/fork",
    summary="Fork library agent",
    operation_id="forkLibraryAgent",
    status_code=status.HTTP_201_CREATED,
)
async def fork_library_agent(
    agent_id: str,
    auth: TenantContext = Security(
        require_paid_resource_permission(APIKeyPermission.WRITE_LIBRARY)
    ),
) -> LibraryAgent:
    """Fork (clone) a library agent.

    Creates a deep copy of the agent's underlying graph and all its nodes,
    assigning new IDs. The cloned graph is added to the user's library as
    an independent agent that can be modified without affecting the original.
    """
    await _fork_source_in_tenant(agent_id, auth)

    forked = await library_db.fork_library_agent(
        library_agent_id=agent_id,
        user_id=auth.user_id,
        organization_id=auth.organization_id,
        team_id=auth.team_id,
    )
    return LibraryAgent.from_internal(forked)


@agents_router.post(
    path="/agents/{agent_id}/runs",
    summary="Execute library agent",
    operation_id="executeLibraryAgent",
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        status.HTTP_402_PAYMENT_REQUIRED: {
            "model": ErrorResponse,
            "description": "No active plan, or a credit balance of zero",
        },
        status.HTTP_409_CONFLICT: {
            "model": ErrorResponse,
            "description": "The `Idempotency-Key`'s run has not been recorded yet",
        },
        status.HTTP_422_UNPROCESSABLE_CONTENT: {
            "model": ErrorResponse,
            "description": "Invalid inputs, or an `Idempotency-Key` already used "
            "for a different request",
        },
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": ErrorResponse,
            "description": "The `Idempotency-Key` cannot be checked right now",
        },
    },
)
async def execute_agent(
    response: Response,
    request: AgentRunRequest,
    agent_id: str,
    idempotency: Annotated[Optional[str], Depends(idempotency_key)] = None,
    auth: TenantContext = Security(
        require_paid_resource_permission(APIKeyPermission.RUN_AGENT)
    ),
) -> AgentGraphRun:
    """
    Execute an agent from the library.

    Send an `Idempotency-Key` to make a retry safe: a second request carrying the
    same key returns the run the first one started rather than starting another.
    Reusing a key for a different agent or body is a 422.

    **Rate limit:** 60 requests per minute per user.
    """
    await enforce(graph_exec_limiter, auth.user_id, response)

    fingerprint = request_fingerprint(
        agent_id=agent_id, request=request.model_dump(mode="json")
    )
    async with idempotent_run(idempotency, auth, fingerprint) as claim:
        if claim.existing_run_id:
            return await replayed_run(claim, auth)

        await assert_can_pay(auth)

        library_agent = await _agent_in_tenant(agent_id, auth)
        assert_inputs_match(library_agent.input_schema, request.inputs)

        result = await execution_utils.add_graph_execution(
            graph_id=library_agent.graph_id,
            user_id=auth.user_id,
            inputs=request.inputs,
            graph_version=library_agent.graph_version,
            graph_credentials_inputs=request.credentials_inputs,
            organization_id=auth.organization_id,
            team_id=auth.team_id,
        )
        await claim.record(result.id)
        return AgentGraphRun.from_internal(result)


@agents_router.get(
    path="/agents/{agent_id}/credentials",
    summary="Get library agent credential requirements",
    operation_id="getCredentialRequirementsForLibraryAgent",
)
async def list_agent_credential_requirements(
    agent_id: str,
    page: PageRequest = Depends(page_request),
    auth: TenantContext = Security(
        require_resource_permission(APIKeyPermission.READ_INTEGRATIONS)
    ),
) -> Page[CredentialRequirement]:
    """List credential requirements and matching user credentials for a library agent."""
    library_agent = await _agent_in_tenant(agent_id, auth)

    graph = await graph_db.get_graph(
        graph_id=library_agent.graph_id,
        version=library_agent.graph_version,
        user_id=auth.user_id,
        include_subgraphs=True,
        organization_id=auth.organization_id,
        team_id=auth.team_id_restriction,
    )
    if not graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Graph for agent #{agent_id} not found",
        )

    return await get_credential_requirements(
        graph.credentials_input_schema, auth.user_id, page
    )


async def _fork_source_in_tenant(
    agent_id: str, auth: TenantContext
) -> InternalLibraryAgent:
    """The library agent a fork copies, or 404: one the credentials reach
    (`_agent_in_tenant`), or, for a key pinned to a team, one of its
    organization's whose workflow is shared with that team
    (`reaches_or_shared`)."""
    if auth.team_id_restriction is None:
        return await _agent_in_tenant(agent_id, auth)
    entry = await _library_entry_or_none(agent_id, auth, auth.organization_id, None)
    if entry is not None and await reaches_or_shared(
        auth, entry.organization_id, entry.team_id, entry.graph_id, entry.graph_version
    ):
        return entry
    raise NotFoundError(f"{_entry_label(agent_id)} not found")


async def _agent_in_tenant(agent_id: str, auth: TenantContext) -> InternalLibraryAgent:
    """The library agent, or 404 if the credentials cannot reach it: checked
    before reading, running or changing one."""
    organization_id, team_id = pinned_scope(auth)
    return in_tenant(
        await _library_entry_or_none(agent_id, auth, organization_id, team_id),
        auth,
        _entry_label(agent_id),
    )


async def _library_entry_or_none(
    agent_id: str,
    auth: TenantContext,
    organization_id: Optional[str],
    team_id: Optional[str],
) -> Optional[InternalLibraryAgent]:
    """The library agent, or None: one that doesn't exist answers as one out
    of the credentials' reach does, so the answer doesn't say which."""
    try:
        return await library_db.get_library_agent(
            id=agent_id,
            user_id=auth.user_id,
            organization_id=organization_id,
            team_id_restriction=team_id,
        )
    except NotFoundError:
        return None


def _entry_label(agent_id: str) -> str:
    return f"Library entry #{agent_id}"
