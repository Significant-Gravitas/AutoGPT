from typing import Annotated, Literal, Optional

import autogpt_libs.auth as autogpt_auth_lib
from fastapi import APIRouter, Body, Depends, HTTPException, Query, Security, status
from fastapi.responses import Response

import backend.api.features.library._get_many as get_many
from backend.api.live_auth import live_dependency, requires_live_resource_permission
from backend.data.entitlement import enforce_payment_paywall
from backend.data.onboarding import OnboardingStep, complete_onboarding_step
from backend.util.models import MAX_PAGE, MAX_PAGE_SIZE, GraphVersion

from .. import db as library_db
from .. import model as library_model
from .live import require_live_library_create, require_live_library_delete

router = APIRouter(
    prefix="/agents",
    tags=["library", "private"],
    dependencies=[Security(autogpt_auth_lib.requires_user)],
)


@router.get(
    "",
    summary="List Library Agents",
    response_model=library_model.LibraryAgentResponse,
)
async def list_library_agents(
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = requires_live_resource_permission(
        autogpt_auth_lib.OrgAction.VIEW_RESOURCES,
        autogpt_auth_lib.TeamAction.VIEW_AGENTS,
    ),
    search_term: Optional[str] = Query(
        None, description="Search term to filter agents"
    ),
    sort_by: library_model.LibraryAgentSort = Query(
        library_model.LibraryAgentSort.UPDATED_AT,
        description="Criteria to sort results by",
    ),
    page: int = Query(
        1,
        ge=1,
        le=MAX_PAGE,
        description="Page number to retrieve (must be >= 1)",
    ),
    page_size: int = Query(
        15,
        ge=1,
        le=MAX_PAGE_SIZE,
        description="Number of agents per page (must be >= 1)",
    ),
    folder_id: Optional[str] = Query(
        None,
        description="Filter by folder ID",
    ),
    include_root_only: bool = Query(
        False,
        description="Only return agents without a folder (root-level agents)",
    ),
    is_hidden: Optional[bool] = Query(
        None,
        description=(
            "Filter by hidden status. True = only hidden, "
            "False = only non-hidden, omit = all agents."
        ),
    ),
    company_wide: Annotated[
        bool,
        Query(
            description=(
                "Only return the organization's own agents, which are in none of its "
                "teams, whichever team the request names."
            ),
        ),
    ] = False,
) -> library_model.LibraryAgentResponse:
    """
    Get all agents in the user's library (both created and saved).
    """
    return await library_db.list_library_agents(
        user_id=user_id,
        search_term=search_term,
        sort_by=sort_by,
        page=page,
        page_size=page_size,
        folder_id=folder_id,
        include_root_only=include_root_only,
        is_hidden=is_hidden,
        organization_id=getattr(ctx, "org_id", None),
        team_id_restriction=None if company_wide else ctx.team_id,
        exact_place=company_wide,
    )


@router.get(
    "/favorites",
    summary="List Favorite Library Agents",
)
async def list_favorite_library_agents(
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = requires_live_resource_permission(
        autogpt_auth_lib.OrgAction.VIEW_RESOURCES,
        autogpt_auth_lib.TeamAction.VIEW_AGENTS,
    ),
    search_term: Optional[str] = Query(
        None, description="Search term to filter favorite agents"
    ),
    page: int = Query(
        1,
        ge=1,
        le=MAX_PAGE,
        description="Page number to retrieve (must be >= 1)",
    ),
    page_size: int = Query(
        15,
        ge=1,
        le=MAX_PAGE_SIZE,
        description="Number of agents per page (must be >= 1)",
    ),
) -> library_model.LibraryAgentResponse:
    """
    Get all favorite agents in the user's library.
    """
    return await library_db.list_favorite_library_agents(
        user_id=user_id,
        search_term=search_term,
        page=page,
        page_size=page_size,
        organization_id=ctx.org_id,
        team_id_restriction=ctx.team_id,
    )


@router.get("/batch", summary="Get Library Agents By Ids")
async def get_library_agents_by_ids(
    ids: list[str] = Query(
        ...,
        min_length=1,
        max_length=get_many.MAX_LIBRARY_AGENTS_PER_BATCH,
        description="Library agent IDs; unknown or inaccessible ones are omitted",
    ),
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = requires_live_resource_permission(
        autogpt_auth_lib.OrgAction.VIEW_RESOURCES,
        autogpt_auth_lib.TeamAction.VIEW_AGENTS,
    ),
) -> list[library_model.LibraryAgent]:
    """
    Get several library agents at once, as `GET /agents/{id}` would return each.
    """
    return await get_many.get_library_agents_by_ids(
        ids=ids,
        user_id=user_id,
        organization_id=ctx.org_id,
        team_id_restriction=ctx.team_id,
    )


@router.get("/{library_agent_id}", summary="Get Library Agent")
async def get_library_agent(
    library_agent_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = requires_live_resource_permission(
        autogpt_auth_lib.OrgAction.VIEW_RESOURCES,
        autogpt_auth_lib.TeamAction.VIEW_AGENTS,
    ),
) -> library_model.LibraryAgent:
    return await library_db.get_library_agent(
        id=library_agent_id,
        user_id=user_id,
        organization_id=ctx.org_id,
        team_id_restriction=ctx.team_id,
    )


@router.get("/by-graph/{graph_id}")
async def get_library_agent_by_graph_id(
    graph_id: str,
    version: Optional[GraphVersion] = Query(default=None),
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = requires_live_resource_permission(
        autogpt_auth_lib.OrgAction.VIEW_RESOURCES,
        autogpt_auth_lib.TeamAction.VIEW_AGENTS,
    ),
) -> library_model.LibraryAgent:
    library_agent = await library_db.get_library_agent_by_graph_id(
        user_id,
        graph_id,
        version,
        organization_id=ctx.org_id,
        team_id_restriction=ctx.team_id,
        include_granted=True,
        exact_scope=True,
    )
    if not library_agent:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Library agent for graph #{graph_id} and user #{user_id} not found",
        )
    return library_agent


@router.get(
    "/marketplace/{store_listing_version_id}",
    summary="Get Agent By Store ID",
    tags=["store", "library"],
    response_model=library_model.LibraryAgent | None,
)
async def get_library_agent_by_store_listing_version_id(
    store_listing_version_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = requires_live_resource_permission(
        autogpt_auth_lib.OrgAction.VIEW_RESOURCES,
        autogpt_auth_lib.TeamAction.VIEW_AGENTS,
    ),
) -> library_model.LibraryAgent | None:
    """
    Get Library Agent from Store Listing Version ID.
    """
    return await library_db.get_library_agent_by_store_version_id(
        store_listing_version_id,
        user_id,
        organization_id=ctx.org_id,
        team_id_restriction=ctx.team_id,
    )


@router.post(
    "",
    summary="Add Marketplace Agent",
    status_code=status.HTTP_201_CREATED,
    dependencies=[
        Depends(enforce_payment_paywall),
        live_dependency(require_live_library_create),
    ],
)
async def add_marketplace_agent_to_library(
    store_listing_version_id: str = Body(embed=True),
    source: Literal["onboarding", "marketplace"] = Body(
        default="marketplace", embed=True
    ),
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = Security(
        autogpt_auth_lib.requires_resource_permission(
            autogpt_auth_lib.OrgAction.CREATE_RESOURCES,
            autogpt_auth_lib.TeamAction.CREATE_AGENTS,
        )
    ),
) -> library_model.LibraryAgent:
    """
    Add an agent from the marketplace to the user's library.
    """
    agent = await library_db.add_store_agent_to_library(
        store_listing_version_id=store_listing_version_id,
        user_id=user_id,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
    )
    if source != "onboarding":
        await complete_onboarding_step(user_id, OnboardingStep.MARKETPLACE_ADD_AGENT)
    return agent


@router.patch(
    "/{library_agent_id}",
    summary="Update Library Agent",
    dependencies=[live_dependency(require_live_library_create)],
)
async def update_library_agent(
    library_agent_id: str,
    payload: library_model.LibraryAgentUpdateRequest,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = Security(
        autogpt_auth_lib.requires_resource_permission(
            autogpt_auth_lib.OrgAction.CREATE_RESOURCES,
            autogpt_auth_lib.TeamAction.CREATE_AGENTS,
        )
    ),
) -> library_model.LibraryAgent:
    """
    Update the library agent with the given fields.
    """
    return await library_db.update_library_agent(
        library_agent_id=library_agent_id,
        user_id=user_id,
        auto_update_version=payload.auto_update_version,
        graph_version=payload.graph_version,
        is_favorite=payload.is_favorite,
        is_archived=payload.is_archived,
        is_hidden=payload.is_hidden,
        settings=payload.settings,
        folder_id=payload.folder_id,
        organization_id=ctx.org_id,
        team_id_restriction=ctx.team_id,
    )


@router.delete(
    "/{library_agent_id}",
    summary="Delete Library Agent",
    dependencies=[live_dependency(require_live_library_delete)],
)
async def delete_library_agent(
    library_agent_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = Security(
        autogpt_auth_lib.requires_resource_permission(
            autogpt_auth_lib.OrgAction.CREATE_RESOURCES,
            autogpt_auth_lib.TeamAction.DELETE_AGENTS,
        )
    ),
) -> Response:
    """
    Soft-delete the specified library agent.
    """
    await library_db.delete_library_agent(
        library_agent_id=library_agent_id,
        user_id=user_id,
        organization_id=ctx.org_id,
        team_id_restriction=ctx.team_id,
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.post(
    "/{library_agent_id}/fork",
    summary="Fork Library Agent",
    dependencies=[
        Depends(enforce_payment_paywall),
        live_dependency(require_live_library_create),
    ],
)
async def fork_library_agent(
    library_agent_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = Security(
        autogpt_auth_lib.requires_resource_permission(
            autogpt_auth_lib.OrgAction.CREATE_RESOURCES,
            autogpt_auth_lib.TeamAction.CREATE_AGENTS,
        )
    ),
) -> library_model.LibraryAgent:
    # `library_db.fork_library_agent` activates the forked graph (validates
    # node credentials) after the fork's own DB write. A GraphActivationError
    # raised by that activation propagates to the app-level handler in
    # rest_api.py and becomes a 400. Making the save itself atomic is a
    # follow-up.
    #
    # Stamp the fork with the caller's membership-verified active tenancy.
    return await library_db.fork_library_agent(
        library_agent_id=library_agent_id,
        user_id=user_id,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
    )


# ── Trigger agent endpoints ─────────────────────────────────────────


@router.get(
    "/{library_agent_id}/triggers",
    summary="List Trigger Agents",
)
async def list_trigger_agents(
    library_agent_id: str,
    user_id: str = Security(autogpt_auth_lib.get_user_id),
    ctx: autogpt_auth_lib.RequestContext = requires_live_resource_permission(
        autogpt_auth_lib.OrgAction.VIEW_RESOURCES,
        autogpt_auth_lib.TeamAction.VIEW_AGENTS,
    ),
) -> list[library_model.LibraryAgent]:
    """List trigger agents linked to the given parent agent."""
    return await library_db.list_trigger_agents(
        user_id=user_id,
        library_agent_id=library_agent_id,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
        enforce_scope=True,
    )
