"""
V2 External API - Graphs Endpoints

Provides endpoints for managing agent graphs (CRUD operations).
"""

import asyncio
import logging
from typing import Optional
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Security
from prisma.enums import APIKeyPermission
from starlette import status

from backend.api.features.library import db as library_db
from backend.api.features.library import model as library_model
from backend.api.features.store import db as store_db
from backend.data import graph as graph_db
from backend.data import ownership, team_graph_listing
from backend.data.tenancy import writable_organization_ids
from backend.integrations.webhooks.graph_lifecycle_hooks import (
    before_graph_activate,
    clear_unowned_auto_credentials,
    on_graph_deactivate,
)
from backend.util.exceptions import NotAuthorizedError, NotFoundError
from backend.util.models import GraphVersion

from .integrations.helpers import get_credential_requirements
from .models import (
    BlockInfo,
    CredentialRequirement,
    Graph,
    GraphCreateRequest,
    GraphMeta,
    GraphSetActiveVersionRequest,
    GraphSettings,
    LibraryAgent,
    MarketplaceAgentDetails,
)
from .pagination import Page, PageRequest, page_request
from .tenancy import (
    TenantContext,
    in_tenant,
    owned_by_caller,
    pinned_scope,
    require_paid_permission,
    require_permission,
    within_tenant,
)

logger = logging.getLogger(__name__)

graphs_router = APIRouter(tags=["graphs"])


@graphs_router.get(
    path="",
    summary="List graphs",
    operation_id="listGraphs",
)
async def list_graphs(
    page: PageRequest = Depends(page_request),
    auth: TenantContext = Security(require_permission(APIKeyPermission.READ_GRAPH)),
) -> Page[GraphMeta]:
    """List all graphs owned by the authenticated user."""
    if auth.team_id_restriction is not None:
        # What the key opens by id (`_graph_version_in_tenant`): its team's
        # workflows, and those in the team's library or shared with the team.
        graphs, pagination_info = await team_graph_listing.list_team_graphs_paginated(
            user_id=auth.user_id,
            organization_id=auth.organization_id,
            team_id=auth.team_id_restriction,
            page=page.page,
            page_size=page.limit,
        )
        return page.paged(
            [GraphMeta.from_internal(g) for g in graphs],
            total_count=pagination_info.total_items,
        )
    graphs, pagination_info = await graph_db.list_graphs_paginated(
        user_id=auth.user_id,
        page=page.page,
        page_size=page.limit,
        filter_by="active",
        organization_id=auth.organization_id,
    )
    return page.paged(
        [GraphMeta.from_internal(g) for g in within_tenant(graphs, auth)],
        total_count=pagination_info.total_items,
    )


@graphs_router.get(
    path="/{graph_id}",
    summary="Get graph details",
    operation_id="getGraphDetails",
)
async def get_graph(
    graph_id: str,
    version: Optional[GraphVersion] = Query(
        default=None,
        description="Specific version to retrieve (default: active version)",
    ),
    auth: TenantContext = Security(require_permission(APIKeyPermission.READ_GRAPH)),
) -> Graph:
    """
    Get detailed information about a specific graph.

    Returns the active version by default. Pass `version` to retrieve
    a specific version instead.
    """
    graph = await _graph_version_in_tenant(graph_id, version, auth)
    if not graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Graph #{graph_id} not found.",
        )
    return Graph.from_internal(await _shared_if_not_owner(graph, auth.user_id))


@graphs_router.post(
    path="",
    summary="Create graph",
    operation_id="createGraph",
    status_code=status.HTTP_201_CREATED,
)
async def create_graph(
    create_graph: GraphCreateRequest,
    auth: TenantContext = Security(
        require_paid_permission(APIKeyPermission.WRITE_GRAPH)
    ),
) -> Graph:
    """Create a new agent graph."""
    from backend.api.features.library import db as library_db

    internal_graph = create_graph.to_internal(id=str(uuid4()), version=1)

    graph = graph_db.make_graph_model(internal_graph, auth.user_id)
    graph.reassign_ids(user_id=auth.user_id, reassign_graph_id=True)
    graph.validate_graph(for_run=False)
    # Before the writes: a graph that fails activation must not be saved, and
    # the credential edits activation makes must be.
    if graph.is_active:
        graph = await before_graph_activate(
            graph,
            user_id=auth.user_id,
            organization_id=auth.organization_id,
            made_from={},
        )
    else:
        await clear_unowned_auto_credentials(
            graph,
            auth.user_id,
            organization_id=auth.organization_id,
            made_from={},
        )

    saved = await graph_db.create_graph(
        graph,
        user_id=auth.user_id,
        organization_id=auth.organization_id,
        team_id=auth.team_id,
    )
    await library_db.create_library_agent(
        graph,
        user_id=auth.user_id,
        organization_id=auth.organization_id,
        team_id=auth.team_id,
    )

    return Graph.from_internal(graph.owned_as(saved))


@graphs_router.put(
    path="/{graph_id}",
    summary="Update graph by creating a new version",
    operation_id="updateGraphCreateVersion",
)
async def update_graph(
    graph_id: str,
    update_graph: GraphCreateRequest,
    auth: TenantContext = Security(
        require_paid_permission(APIKeyPermission.WRITE_GRAPH)
    ),
) -> Graph:
    """
    Update a graph by creating a new version.

    This does not modify existing versions; it creates a new version
    with the provided graph definition.
    """
    from backend.api.features.library import db as library_db

    existing_versions = await graph_db.get_graph_all_versions(
        graph_id,
        user_id=auth.user_id,
        organization_id=auth.organization_id,
        team_id=auth.team_id_restriction,
    )
    if not existing_versions:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND, detail=f"Graph #{graph_id} not found"
        )

    # Versions share the graph's id but not its owner: a colleague's append
    # would land under their own user id.
    latest_version = await _changeable_by_caller(
        max(existing_versions, key=lambda g: g.version), auth, f"Graph #{graph_id}"
    )
    organization_ids = await _writable_organizations(graph_id, auth)

    internal_graph = update_graph.to_internal(
        id=graph_id, version=latest_version.version + 1
    )

    current_active_version = next((v for v in existing_versions if v.is_active), None)
    graph = graph_db.make_graph_model(internal_graph, auth.user_id)
    made_from = graph.reassign_ids(user_id=auth.user_id, reassign_graph_id=False)
    graph.validate_graph(for_run=False)
    # Before the write, for the same reason as in create_graph.
    if graph.is_active:
        graph = await before_graph_activate(
            graph,
            user_id=auth.user_id,
            organization_id=auth.organization_id,
            made_from=made_from,
        )
    else:
        await clear_unowned_auto_credentials(
            graph,
            auth.user_id,
            organization_id=auth.organization_id,
            made_from=made_from,
        )

    new_graph_version = await graph_db.create_graph(
        graph,
        user_id=auth.user_id,
        organization_id=auth.organization_id,
        team_id=auth.team_id,
    )

    if new_graph_version.is_active:
        # A library entry is matched by its exact org and team scope.
        await library_db.update_agent_version_in_library(
            auth.user_id,
            new_graph_version.id,
            new_graph_version.version,
            organization_id=auth.organization_id,
            team_id=new_graph_version.team_id,
            organization_ids=organization_ids,
        )
        await graph_db.set_graph_active_version(
            graph_id=graph_id, version=new_graph_version.version, user_id=auth.user_id
        )
        if current_active_version:
            await on_graph_deactivate(current_active_version, user_id=auth.user_id)
        await _move_webhook_presets(new_graph_version, auth, organization_ids)

    new_graph_version_with_subgraphs = await graph_db.get_graph(
        graph_id,
        new_graph_version.version,
        user_id=auth.user_id,
        include_subgraphs=True,
        organization_id=auth.organization_id,
        team_id=auth.team_id_restriction,
    )
    assert new_graph_version_with_subgraphs
    return Graph.from_internal(new_graph_version_with_subgraphs)


# NOTE: we don't expose graph deletion in the UI, so this is commented for now
# @graphs_router.delete(
#     path="/{graph_id}",
#     summary="Delete graph permanently",
#     status_code=status.HTTP_204_NO_CONTENT,
# )
# async def delete_graph(
#     graph_id: str,
#     auth: TenantContext = Security(
#         require_permission(APIKeyPermission.WRITE_GRAPH)
#     ),
# ) -> None:
#     """
#     Permanently delete a graph and all its versions.

#     This action cannot be undone. All associated executions will remain
#     but will reference a deleted graph.
#     """
#     if active_version := await graph_db.get_graph(
#         graph_id=graph_id, version=None, user_id=auth.user_id
#     ):
#         await on_graph_deactivate(active_version, user_id=auth.user_id)

#     # FIXME: maybe only expose delete for library agents?
#     deleted_count = await graph_db.delete_graph(graph_id, user_id=auth.user_id)
#     if deleted_count == 0:
#         raise HTTPException(
#             status_code=status.HTTP_404_NOT_FOUND, detail=f"Graph {graph_id} not found"
#         )


@graphs_router.get(
    path="/{graph_id}/versions",
    summary="List graph versions",
    operation_id="listGraphVersions",
)
async def list_graph_versions(
    graph_id: str,
    page: PageRequest = Depends(page_request),
    auth: TenantContext = Security(require_permission(APIKeyPermission.READ_GRAPH)),
) -> Page[Graph]:
    """Get all versions of a specific graph."""
    # Paged in the query: each version's sub-graphs cost their own round trips.
    total_count, graphs = await asyncio.gather(
        graph_db.count_graph_versions(
            graph_id,
            user_id=auth.user_id,
            organization_id=auth.organization_id,
            team_id=auth.team_id_restriction,
        ),
        graph_db.get_graph_all_versions(
            graph_id,
            user_id=auth.user_id,
            organization_id=auth.organization_id,
            team_id=auth.team_id_restriction,
            include_subgraphs=True,
            limit=page.limit,
            offset=(page.page - 1) * page.limit,
        ),
    )
    if not total_count:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Graph #{graph_id} not found.",
        )
    stripped_sub_graphs: dict[int, graph_db.BaseGraph] = {}
    return page.paged(
        [
            Graph.from_internal(
                await _shared_if_not_owner(g, auth.user_id, stripped_sub_graphs)
            )
            for g in graphs
        ],
        total_count,
    )


@graphs_router.put(
    path="/{graph_id}/versions/active",
    summary="Set active graph version",
    operation_id="updateGraphSetActiveVersion",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def set_active_version(
    graph_id: str,
    request_body: GraphSetActiveVersionRequest,
    auth: TenantContext = Security(
        require_paid_permission(APIKeyPermission.WRITE_GRAPH)
    ),
) -> None:
    """
    Set which version of a graph is the active version.

    The active version is the one used when executing the graph
    and what is shown to users in the UI.
    """
    from backend.api.features.library import db as library_db

    new_active_version = request_body.active_graph_version
    new_active_graph = await graph_db.get_graph(
        graph_id,
        new_active_version,
        user_id=auth.user_id,
        organization_id=auth.organization_id,
        team_id=auth.team_id_restriction,
    )
    if not new_active_graph:
        raise HTTPException(
            status.HTTP_404_NOT_FOUND,
            f"Graph #{graph_id} v{new_active_version} not found",
        )
    await _changeable_by_caller(new_active_graph, auth, f"Graph #{graph_id}")
    organization_ids = await _writable_organizations(graph_id, auth)

    # Not `get_graph(version=None)`, which falls back to the newest version, a
    # draft, when none is active.
    versions = await graph_db.get_graph_all_versions(
        graph_id,
        user_id=auth.user_id,
        organization_id=auth.organization_id,
        team_id=auth.team_id_restriction,
    )
    current_active_graph = next((v for v in versions if v.is_active), None)

    new_active_graph = await before_graph_activate(
        new_active_graph,
        user_id=auth.user_id,
        organization_id=new_active_graph.organization_id,
        made_from={},
    )
    # Before the flag flips, as in update_graph: this can refuse (409), and
    # would leave the graph active on a version its library entry isn't on.
    # before_graph_activate wrote nothing outside the graph object, so a
    # refusal here leaves nothing to undo.
    await library_db.update_agent_version_in_library(
        auth.user_id,
        new_active_graph.id,
        new_active_graph.version,
        organization_id=auth.organization_id,
        team_id=new_active_graph.team_id,
        organization_ids=organization_ids,
    )
    await graph_db.set_graph_active_version(
        graph_id=graph_id,
        version=new_active_version,
        user_id=auth.user_id,
    )

    if current_active_graph and current_active_graph.version != new_active_version:
        await on_graph_deactivate(current_active_graph, user_id=auth.user_id)

    await _move_webhook_presets(new_active_graph, auth, organization_ids)


@graphs_router.patch(
    path="/{graph_id}/settings",
    summary="Update graph settings",
    operation_id="updateGraphSettings",
)
async def update_graph_settings(
    graph_id: str,
    settings: GraphSettings,
    auth: TenantContext = Security(require_permission(APIKeyPermission.WRITE_GRAPH)),
) -> GraphSettings:
    """Update settings for a graph."""
    from backend.api.features.library import db as library_db

    library_agent = await _library_agent_in_tenant(
        graph_id, auth, f"Workflow #{graph_id}"
    )
    saved = await library_db.save_graph_settings(
        library_agent.id, auth.user_id, settings.to_internal()
    )

    return GraphSettings(human_in_the_loop_safe_mode=saved.human_in_the_loop_safe_mode)


@graphs_router.get(
    path="/{graph_id}/library-agent",
    summary="Get library agent for graph",
    operation_id="getLibraryAgentForGraph",
)
async def get_library_agent_by_graph(
    graph_id: str,
    auth: TenantContext = Security(require_permission(APIKeyPermission.READ_LIBRARY)),
) -> LibraryAgent:
    """Get the library agent associated with a specific graph."""
    agent = await _library_agent_in_tenant(
        graph_id, auth, f"Library entry for workflow #{graph_id}"
    )
    return LibraryAgent.from_internal(agent)


@graphs_router.get(
    path="/{graph_id}/blocks",
    summary="List blocks used in a graph",
    operation_id="listBlocksInGraph",
)
async def list_graph_blocks(
    graph_id: str,
    page: PageRequest = Depends(page_request),
    auth: TenantContext = Security(require_permission(APIKeyPermission.READ_GRAPH)),
) -> Page[BlockInfo]:
    """List the unique blocks used by a graph."""
    from backend.blocks import get_block

    graph = await _graph_version_in_tenant(graph_id, None, auth)
    if not graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Graph #{graph_id} not found.",
        )

    seen_block_ids: set[str] = set()
    blocks: list[BlockInfo] = []

    for node in graph.nodes:
        if node.block_id in seen_block_ids:
            continue
        seen_block_ids.add(node.block_id)

        block = get_block(node.block_id)
        if block and not block.disabled:
            blocks.append(BlockInfo.from_internal(block))

    return page.slice(blocks)


@graphs_router.get(
    path="/{graph_id}/credentials",
    summary="Get graph credentials",
    operation_id="getCredentialRequirementsForGraph",
)
async def list_graph_credential_requirements(
    graph_id: str,
    page: PageRequest = Depends(page_request),
    auth: TenantContext = Security(
        require_permission(APIKeyPermission.READ_INTEGRATIONS)
    ),
) -> Page[CredentialRequirement]:
    """List credential requirements for a graph and matching user credentials."""
    graph = await _graph_version_in_tenant(graph_id, None, auth)
    if not graph:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Graph #{graph_id} not found"
        )

    return await get_credential_requirements(
        graph.credentials_input_schema, auth.user_id, auth.organization_id, page
    )


@graphs_router.get(
    path="/{graph_id}/marketplace-listing",
    summary="Get marketplace listing for graph",
    operation_id="getMarketplaceListingForGraph",
)
async def get_marketplace_listing_for_graph(
    graph_id: str,
    auth: TenantContext = Security(require_permission(APIKeyPermission.READ_STORE)),
) -> MarketplaceAgentDetails:
    """Get the marketplace listing for a given graph, if one exists."""
    try:
        agent = await store_db.get_store_agent_by_graph_id(graph_id)
    except NotFoundError:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No marketplace listing found for graph #{graph_id}",
        )
    return MarketplaceAgentDetails.from_internal(agent)


async def _move_webhook_presets(
    new_graph: graph_db.GraphModel,
    auth: TenantContext,
    organization_ids: frozenset[str | None],
) -> None:
    """Keep the user's webhook presets firing the active version, if the
    credential may start runs.

    A preset's webhook runs the version it is pinned to, with the credentials
    stored on the preset, so moving it decides what the next delivery runs:
    a start, which `WRITE_GRAPH` doesn't grant. Without `RUN_AGENT` the presets
    stay on the version they run now. Only presets in *organization_ids* move.
    A preset the migration skips is only logged: unlike the internal route's,
    this response has no field for it.
    """
    if APIKeyPermission.RUN_AGENT not in auth.scopes:
        logger.info(
            f"Not moving graph #{new_graph.id}'s webhook presets to "
            f"v{new_graph.version}: the credential lacks RUN_AGENT"
        )
        return
    await library_db.migrate_webhook_presets_to_new_version(
        user_id=auth.user_id, new_graph=new_graph, organization_ids=organization_ids
    )


async def _writable_organizations(
    graph_id: str, auth: TenantContext
) -> frozenset[str | None]:
    """The organizations a version saved or activated here may change rows in,
    once every version of the graph is checked to be the caller's, within them.

    The version becomes the graph's active one and moves the library entry and
    webhook presets that follow it; on a graph that reaches another
    organization it would change what that organization runs.
    """
    organization_ids = await writable_organization_ids(
        auth.user_id, auth.organization_id
    )
    await graph_db.assert_graph_within(graph_id, auth.user_id, organization_ids)
    return organization_ids


async def _graph_version_in_tenant(
    graph_id: str, version: Optional[int], auth: TenantContext
) -> Optional[graph_db.GraphModel]:
    """`version`, or else the active one, with its sub-graphs.

    A key pinned to a team finds what the web app shows with that team
    selected: the team's graphs, the graphs in the team's library and those
    shared with the team.
    """
    if version is None:
        version = await graph_db.get_active_graph_version(
            graph_id,
            auth.user_id,
            organization_id=auth.organization_id,
            team_id=auth.team_id_restriction,
        )
    return await graph_db.get_graph(
        graph_id,
        version,
        user_id=auth.user_id,
        include_subgraphs=True,
        organization_id=auth.organization_id,
        team_id=auth.team_id_restriction,
    )


async def _library_agent_in_tenant(
    graph_id: str, auth: TenantContext, what: str
) -> library_model.LibraryAgent:
    """The graph's library entry, or 404 if the credential can't reach it; for
    a key pinned to a team, its team's (the user may have one elsewhere too)."""
    organization_id, team_id = pinned_scope(auth)
    return in_tenant(
        await library_db.get_library_agent_by_graph_id(
            graph_id=graph_id,
            user_id=auth.user_id,
            organization_id=organization_id,
            team_id_restriction=team_id,
        ),
        auth,
        what,
    )


async def _changeable_by_caller(
    graph: graph_db.GraphModel, auth: TenantContext, what: str
) -> graph_db.GraphModel:
    """Return the graph if the caller may change it: it's theirs, or it's its
    team's or organization's and their role there allows editing it, as in
    the app. A colleague's own graph is refused (`owned_by_caller`)."""
    if not ownership.is_shared(graph.owner_type):
        return owned_by_caller(graph, auth, what)
    refusal = await ownership.shared_role_refusal(
        auth.user_id,
        graph.organization_id,
        graph.team_id,
        ownership.SharedAction.EDIT,
    )
    if refusal is not None:
        raise NotAuthorizedError(refusal)
    return graph


async def _shared_if_not_owner(
    graph: graph_db.GraphModel,
    user_id: str,
    stripped_sub_graphs: dict[int, graph_db.BaseGraph] | None = None,
) -> graph_db.GraphModel:
    """As the internal graph routes answer: anyone but the owner gets the copy
    without the owner's ids, credentials and secrets. A team's or
    organization's graph reads whole to its members there. A list of versions
    passes them all one *stripped_sub_graphs*, so a sub-graph they share is
    stripped once."""
    if await graph_db.reads_as_owner(
        user_id, graph.owner_type, graph.user_id, graph.organization_id, graph.team_id
    ):
        return graph
    return graph.shared_copy(stripped_sub_graphs, keep_picked_files=True)
