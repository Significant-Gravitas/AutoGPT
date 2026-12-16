"""The workflows a request held to one team reads, listed.

`get_graph` with a ``team_id`` opens the team's own workflows, then the ones
in the user's library there that were submitted to the marketplace, then the
ones shared with the team (`backend.data.grants`). A listing for such a
request holds the same set, each workflow once and at the version that read
opens, so what it lists opens by id and what opens by id is listed and
counted.
"""

from typing import cast

from prisma.enums import GrantCapability
from prisma.models import AgentGraph, LibraryAgent
from prisma.types import AgentGraphWhereInput

from backend.data.grants import team_graph_grants
from backend.data.graph import GraphMeta, graph_in_library_filter
from backend.data.tenancy import get_user_team_ids, visibility_filter
from backend.util.models import Pagination


async def list_team_graphs_paginated(
    user_id: str,
    organization_id: str,
    team_id: str,
    page: int = 1,
    page_size: int = 25,
) -> tuple[list[GraphMeta], Pagination]:
    """The workflows *user_id* reads held to team *team_id*: the team's own
    active ones, those in the user's library there that were submitted to the
    marketplace, and those shared with the team. One row each, newest version
    first, paged and counted together."""
    team_ids = await get_user_team_ids(user_id, organization_id)
    opened: dict[str, AgentGraph] = {}
    for graph in [
        *await _own(user_id, organization_id, team_ids, team_id),
        *await _in_library(user_id, organization_id, team_ids, team_id),
        *await _shared(user_id, organization_id, team_id),
    ]:
        # The first path that opens a workflow decides its version, as in
        # `get_graph`.
        opened.setdefault(graph.id, graph)
    listed = sorted(opened.values(), key=lambda graph: (-graph.version, graph.id))
    offset = (page - 1) * page_size
    return [
        GraphMeta.from_db(graph) for graph in listed[offset : offset + page_size]
    ], Pagination(
        total_items=len(listed),
        total_pages=(len(listed) + page_size - 1) // page_size,
        current_page=page,
        page_size=page_size,
    )


async def _own(
    user_id: str, organization_id: str, team_ids: list[str], team_id: str
) -> list[AgentGraph]:
    """The team's active workflows, as `list_graphs_paginated` lists them."""
    where = cast(
        AgentGraphWhereInput,
        visibility_filter(
            user_id, organization_id, team_ids, team_id_restriction=team_id
        ),
    )
    where["isActive"] = True
    return await AgentGraph.prisma().find_many(where=where, order={"version": "desc"})


async def _in_library(
    user_id: str, organization_id: str, team_ids: list[str], team_id: str
) -> list[AgentGraph]:
    """The workflows `get_graph` opens through the user's library in the team:
    each at its newest version there, but none of the user's own from another
    organization."""
    entries = await LibraryAgent.prisma().find_many(
        where=graph_in_library_filter(
            user_id,
            None,
            None,
            organization_id=organization_id,
            team_ids=team_ids,
            team_id_restriction=team_id,
        ),
        include={"AgentGraph": True},
        order={"agentGraphVersion": "desc"},
    )
    newest: dict[str, AgentGraph] = {}
    for entry in entries:
        if entry.AgentGraph is not None:
            newest.setdefault(entry.agentGraphId, entry.AgentGraph)
    return [
        graph
        for graph in newest.values()
        if graph.userId != user_id or graph.organizationId in (organization_id, None)
    ]


async def _shared(user_id: str, organization_id: str, team_id: str) -> list[AgentGraph]:
    """The workflows shared with the team, each at the version `get_graph`
    opens: the active one for a grant that follows it, the granted one
    otherwise, trying the grants in the order it does."""
    grants = await team_graph_grants(
        user_id, organization_id, team_id, capability=GrantCapability.VIEW
    )
    active: dict[str, AgentGraph] = {}
    if following := sorted({g.agentGraphId for g in grants if g.followLatest}):
        for graph in await AgentGraph.prisma().find_many(
            where={"id": {"in": following}, "isActive": True},
            order={"version": "desc"},
        ):
            active.setdefault(graph.id, graph)
    exact: dict[tuple[str, int], AgentGraph] = {}
    if pinned := [g for g in grants if not g.followLatest]:
        for graph in await AgentGraph.prisma().find_many(
            where={
                "OR": [
                    {"id": g.agentGraphId, "version": g.agentGraphVersion}
                    for g in pinned
                ]
            }
        ):
            exact[(graph.id, graph.version)] = graph
    opened: dict[str, AgentGraph] = {}
    for grant in grants:
        graph = (
            active.get(grant.agentGraphId)
            if grant.followLatest
            else exact.get((grant.agentGraphId, grant.agentGraphVersion))
        )
        # As `get_graph`: a grant opens its workflow only in its own
        # organization, so not one that has since moved to another.
        if graph is not None and graph.organizationId == grant.organizationId:
            opened.setdefault(grant.agentGraphId, graph)
    return list(opened.values())
