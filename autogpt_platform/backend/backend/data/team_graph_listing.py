"""The workflows a request held to one team reads, listed.

`get_graph` with a ``team_id`` opens the team's own workflows, then the ones
in the user's library there that were submitted to the marketplace, then the
ones shared with the team (`backend.data.grants`). A listing for such a
request holds the same set, each workflow once and at the version that read
opens, so what it lists opens by id and what opens by id is listed and
counted. The database orders, counts and pages the set over ids and versions;
only a page's workflows are read whole.
"""

from prisma.enums import GrantCapability
from prisma.models import AgentGraph
from pydantic import BaseModel

from backend.data.db import query_raw_with_schema
from backend.data.grants import team_graph_grants
from backend.data.graph import SUBMITTED_TO_MARKETPLACE, GraphMeta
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
    shared = await _shared(user_id, organization_id, team_id)
    rows = await query_raw_with_schema(
        _PAGE_QUERY,
        organization_id,
        team_id,
        user_id,
        [status.value for status in SUBMITTED_TO_MARKETPLACE],
        [graph_id for graph_id, _ in shared],
        [version for _, version in shared],
        page_size,
        (page - 1) * page_size,
        model=_PageRow,
    )
    total = rows[0].total if rows else 0
    listed = [(row.id, row.version) for row in rows if row.id and row.version]
    graphs = await _graphs(listed)
    return [
        GraphMeta.from_db(graphs[key]) for key in listed if key in graphs
    ], Pagination(
        total_items=total,
        total_pages=(total + page_size - 1) // page_size,
        current_page=page,
        page_size=page_size,
    )


class _PageRow(BaseModel):
    total: int
    id: str | None
    version: int | None


# $1 organization, $2 team, $3 user, $4 the submitted statuses, $5/$6 the
# workflows shared with the team and the version each opens at, $7 limit,
# $8 offset. Each path as `get_graph` reads it, in its order: the team's own
# active versions, then the newest version of each in the user's library there
# that was submitted (not the user's own from another organization), then the
# shared ones. The first path to open a workflow decides its version.
_PAGE_QUERY = """
WITH own AS (
    SELECT g."id", g."version"
      FROM {schema_prefix}"AgentGraph" g
     WHERE g."organizationId" = $1 AND g."teamId" = $2 AND g."isActive"
),
in_library AS (
    SELECT DISTINCT ON (la."agentGraphId")
           la."agentGraphId" AS "id", la."agentGraphVersion" AS "version",
           g."userId" AS "ownerId", g."organizationId" AS "ownerOrganizationId"
      FROM {schema_prefix}"LibraryAgent" la
      JOIN {schema_prefix}"AgentGraph" g
        ON g."id" = la."agentGraphId" AND g."version" = la."agentGraphVersion"
     WHERE la."userId" = $3 AND NOT la."isDeleted"
       AND la."organizationId" = $1 AND la."teamId" = $2
       AND EXISTS (
           SELECT 1 FROM {schema_prefix}"StoreListingVersion" s
            WHERE s."agentGraphId" = la."agentGraphId"
              AND s."agentGraphVersion" = la."agentGraphVersion"
              AND s."submissionStatus"::text = ANY($4::text[]))
     ORDER BY la."agentGraphId", la."agentGraphVersion" DESC
),
opened AS (
    SELECT DISTINCT ON (c."id") c."id", c."version"
      FROM (
          SELECT "id", "version", 0 AS "path" FROM own
          UNION ALL
          SELECT "id", "version", 1 FROM in_library
           WHERE "ownerId" IS DISTINCT FROM $3
              OR "ownerOrganizationId" IS NULL
              OR "ownerOrganizationId" = $1
          UNION ALL
          SELECT "id", "version", 2
            FROM unnest($5::text[], $6::int[]) AS s("id", "version")
      ) c
     ORDER BY c."id", c."path", c."version" DESC
)
SELECT (SELECT COUNT(*) FROM opened)::int AS "total", p."id", p."version"
  FROM (SELECT 1) AS one
  LEFT JOIN LATERAL (
      SELECT "id", "version" FROM opened
       ORDER BY "version" DESC, "id"
       LIMIT $7 OFFSET $8
  ) p ON TRUE
"""


async def _shared(
    user_id: str, organization_id: str, team_id: str
) -> list[tuple[str, int]]:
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
    opened: dict[str, int] = {}
    for grant in grants:
        graph = (
            active.get(grant.agentGraphId)
            if grant.followLatest
            else exact.get((grant.agentGraphId, grant.agentGraphVersion))
        )
        # As `get_graph`: a grant opens its workflow only in its own
        # organization, so not one that has since moved to another.
        if graph is not None and graph.organizationId == grant.organizationId:
            opened.setdefault(grant.agentGraphId, graph.version)
    return list(opened.items())


async def _graphs(keys: list[tuple[str, int]]) -> dict[tuple[str, int], AgentGraph]:
    """The workflow versions of one page, whole."""
    if not keys:
        return {}
    graphs = await AgentGraph.prisma().find_many(
        where={
            "OR": [{"id": graph_id, "version": version} for graph_id, version in keys]
        }
    )
    return {(graph.id, graph.version): graph for graph in graphs}
