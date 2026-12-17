"""Access resolution for team grants on AgentGraph.

A grant opens a workflow to a team; it never lends the workflow's credentials.
Whoever runs a workflow they don't own uses their own connections, or a team's
or the organization's they may use, whatever credential mode the grant row
stores (SECRT-3068).
"""

from prisma.enums import GrantCapability, GrantPrincipalType
from prisma.models import AgentGraphGrant

from backend.data.db import prisma


class GrantPrincipalNotSupportedError(Exception):
    """A grant row carries a principal type enforcement does not support yet."""


async def resolve_graph_grant(
    user_id: str,
    graph_id: str,
    *,
    capability: GrantCapability,
    graph_version: int | None = None,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> AgentGraphGrant | None:
    grants = await resolve_graph_grants(
        user_id,
        graph_id,
        capability=capability,
        organization_id=organization_id,
        team_id_restriction=team_id_restriction,
    )
    if graph_version is not None:
        grants = [
            grant for grant in grants if grant_covers_version(grant, graph_version)
        ]
    return grants[0] if grants else None


async def resolve_graph_grants(
    user_id: str,
    graph_id: str,
    *,
    capability: GrantCapability,
    organization_id: str | None = None,
    team_id_restriction: str | None = None,
) -> list[AgentGraphGrant]:
    where: dict = {"agentGraphId": graph_id}
    if organization_id is not None:
        where["organizationId"] = organization_id
    if team_id_restriction is not None:
        where["principalId"] = team_id_restriction
    grant_rows = await prisma.agentgraphgrant.find_many(where=where)
    return await _held_by(user_id, grant_rows, capability)


async def team_graph_grants(
    user_id: str,
    organization_id: str,
    team_id: str,
    *,
    capability: GrantCapability,
) -> list[AgentGraphGrant]:
    """The grants opening any workflow to team *team_id* of *organization_id*
    that hold for *user_id*: what `resolve_graph_grants` finds for each of
    them, with that organization and team, for a listing."""
    grant_rows = await prisma.agentgraphgrant.find_many(
        where={
            "organizationId": organization_id,
            "principalType": GrantPrincipalType.TEAM,
            "principalId": team_id,
        }
    )
    return await _held_by(user_id, grant_rows, capability)


async def _held_by(
    user_id: str, grant_rows: list[AgentGraphGrant], capability: GrantCapability
) -> list[AgentGraphGrant]:
    """The rows among *grant_rows* that open their workflow to *user_id* for
    *capability*: to a team they are active in, of an organization they are
    active in, neither only as its billing manager. In the order a read tries
    them: those following the active version first, then pinned versions,
    newest first."""
    if not grant_rows:
        return []

    for row in grant_rows:
        if row.principalType != GrantPrincipalType.TEAM:
            raise GrantPrincipalNotSupportedError(
                f"Grant {row.id} on graph {row.agentGraphId} has unsupported "
                f"principal type {row.principalType}; only TEAM principals are "
                "enforced"
            )

    eligible = [
        row
        for row in grant_rows
        if capability == GrantCapability.VIEW
        or row.capability == GrantCapability.EXECUTE
    ]
    if not eligible:
        return []

    memberships = await prisma.teammember.find_many(
        where={
            "userId": user_id,
            "status": "ACTIVE",
            "teamId": {"in": [row.principalId for row in eligible]},
            "Team": {"is": {"archivedAt": None}},
        },
        include={"Team": True},
    )
    org_memberships = await prisma.orgmember.find_many(
        where={
            "userId": user_id,
            "status": "ACTIVE",
            "orgId": {"in": sorted({row.organizationId for row in eligible})},
            "Org": {"is": {"deletedAt": None}},
        }
    )
    active_org_ids = {
        membership.orgId
        for membership in org_memberships
        if membership.isOwner or membership.isAdmin or not membership.isBillingManager
    }
    active_team_orgs = {
        membership.teamId: membership.Team.orgId
        for membership in memberships
        if membership.Team is not None
        and (membership.isAdmin or not membership.isBillingManager)
    }
    matched = [
        row
        for row in eligible
        if row.organizationId in active_org_ids
        and active_team_orgs.get(row.principalId) == row.organizationId
    ]
    return sorted(
        matched,
        key=lambda row: (
            not row.followLatest,
            -row.agentGraphVersion,
            row.id,
        ),
    )


def grant_covers_version(grant: AgentGraphGrant, version: int) -> bool:
    return grant.followLatest or grant.agentGraphVersion == version
