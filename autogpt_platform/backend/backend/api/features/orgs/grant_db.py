"""Database operations for agent-graph grants (share-with-team)."""

import logging

from prisma.enums import (
    GrantCapability,
    GrantCredentialMode,
    GrantPrincipalType,
    OwnerType,
)
from prisma.models import AgentGraph

from backend.data import ownership
from backend.data.db import prisma
from backend.data.tenancy import agent_graph_attachment_mutation_barrier
from backend.util.exceptions import NotAuthorizedError, NotFoundError

from .grant_model import GrantResponse, ReceivedGrantResponse

logger = logging.getLogger(__name__)

OWNER_CREDENTIALS_REFUSED = (
    "A shared workflow can't run on your connections. Teammates run it with "
    "their own, or with ones their team or organization lets them use."
)

# Who may share a workflow, by who owns it; {action} is what was refused.
_WHO_MAY_SHARE = {
    OwnerType.TEAM: (
        "Only an admin of the team this workflow belongs to, or an organization "
        "owner or admin, can {action}"
    ),
    OwnerType.ORG: "Only an organization owner or admin can {action}",
}
_OWNER_MAY_SHARE = (
    "Only the workflow's owner, or an organization owner or admin, can {action}"
)


async def upsert_grant(
    org_id: str,
    graph_id: str,
    *,
    principal_type: str,
    principal_id: str,
    graph_version: int | None,
    capability: str,
    credential_mode: str,
    follow_latest: bool,
    created_by_user_id: str,
    sharer_is_org_admin: bool,
) -> GrantResponse:
    """Create or update the grant for (graph, principal), pinning a version.

    Re-sharing updates the existing row's pin and capability rather than
    stacking a second grant, and stores it as CONSUMER: a teammate runs a shared
    workflow on their own connections, never its owner's (SECRT-3068). Raises
    ``ValueError`` for unsupported principals, capabilities or credential modes
    (route maps to 400) and ``NotFoundError`` when the graph/team isn't in this
    org.
    """
    async with agent_graph_attachment_mutation_barrier(graph_id):
        return await _upsert_grant_locked(
            org_id,
            graph_id,
            principal_type=principal_type,
            principal_id=principal_id,
            graph_version=graph_version,
            capability=capability,
            credential_mode=credential_mode,
            follow_latest=follow_latest,
            created_by_user_id=created_by_user_id,
            sharer_is_org_admin=sharer_is_org_admin,
        )


async def _upsert_grant_locked(
    org_id: str,
    graph_id: str,
    *,
    principal_type: str,
    principal_id: str,
    graph_version: int | None,
    capability: str,
    credential_mode: str,
    follow_latest: bool,
    created_by_user_id: str,
    sharer_is_org_admin: bool,
) -> GrantResponse:
    if principal_type != GrantPrincipalType.TEAM:
        raise ValueError(
            "Only TEAM principals are supported; USER/PERSONA grants are not "
            "enabled yet"
        )
    if capability not in (GrantCapability.VIEW, GrantCapability.EXECUTE):
        raise ValueError(f"Unknown capability '{capability}'")
    if credential_mode == GrantCredentialMode.OWNER:
        raise ValueError(OWNER_CREDENTIALS_REFUSED)
    if credential_mode != GrantCredentialMode.CONSUMER:
        raise ValueError(f"Unknown credential mode '{credential_mode}'")

    team = await prisma.team.find_first(
        where={"id": principal_id, "orgId": org_id, "archivedAt": None}
    )
    if team is None:
        raise NotFoundError(f"Team #{principal_id} not found in this organization")

    graph_where: dict = {"id": graph_id, "organizationId": org_id}
    if graph_version is not None:
        graph_where["version"] = graph_version
    else:
        graph_where["isActive"] = True
    graph = await prisma.agentgraph.find_first(
        where=graph_where,
        order={"version": "desc"},
    )
    if graph is None:
        raise NotFoundError(
            f"Workflow #{graph_id}"
            + (f" v{graph_version}" if graph_version is not None else "")
            + " not found in this organization"
        )
    await _require_may_share(
        graph, org_id, created_by_user_id, sharer_is_org_admin, "share it"
    )

    grant = await prisma.agentgraphgrant.upsert(
        where={
            "agentGraphId_principalType_principalId": {
                "agentGraphId": graph_id,
                "principalType": GrantPrincipalType.TEAM,
                "principalId": principal_id,
            }
        },
        data={
            "create": {
                "agentGraphId": graph_id,
                "agentGraphVersion": graph.version,
                "followLatest": follow_latest,
                "principalType": GrantPrincipalType.TEAM,
                "principalId": principal_id,
                "capability": GrantCapability(capability),
                "credentialMode": GrantCredentialMode.CONSUMER,
                "organizationId": org_id,
                "createdByUserId": created_by_user_id,
            },
            "update": {
                "agentGraphVersion": graph.version,
                "followLatest": follow_latest,
                "capability": GrantCapability(capability),
                "credentialMode": GrantCredentialMode.CONSUMER,
                "createdByUserId": created_by_user_id,
            },
        },
    )
    logger.info(
        f"Grant upserted: graph {graph_id} v{graph.version} -> team "
        f"{principal_id} ({capability}, follow_latest={follow_latest})"
    )
    return GrantResponse.from_db(grant)


async def list_grants_for_graph(
    org_id: str,
    graph_id: str,
    *,
    requested_by_user_id: str,
    requester_is_org_admin: bool,
) -> list[GrantResponse]:
    """List grants on a graph within this org."""
    graph = await prisma.agentgraph.find_first(
        where={"id": graph_id, "organizationId": org_id},
        order={"version": "desc"},
    )
    if graph is None:
        raise NotFoundError(f"Workflow #{graph_id} not found")
    await _require_may_share(
        graph,
        org_id,
        requested_by_user_id,
        requester_is_org_admin,
        "see who it's shared with",
    )
    grants = await prisma.agentgraphgrant.find_many(
        where={"agentGraphId": graph_id, "organizationId": org_id},
        order={"createdAt": "asc"},
    )
    return [GrantResponse.from_db(g) for g in grants]


async def list_received_grants(
    org_id: str, user_id: str
) -> list[ReceivedGrantResponse]:
    """List grants shared with any team the user is an ACTIVE member of."""
    memberships = await prisma.teammember.find_many(
        where={
            "userId": user_id,
            "status": "ACTIVE",
            "Team": {"is": {"orgId": org_id, "archivedAt": None}},
        }
    )
    team_ids = [
        membership.teamId
        for membership in memberships
        if membership.isAdmin or not membership.isBillingManager
    ]
    if not team_ids:
        return []

    grants = await prisma.agentgraphgrant.find_many(
        where={
            "organizationId": org_id,
            "principalType": GrantPrincipalType.TEAM,
            "principalId": {"in": team_ids},
        },
        include={"AgentGraph": True},
        order={"createdAt": "desc"},
    )
    return [ReceivedGrantResponse.from_db(g) for g in grants]


async def revoke_grant(
    org_id: str,
    graph_id: str,
    grant_id: str,
    *,
    revoked_by_user_id: str,
    revoker_is_org_admin: bool,
) -> None:
    """Delete a grant. Raises ``NotFoundError`` if it isn't on this org+graph."""
    async with agent_graph_attachment_mutation_barrier(graph_id):
        await _revoke_grant_locked(
            org_id,
            graph_id,
            grant_id,
            revoked_by_user_id=revoked_by_user_id,
            revoker_is_org_admin=revoker_is_org_admin,
        )


async def _revoke_grant_locked(
    org_id: str,
    graph_id: str,
    grant_id: str,
    *,
    revoked_by_user_id: str,
    revoker_is_org_admin: bool,
) -> None:
    grant = await prisma.agentgraphgrant.find_first(
        where={"id": grant_id, "agentGraphId": graph_id, "organizationId": org_id}
    )
    if grant is None:
        raise NotFoundError(f"Grant #{grant_id} not found")

    graph = await prisma.agentgraph.find_first(
        where={"id": graph_id, "organizationId": org_id},
        order={"version": "desc"},
    )
    if graph is not None:
        await _require_may_share(
            graph, org_id, revoked_by_user_id, revoker_is_org_admin, "stop sharing it"
        )

    deleted = await prisma.agentgraphgrant.delete_many(
        where={
            "id": grant_id,
            "agentGraphId": graph_id,
            "organizationId": org_id,
        }
    )
    if deleted != 1:
        raise NotFoundError(f"Grant #{grant_id} not found")
    logger.info(f"Grant {grant_id} on graph {graph_id} revoked")


async def _require_may_share(
    graph: AgentGraph, org_id: str, user_id: str, is_org_admin: bool, action: str
) -> None:
    """Refuse *action* on *graph*'s shares unless *user_id* owns it, is an
    owner or admin of the organization, or is an admin of the team that owns
    it. The team role is their live membership, read as deleting the workflow
    reads it (`ownership.shared_role_refusal`), under the route's organization
    lock, which every membership change takes too.

    Raises:
        NotAuthorizedError: they may not; the message says who may.
    """
    if is_org_admin or graph.userId == user_id:
        return
    if graph.ownerType == OwnerType.TEAM and (
        await ownership.shared_role_refusal(
            user_id, org_id, graph.teamId, ownership.SharedAction.SHARE
        )
        is None
    ):
        return
    who_may = _WHO_MAY_SHARE.get(graph.ownerType, _OWNER_MAY_SHARE)
    raise NotAuthorizedError(who_may.format(action=action))
