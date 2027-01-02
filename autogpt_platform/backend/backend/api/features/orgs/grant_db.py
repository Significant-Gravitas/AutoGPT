"""Database operations for agent-graph grants (share-with-team)."""

import logging

from prisma.enums import GrantCapability, GrantCredentialMode, GrantPrincipalType
from prisma.types import AgentGraphGrantWhereUniqueInput

from backend.data.db import prisma, transaction
from backend.data.tenancy import agent_graph_attachment_mutation_barrier
from backend.util.exceptions import NotFoundError

from . import share_log
from .grant_access import require_may_see_shares, require_may_share
from .grant_model import GrantListResponse, GrantResponse, ReceivedGrantResponse
from .received_grants import describe_received

logger = logging.getLogger(__name__)

OWNER_CREDENTIALS_REFUSED = (
    "A shared workflow can't run on your connections. Teammates run it with "
    "their own, or with ones their team or organization lets them use."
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
    await require_may_share(
        graph,
        org_id,
        created_by_user_id,
        sharer_is_org_admin,
        "share it",
        sharing=True,
    )

    share: AgentGraphGrantWhereUniqueInput = {
        "agentGraphId_principalType_principalId": {
            "agentGraphId": graph_id,
            "principalType": GrantPrincipalType.TEAM,
            "principalId": principal_id,
        }
    }
    async with transaction() as tx:
        before = await tx.agentgraphgrant.find_unique(where=share)
        grant = await tx.agentgraphgrant.upsert(
            where=share,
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
        await share_log.record(
            tx,
            "GRAPH_SHARE_CHANGED" if before else "GRAPH_SHARED_WITH_TEAM",
            created_by_user_id,
            before=before,
            after=grant,
        )
    logger.info(
        f"Grant upserted: graph {graph_id} v{graph.version} -> team "
        f"{principal_id} ({capability}, follow_latest={follow_latest})"
    )
    first = await share_log.first_versions([grant])
    return GrantResponse.from_db(grant, first_version=first.get(grant.id))


async def list_grants_for_graph(
    org_id: str,
    graph_id: str,
    *,
    requested_by_user_id: str,
    requester_is_org_admin: bool,
) -> GrantListResponse:
    """List grants on a graph within this org, with whether the requester may
    share it and, when joining its team would let them, that team."""
    graph = await prisma.agentgraph.find_first(
        where={"id": graph_id, "organizationId": org_id},
        order={"version": "desc"},
    )
    if graph is None:
        raise NotFoundError(f"Workflow #{graph_id} not found")
    may_share, cannot_share_reason, team_to_join = await require_may_see_shares(
        graph, org_id, requested_by_user_id, requester_is_org_admin
    )
    grants = await prisma.agentgraphgrant.find_many(
        where={"agentGraphId": graph_id, "organizationId": org_id},
        order={"createdAt": "asc"},
    )
    first = await share_log.first_versions(grants)
    return GrantListResponse(
        grants=[
            GrantResponse.from_db(g, first_version=first.get(g.id)) for g in grants
        ],
        may_share=may_share,
        cannot_share_reason=cannot_share_reason,
        team_to_join=team_to_join,
    )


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
    team_ids = [membership.teamId for membership in memberships]
    if not team_ids:
        return []

    grants = await prisma.agentgraphgrant.find_many(
        where={
            "organizationId": org_id,
            "principalType": GrantPrincipalType.TEAM,
            "principalId": {"in": team_ids},
        },
        order={"createdAt": "desc"},
    )
    return await describe_received(grants, user_id, org_id)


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
        await require_may_share(
            graph,
            org_id,
            revoked_by_user_id,
            revoker_is_org_admin,
            "stop sharing it",
            sharing=False,
        )

    async with transaction() as tx:
        deleted = await tx.agentgraphgrant.delete_many(
            where={
                "id": grant_id,
                "agentGraphId": graph_id,
                "organizationId": org_id,
            }
        )
        if deleted != 1:
            raise NotFoundError(f"Grant #{grant_id} not found")
        await share_log.record(
            tx, "GRAPH_SHARE_REMOVED", revoked_by_user_id, before=grant
        )
    logger.info(f"Grant {grant_id} on graph {graph_id} revoked")
