"""What the list of workflows shared with one's teams says of each: what opens,
who shared it, the team it comes from and whether it starts by itself."""

import asyncio

from autogpt_libs.auth.permissions import team_access
from prisma.enums import OwnerType, TeamJoinPolicy
from prisma.models import AgentGraph, AgentGraphGrant, AgentNode, OrgMember, Team

from backend.blocks import get_webhook_block_ids
from backend.data.org_people import person_names

from .grant_model import ReceivedGrantResponse


async def describe_received(
    grants: list[AgentGraphGrant], reader_id: str, org_id: str
) -> list[ReceivedGrantResponse]:
    """*grants*, each with its ``AgentGraph``, as *reader_id* reads them."""
    if not grants:
        return []
    opened = await _opened_versions(grants, org_id)
    names, teams, starting = await asyncio.gather(
        person_names({grant.createdByUserId for grant in grants}, org_id),
        _teams_seen(list(opened.values()), reader_id, org_id),
        _start_by_themselves(list(opened.values())),
    )
    described: list[ReceivedGrantResponse] = []
    for grant in grants:
        graph = opened.get(grant.id)
        team = teams.get(_owning_team(graph) or "")
        described.append(
            ReceivedGrantResponse.of(
                grant,
                graph,
                shared_by=names.get(grant.createdByUserId),
                from_team_id=team.id if team else None,
                from_team_name=team.name if team else None,
                has_external_trigger=(
                    graph is not None and (graph.id, graph.version) in starting
                ),
            )
        )
    return described


async def _opened_versions(
    grants: list[AgentGraphGrant], org_id: str
) -> dict[str, AgentGraph]:
    """The version each grant opens, by the grant's id (`graph.get_graph`): the
    active one for a grant that follows it, the one it was shared at otherwise."""
    following = sorted({g.agentGraphId for g in grants if g.followLatest})
    active = (
        {
            graph.id: graph
            for graph in await AgentGraph.prisma().find_many(
                where={
                    "id": {"in": following},
                    "organizationId": org_id,
                    "isActive": True,
                }
            )
        }
        if following
        else {}
    )
    return {
        grant.id: graph
        for grant in grants
        if (
            graph := (active.get(grant.agentGraphId) if grant.followLatest else None)
            or grant.AgentGraph
        )
    }


def _owning_team(graph: AgentGraph | None) -> str | None:
    """The team that owns *graph*; none for a person's, whatever team it is in."""
    if graph is None or graph.ownerType != OwnerType.TEAM:
        return None
    return graph.teamId


async def _teams_seen(
    graphs: list[AgentGraph], reader_id: str, org_id: str
) -> dict[str, Team]:
    """The teams that own *graphs*, of those *reader_id* may see at all: a
    private team stays unknown to the teams it shares with."""
    team_ids = sorted({id for graph in graphs if (id := _owning_team(graph))})
    if not team_ids:
        return {}
    teams, member = await asyncio.gather(
        Team.prisma().find_many(
            where={"id": {"in": team_ids}, "orgId": org_id},
            include={"Members": {"where": {"userId": reader_id, "status": "ACTIVE"}}},
        ),
        OrgMember.prisma().find_first(
            where={"orgId": org_id, "userId": reader_id, "status": "ACTIVE"},
            include={"Org": True},
        ),
    )
    if member is None or member.Org is None:
        return {}
    return {
        team.id: team
        for team in teams
        if team_access(
            is_org_owner=member.isOwner,
            is_org_admin=member.isAdmin,
            org_is_personal=member.Org.isPersonal,
            team_is_live=team.archivedAt is None,
            team_is_open=team.joinPolicy == TeamJoinPolicy.OPEN,
            is_active_team_member=bool(team.Members),
        )
        is not None
    }


async def _start_by_themselves(graphs: list[AgentGraph]) -> set[tuple[str, int]]:
    """Which of *graphs* have a trigger, by id and version
    (`GraphModel.has_external_trigger`)."""
    nodes = await AgentNode.prisma().find_many(
        where={
            "agentBlockId": {"in": list(get_webhook_block_ids())},
            "OR": [
                {"agentGraphId": id, "agentGraphVersion": version}
                for id, version in sorted({(g.id, g.version) for g in graphs})
            ],
        }
    )
    return {(node.agentGraphId, node.agentGraphVersion) for node in nodes}
