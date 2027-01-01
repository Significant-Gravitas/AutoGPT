"""Why a schedule can't run a workflow that was shared with its team: it is no longer
shared, or the team can only view it now. And who can give it back, as far as everybody
in the organization may know that: the schedule's whole team reads it."""

from prisma.enums import GrantCapability, OwnerType, TeamJoinPolicy
from prisma.models import AgentGraph, LibraryAgent, Team

from backend.data.grants import resolve_graph_grants
from backend.data.graph import rights_without_a_share
from backend.data.org_people import named_people
from backend.data.schedule_versions import ScheduledWorkflow
from backend.notifications.alert_causes import EndedShare


async def ended_share(workflow: ScheduledWorkflow) -> EndedShare | None:
    """None where something else keeps the schedule from running: its maker or its team
    has it some other way, or had it from the Marketplace."""
    user_id, org_id, team_id = (
        workflow.user_id,
        workflow.organization_id,
        workflow.team_id,
    )
    if org_id is None or team_id is None:
        return None
    graph = await AgentGraph.prisma().find_first(
        where={"id": workflow.graph_id, "organizationId": org_id},
        order={"version": "desc"},
    )
    team = await Team.prisma().find_first(where={"id": team_id, "orgId": org_id})
    if graph is None or team is None or graph.teamId == team_id:
        return None
    rights = await rights_without_a_share(
        user_id,
        workflow.graph_id,
        workflow.graph_version,
        organization_id=org_id,
        team_id_restriction=team_id,
    )
    shares = await resolve_graph_grants(
        user_id,
        workflow.graph_id,
        capability=GrantCapability.VIEW,
        organization_id=org_id,
        team_id_restriction=team_id,
    )
    if rights.may_run or any(
        share.capability == GrantCapability.EXECUTE for share in shares
    ):
        return None
    if not shares and await _was_taken_out_of_the_library(workflow):
        return None
    return EndedShare(
        problem="only_to_view" if shares else "not_shared",
        team=team.name,
        from_team=await _open_team_owning(graph, org_id),
        from_person=await _member_owning(graph, org_id),
    )


async def _open_team_owning(graph: AgentGraph, org_id: str) -> str | None:
    """A private team stays unknown to those it shares with."""
    if graph.ownerType != OwnerType.TEAM or graph.teamId is None:
        return None
    team = await Team.prisma().find_first(
        where={
            "id": graph.teamId,
            "orgId": org_id,
            "archivedAt": None,
            "joinPolicy": TeamJoinPolicy.OPEN,
        }
    )
    return team.name if team else None


async def _member_owning(graph: AgentGraph, org_id: str) -> str | None:
    if graph.ownerType != OwnerType.USER or graph.userId is None:
        return None
    owner = (await named_people({graph.userId}, org_id)).get(graph.userId)
    return owner.name if owner and owner.is_member else None


async def _was_taken_out_of_the_library(workflow: ScheduledWorkflow) -> bool:
    """Whether its maker had it in their Library there and deleted it, as somebody does
    with one from the Marketplace."""
    entries = await LibraryAgent.prisma().find_many(
        where={
            "userId": workflow.user_id,
            "agentGraphId": workflow.graph_id,
            "organizationId": workflow.organization_id,
            "teamId": workflow.team_id,
        }
    )
    return bool(entries) and all(entry.isDeleted for entry in entries)
