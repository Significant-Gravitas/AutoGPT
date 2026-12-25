"""Whether a person runs a workflow as one of its owners."""

from prisma.models import LibraryAgent

from backend.data import ownership
from backend.data.graph import GraphModel
from backend.data.personal_scope import canonical_personal_scope


async def runs_as_an_owner(
    graph: GraphModel,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
) -> bool:
    """Whether this version is *user_id*'s to run in the organization and team it is
    asked in: it lives there, and is their own, or their team's or organization's,
    whose role for them runs it and whose library still has the workflow, at whatever
    version: the entry follows the newest one."""
    _, asked_team = await canonical_personal_scope(organization_id, team_id)
    if (graph.organization_id, graph.team_id) != (organization_id, asked_team):
        return False
    if not ownership.is_shared(graph.owner_type):
        return graph.user_id == user_id
    refusal = await ownership.shared_role_refusal(
        user_id, organization_id, asked_team, ownership.SharedAction.RUN
    )
    if refusal is not None:
        return False
    entries = await LibraryAgent.prisma().count(
        where={
            "agentGraphId": graph.id,
            "OR": [{"userId": user_id}, {"userId": None}],
            "organizationId": organization_id,
            "teamId": asked_team,
            "isDeleted": False,
        }
    )
    return entries > 0
