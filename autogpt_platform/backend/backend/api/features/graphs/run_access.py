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
    asked in, without a library entry for exactly this version: an entry follows the
    newest one.

    - It lives in that organization and team.
    - A person's own: it is *user_id*'s.
    - A team's or an organization's: their role there runs it, and the library there
      has the workflow, by the shared entry or one of their own, for any version. An
      archived one counts: archiving hides a workflow, it doesn't take it away.
    """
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
