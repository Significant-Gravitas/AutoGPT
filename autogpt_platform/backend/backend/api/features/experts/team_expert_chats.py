"""A member's chat with an expert their team owns.

The chat is the member's, private to them, and sits in the expert's organization
and team. Whether they may still work with the expert is asked when the chat is
made and for each of its turns, never remembered: `team_expert_at_work_where` is
the rule, as for the expert's connections.
"""

from prisma.models import Expert as ExpertRow

from backend.api.features.experts.experts_db import (
    WORKFLOW_INCLUDE,
    autopilot_mode_of,
    to_model,
)
from backend.api.features.experts.models import CheckedExpert, Expert
from backend.api.features.orgs.rollout import team_expert_chats_enabled
from backend.copilot.autopilot_mode import AutopilotMode
from backend.data.db import prisma
from backend.data.expert_access import team_expert_at_work_where
from backend.util.exceptions import ExpertNotFoundError


async def check_team_expert(user_id: str, expert_id: str) -> CheckedExpert:
    """The team's expert, for a turn of *user_id*'s with it, and its place, which
    is the chat's.

    Raises:
        ExpertNotFoundError: no team owns it, it's archived, or *user_id* isn't
            in its live team.
    """
    row = await _expert_at_work(user_id, expert_id)
    if row is None or row.organizationId is None or row.teamId is None:
        raise ExpertNotFoundError(expert_id)
    return CheckedExpert(
        expert=to_model(row), organization_id=row.organizationId, team_id=row.teamId
    )


async def team_experts_to_answer(
    user_id: str, organization_id: str, expert_ids: set[str]
) -> list[Expert]:
    """Those of *expert_ids*, experts of the organization's teams, whose chats *user_id*
    can go on with now: their next message in one would get a turn."""
    if not expert_ids or not await team_expert_chats_enabled(user_id):
        return []
    rows = await prisma.expert.find_many(
        where={
            **team_expert_at_work_where(user_id),
            "id": {"in": sorted(expert_ids)},
            "organizationId": organization_id,
        }
    )
    return [to_model(row) for row in rows]


async def team_expert_with_workflows(user_id: str, expert_id: str) -> Expert | None:
    """The team's expert with the workflows its team gave it, which are the ones
    *user_id* may run with it; None when they may not work with it."""
    row = await prisma.expert.find_first(
        where={"id": expert_id, **team_expert_at_work_where(user_id)},
        include=WORKFLOW_INCLUDE,
    )
    return to_model(row) if row else None


async def versions_given_to_team_expert(
    user_id: str, expert_id: str, graph_id: str
) -> list[int]:
    """The versions of the workflow the team's expert runs: those of the entries its
    team gave it. An empty list when it has no such workflow, or *user_id* may not
    work with the expert."""
    rows = await prisma.expertworkflow.find_many(
        where={
            "expertId": expert_id,
            "Expert": {"is": team_expert_at_work_where(user_id)},
            "LibraryAgent": {"is": {"agentGraphId": graph_id, "isDeleted": False}},
        },
        include={"LibraryAgent": True},
    )
    return sorted(
        {row.LibraryAgent.agentGraphVersion for row in rows if row.LibraryAgent}
    )


async def team_expert_autopilot_mode(
    user_id: str, expert_id: str
) -> AutopilotMode | None:
    """The approval mode whoever manages the team's experts gave it: new chats
    start on it, and none is looser. None is the platform's default.

    Raises:
        ExpertNotFoundError: *user_id* may not work with it, or it's gone.
    """
    row = await _expert_at_work(user_id, expert_id)
    if row is None:
        raise ExpertNotFoundError(expert_id)
    return autopilot_mode_of(row)


async def _expert_at_work(user_id: str, expert_id: str) -> ExpertRow | None:
    return await prisma.expert.find_first(
        where={"id": expert_id, **team_expert_at_work_where(user_id)}
    )
