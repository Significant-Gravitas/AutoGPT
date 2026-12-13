"""Who may share a workflow with another team, see its shares, or stop one."""

from autogpt_libs.auth.permissions import TeamAccess
from prisma.enums import OwnerType, TeamJoinPolicy
from prisma.models import AgentGraph, Team

from backend.data import ownership
from backend.util.exceptions import NotAuthorizedError

from .grant_model import TeamToJoin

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
# Sharing a team's workflow, unlike seeing or stopping its shares, also takes
# an owner or admin of the organization into the team.
_WHO_MAY_SHARE_TEAM_WORKFLOWS = (
    "Only an admin of the team this workflow belongs to, or an organization "
    "owner or admin in that team, can share it"
)
# To an owner or admin of the organization outside the team a workflow lives
# in, who may see its shares and stop one, but not share it.
JOIN_THE_TEAM_TO_SHARE = "Join this workflow's team to share it."


async def require_may_share(
    graph: AgentGraph,
    org_id: str,
    user_id: str,
    is_org_admin: bool,
    action: str,
    *,
    sharing: bool,
) -> None:
    """Refuse *action* on *graph*'s shares unless *user_id* owns it, is an
    owner or admin of the organization, or is an admin of the team that owns
    it. *sharing* is a new share or a change to one: on a workflow that lives
    in a team, an owner or admin of the organization then needs to be one of
    the team's own, an active member whose team role sees its workflows
    (`ownership.shared_access`), so the team sees who shares its work. Seeing
    its shares and stopping one need no joining. Team roles are read live,
    as deleting the workflow reads them, under the route's organization lock,
    which every membership change takes too.

    Raises:
        NotAuthorizedError: they may not; the message says who may, or that
            an owner or admin outside the team must join it first.
    """
    refusal, _ = await _refusal(
        graph, org_id, user_id, is_org_admin, action, sharing=sharing
    )
    if refusal is not None:
        raise NotAuthorizedError(refusal)


async def require_may_see_shares(
    graph: AgentGraph, org_id: str, user_id: str, is_org_admin: bool
) -> tuple[bool, TeamToJoin | None]:
    """Refuse seeing *graph*'s shares as `require_may_share` does, and say
    whether *user_id* may also share it and, when all they lack is a
    membership of the team it lives in, that team: the workflow's own,
    wherever a library entry of it was added. Only an owner or admin of the
    organization may see shares they may not add to, so anyone else's answer
    is the one they were let in on, and the team is read once.

    Raises:
        NotAuthorizedError: they may not see its shares.
    """
    await require_may_share(
        graph, org_id, user_id, is_org_admin, "see who it's shared with", sharing=False
    )
    if not is_org_admin:
        return True, None
    refusal, team = await _refusal(
        graph, org_id, user_id, is_org_admin, "share it", sharing=True
    )
    if refusal is None:
        return True, None
    if team is None:
        return False, None
    return False, TeamToJoin(
        id=team.id, name=team.name, can_join=team.joinPolicy == TeamJoinPolicy.OPEN
    )


async def _refusal(
    graph: AgentGraph,
    org_id: str,
    user_id: str,
    is_org_admin: bool,
    action: str,
    *,
    sharing: bool,
) -> tuple[str | None, Team | None]:
    """Why *user_id* may not do *action* on *graph*'s shares, None when they
    may, and, when they're an owner or admin of the organization outside the
    live team the workflow lives in, that team, as the membership read found
    it."""
    if graph.userId == user_id:
        return None, None
    if is_org_admin:
        if not sharing or graph.teamId is None:
            return None, None
        access, team = await ownership.shared_access_in_team(
            user_id, org_id, graph.teamId
        )
        if access is TeamAccess.MEMBER:
            return None, None
        if access is TeamAccess.VIEW:
            return JOIN_THE_TEAM_TO_SHARE, team
        return ownership.ROLE_REFUSES, None
    if graph.ownerType == OwnerType.TEAM and (
        await ownership.shared_role_refusal(
            user_id, org_id, graph.teamId, ownership.SharedAction.SHARE
        )
        is None
    ):
        return None, None
    if sharing and graph.ownerType == OwnerType.TEAM:
        return _WHO_MAY_SHARE_TEAM_WORKFLOWS, None
    who_may = _WHO_MAY_SHARE.get(graph.ownerType, _OWNER_MAY_SHARE)
    return who_may.format(action=action), None
