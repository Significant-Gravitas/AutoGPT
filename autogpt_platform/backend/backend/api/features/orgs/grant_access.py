"""Who may share a workflow with another team, see its shares, or stop one."""

from autogpt_libs.auth.permissions import TeamAccess
from prisma.enums import OwnerType, TeamJoinPolicy
from prisma.models import AgentGraph, AgentGraphGrant, Team
from pydantic import BaseModel

from backend.data import ownership
from backend.util.exceptions import NotAuthorizedError

from .grant_model import CannotShareReason, TeamToJoin

# Who may share a workflow, see its shares or stop one, by who owns it;
# {action} is what was refused.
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
# Who may create or change a share of a team's workflow: unlike seeing or
# stopping its shares, it takes an owner or admin into the team.
_WHO_MAY_CREATE_A_TEAMS_SHARES = (
    "Only an admin of the team this workflow belongs to, or an organization "
    "owner or admin in that team, can share it"
)
# To an owner or admin of the organization outside the team a workflow lives
# in, who may see its shares and stop one, but not share it. The share dialog
# shows the last one with what to do next (`cannotShareCopy` in the frontend's
# `ShareAgentDialog/helpers.ts`); change both together.
JOIN_THE_TEAM_TO_SHARE = "Join this workflow's team to share it."
TEAM_DELETED_CANNOT_SHARE = "This workflow's team was deleted, so it can't be shared."
# To the member who made a team's workflow, who shares it between their own teams.
ONLY_WITH_YOUR_TEAMS = (
    "You can share this workflow with teams you're in. One of its team's admins can "
    "share it with any other."
)
SOMEBODY_ELSES_SHARE = (
    "Somebody else shared it with that team. One of the admins of the workflow's team "
    "can change that."
)


class Sharing(BaseModel):
    """What somebody who sees a workflow's shares may do with them."""

    may_share: bool
    cannot_share_reason: CannotShareReason | None = None
    team_to_join: TeamToJoin | None = None
    # The member who made it: with teams they're in, and only their own shares.
    only_own_teams: bool = False

    def may_stop(self, grant: AgentGraphGrant, user_id: str) -> bool:
        return not self.only_own_teams or grant.createdByUserId == user_id


async def require_may_share(
    graph: AgentGraph,
    org_id: str,
    user_id: str,
    is_org_admin: bool,
    action: str,
    *,
    sharing: bool,
    with_team_id: str,
    shared: AgentGraphGrant | None,
) -> None:
    """Refuse *action* on *graph*'s shares unless *user_id* owns it, is an
    owner or admin of the organization, or is an admin of the team that owns
    it. The member of that team who made it may too, between teams they're in:
    share it with *with_team_id* if they're in that one, and change or stop
    *shared*, the share there is with it, if it's theirs. *sharing* is a new share or a change to one: on a workflow that lives
    in a team, an owner or admin of the organization then needs to be one of
    the team's own, an active member whose team role sees its workflows
    (`ownership.shared_access`), so the team sees who shares its work. Seeing
    its shares and stopping one need no joining. Team roles are read live,
    as deleting the workflow reads them, under the route's organization lock,
    which every membership change takes too.

    Raises:
        NotAuthorizedError: they may not; the message says why, and who may.
    """
    reason, _ = await _refusal(graph, org_id, user_id, is_org_admin, sharing=sharing)
    if reason is None:
        return
    if reason is not CannotShareReason.NOT_ALLOWED or not await _is_its_maker(
        graph, org_id, user_id
    ):
        raise NotAuthorizedError(_message(reason, graph, action, sharing=sharing))
    if shared is not None and shared.createdByUserId != user_id:
        raise NotAuthorizedError(SOMEBODY_ELSES_SHARE)
    if sharing and not await _is_in(user_id, org_id, with_team_id):
        raise NotAuthorizedError(ONLY_WITH_YOUR_TEAMS)


async def require_may_see_shares(
    graph: AgentGraph, org_id: str, user_id: str, is_org_admin: bool
) -> Sharing:
    """Refuse seeing *graph*'s shares as `require_may_share` does, and say
    whether *user_id* may also share it, as creating a share decides: if
    not, why, and the team to join first when that's all they lack, which is
    the workflow's own, wherever a library entry of it was added.

    Raises:
        NotAuthorizedError: they may not see its shares.
    """
    reason, team = await _refusal(graph, org_id, user_id, is_org_admin, sharing=True)
    if reason is CannotShareReason.NOT_ALLOWED and await _is_its_maker(
        graph, org_id, user_id
    ):
        return Sharing(may_share=True, only_own_teams=True)
    if reason is not None and not is_org_admin:
        # Anyone but the organization's owners and admins sees a workflow's
        # shares exactly when they may share it, so one decision answers both.
        raise NotAuthorizedError(
            _message(reason, graph, "see who it's shared with", sharing=False)
        )
    if reason is None:
        return Sharing(may_share=True)
    to_join = None
    if reason is CannotShareReason.JOIN_TEAM and team is not None:
        can_join = team.joinPolicy == TeamJoinPolicy.OPEN
        to_join = TeamToJoin(id=team.id, name=team.name, can_join=can_join)
    return Sharing(may_share=False, cannot_share_reason=reason, team_to_join=to_join)


async def _refusal(
    graph: AgentGraph,
    org_id: str,
    user_id: str,
    is_org_admin: bool,
    *,
    sharing: bool,
) -> tuple[CannotShareReason | None, Team | None]:
    """Why *user_id* may not share *graph* (*sharing*), or see or stop its
    shares, None when they may; and, when they must join the team the
    workflow lives in, that team, as the membership read found it. *sharing*
    asks more only of the organization's owners and admins: anyone else may
    see and stop a workflow's shares exactly when they may share it."""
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
            return CannotShareReason.JOIN_TEAM, team
        return _no_access_reason(team), None
    if graph.ownerType == OwnerType.TEAM and (
        await ownership.shared_role_refusal(
            user_id, org_id, graph.teamId, ownership.SharedAction.SHARE
        )
        is None
    ):
        return None, None
    return CannotShareReason.NOT_ALLOWED, None


async def _is_its_maker(graph: AgentGraph, org_id: str, user_id: str) -> bool:
    """Whether *user_id* made this workflow of a team's, its first version, and is
    still in that team."""
    if graph.ownerType != OwnerType.TEAM or graph.teamId is None:
        return False
    first = await AgentGraph.prisma().find_first(
        where={"id": graph.id}, order={"version": "asc"}
    )
    if first is None or first.createdByUserId != user_id:
        return False
    return await _is_in(user_id, org_id, graph.teamId)


async def _is_in(user_id: str, org_id: str, team_id: str) -> bool:
    access = await ownership.shared_access(user_id, org_id, team_id)
    return access is TeamAccess.MEMBER


def _no_access_reason(team: Team | None) -> CannotShareReason:
    """Why an owner or admin of the organization with no access to the team a
    workflow lives in, *team* as that read found it, may not share it: the
    team was deleted. Otherwise, with no standing in the organization left to
    read the team with, or a team they may not even look at or that isn't the
    organization's, they're refused as anyone else is."""
    if team is not None and team.archivedAt is not None:
        return CannotShareReason.TEAM_DELETED
    return CannotShareReason.NOT_ALLOWED


def _message(
    reason: CannotShareReason, graph: AgentGraph, action: str, *, sharing: bool
) -> str:
    """What a refusal of *action* for *reason* says."""
    if reason is CannotShareReason.JOIN_TEAM:
        return JOIN_THE_TEAM_TO_SHARE
    if reason is CannotShareReason.TEAM_DELETED:
        return TEAM_DELETED_CANNOT_SHARE
    if sharing and graph.ownerType == OwnerType.TEAM:
        return _WHO_MAY_CREATE_A_TEAMS_SHARES
    who_may = _WHO_MAY_SHARE.get(graph.ownerType, _OWNER_MAY_SHARE)
    return who_may.format(action=action)
