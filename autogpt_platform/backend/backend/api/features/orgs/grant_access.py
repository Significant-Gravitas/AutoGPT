"""Who may share a workflow with another team, see its shares, or stop one."""

from autogpt_libs.auth.permissions import TeamAccess
from prisma.enums import OwnerType
from prisma.models import AgentGraph

from backend.data import ownership
from backend.util.exceptions import NotAuthorizedError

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
    if graph.userId == user_id:
        return
    if is_org_admin:
        if not sharing or graph.teamId is None:
            return
        access = await ownership.shared_access(user_id, org_id, graph.teamId)
        if access is TeamAccess.MEMBER:
            return
        raise NotAuthorizedError(
            JOIN_THE_TEAM_TO_SHARE
            if access is TeamAccess.VIEW
            else ownership.ROLE_REFUSES
        )
    if graph.ownerType == OwnerType.TEAM and (
        await ownership.shared_role_refusal(
            user_id, org_id, graph.teamId, ownership.SharedAction.SHARE
        )
        is None
    ):
        return
    who_may = _WHO_MAY_SHARE.get(graph.ownerType, _OWNER_MAY_SHARE)
    raise NotAuthorizedError(who_may.format(action=action))
