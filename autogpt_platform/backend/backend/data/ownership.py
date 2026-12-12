"""Who owns a workflow or a library entry, and who may act on one a team owns.

A row's owner is its ``ownerType``:

- ``USER``: the person in its ``userId``;
- ``TEAM``: the team it lives in, its ``teamId``;
- ``ORG``: its organization, for a row in the org's home (``teamId`` null).

A row a team or its organization owns has no ``userId``, so it stays when
anyone leaves or deletes their account, and a member acts on it by their role
where it lives (`require_shared_role`). New work in a team organization
belongs to its team, or to the org in the org's home; a personal
organization's work stays its person's (`owner_type_for_new_row`).
"""

from enum import Enum

from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import (
    OrgAction,
    TeamAction,
    check_org_permission,
    check_team_permission,
)
from prisma import Prisma
from prisma.enums import OwnerType
from prisma.models import OrgMember, TeamMember

from backend.data.db import prisma
from backend.util.exceptions import NotAuthorizedError


class SharedAction(str, Enum):
    """What a member does to a row their team or organization owns."""

    VIEW = "view"
    EDIT = "edit"  # save or activate a version, change its library entry
    RUN = "run"
    DELETE = "delete"
    SHARE = "share"  # share it with another team, see or stop its shares
    USE_CONNECTION = "use_connection"  # see a connection, pick it, run with it
    MANAGE_CONNECTIONS = "manage_connections"  # add, give or remove one


# The role each action needs: in the org's home, then in a team. On a team's
# row the org's owner and admins may act without joining the team.
_ROLES: dict[SharedAction, tuple[OrgAction, TeamAction]] = {
    SharedAction.VIEW: (OrgAction.VIEW_RESOURCES, TeamAction.VIEW_AGENTS),
    SharedAction.EDIT: (OrgAction.CREATE_RESOURCES, TeamAction.CREATE_AGENTS),
    SharedAction.RUN: (OrgAction.EXECUTE_RESOURCES, TeamAction.EXECUTE_AGENTS),
    SharedAction.DELETE: (OrgAction.DELETE_RESOURCES, TeamAction.DELETE_AGENTS),
    # Whoever may delete it: on a team's row, that team's admins.
    SharedAction.SHARE: (OrgAction.DELETE_RESOURCES, TeamAction.DELETE_AGENTS),
    SharedAction.USE_CONNECTION: (
        OrgAction.EXECUTE_RESOURCES,
        TeamAction.USE_CREDENTIALS,
    ),
    SharedAction.MANAGE_CONNECTIONS: (
        OrgAction.MANAGE_ORG_CREDENTIALS,
        TeamAction.MANAGE_CREDENTIALS,
    ),
}

NOT_A_MEMBER = "You're not a member of the organization this belongs to."
NOT_IN_THE_TEAM = "This belongs to a team you're not in."
ROLE_REFUSES = "Your role where this lives doesn't allow that."


def is_shared(owner_type: OwnerType) -> bool:
    """Whether a team or an organization, rather than a person, owns the row."""
    return owner_type in (OwnerType.TEAM, OwnerType.ORG)


def shared_owner_type(team_id: str | None) -> OwnerType:
    """The owner of a shared row placed in *team_id*, or in the org's home."""
    return OwnerType.TEAM if team_id is not None else OwnerType.ORG


def owner_key(
    owner_type: OwnerType,
    user_id: str | None,
    organization_id: str | None,
    team_id: str | None,
) -> str:
    """One string per owner, so the owners of two rows compare equal exactly
    when the same person, team or organization owns both. A row neither a
    team nor an organization owns is its person's, as in `is_shared`."""
    if owner_type == OwnerType.TEAM:
        return f"team:{team_id}"
    if owner_type == OwnerType.ORG:
        return f"org:{organization_id}"
    return f"user:{user_id}"


async def owner_type_for_new_row(
    organization_id: str | None,
    team_id: str | None,
    client: Prisma | None = None,
) -> OwnerType:
    """Who owns new work placed in *organization_id* and *team_id*: its team,
    or the org in the org's home, in a team organization; its person in a
    personal organization or with no organization."""
    if organization_id is None:
        return OwnerType.USER
    organization = await (client or prisma).organization.find_unique(
        where={"id": organization_id}
    )
    if organization is None or organization.isPersonal:
        return OwnerType.USER
    return shared_owner_type(team_id)


async def require_shared_role(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    action: SharedAction,
    client: Prisma | None = None,
) -> None:
    """Refuse *action* on a row a team or organization owns unless *user_id*
    holds a role for it there (see `shared_role_refusal`).

    Raises:
        NotAuthorizedError: they don't.
    """
    refusal = await shared_role_refusal(
        user_id, organization_id, team_id, action, client
    )
    if refusal is not None:
        raise NotAuthorizedError(refusal)


async def shared_role_refusal(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    action: SharedAction,
    client: Prisma | None = None,
) -> str | None:
    """Why *user_id* may not do *action* to a row the team *team_id* owns, or
    the organization *organization_id* owns when *team_id* is None; None when
    they may.

    They need an active membership of the live organization. On the org's
    row their role there decides. On a team's row the org's owner and admins
    may; anyone else needs an active membership of the team, not archived,
    whose role allows it, and an org role that covers workflows at all (not
    billing alone).
    """
    if organization_id is None:
        return NOT_A_MEMBER
    db = client or prisma
    org_member = await db.orgmember.find_first(
        where={
            "userId": user_id,
            "orgId": organization_id,
            "status": "ACTIVE",
            "Org": {"is": {"deletedAt": None}},
        }
    )
    if org_member is None:
        return NOT_A_MEMBER
    org_action, team_action = _ROLES[action]
    if team_id is None:
        allowed = check_org_permission(_context(org_member), org_action)
        return None if allowed else ROLE_REFUSES
    if org_member.isOwner or org_member.isAdmin:
        return None
    if not check_org_permission(_context(org_member), OrgAction.VIEW_RESOURCES):
        return ROLE_REFUSES
    team_member = await db.teammember.find_first(
        where={
            "userId": user_id,
            "teamId": team_id,
            "status": "ACTIVE",
            "Team": {"is": {"orgId": organization_id, "archivedAt": None}},
        }
    )
    if team_member is None:
        return NOT_IN_THE_TEAM
    allowed = check_team_permission(_context(org_member, team_member), team_action)
    return None if allowed else ROLE_REFUSES


def _context(
    org_member: OrgMember, team_member: TeamMember | None = None
) -> RequestContext:
    """The role flags of these memberships, for the permission matrix."""
    return RequestContext(
        user_id=org_member.userId,
        org_id=org_member.orgId,
        team_id=team_member.teamId if team_member else None,
        is_org_owner=org_member.isOwner,
        is_org_admin=org_member.isAdmin,
        is_org_billing_manager=org_member.isBillingManager,
        is_team_admin=team_member is not None and team_member.isAdmin,
        is_team_billing_manager=(
            team_member is not None and team_member.isBillingManager
        ),
        seat_status="ACTIVE",
    )
