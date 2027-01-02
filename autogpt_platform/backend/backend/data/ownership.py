"""Who owns a workflow or a library entry, and who may act on one a team owns.

A row's owner is its ``ownerType``:

- ``USER``: the person in its ``userId``;
- ``TEAM``: the team it lives in, its ``teamId``;
- ``ORG``: its organization, for a row in the org's home (``teamId`` null).

A row a team or its organization owns has no ``userId``, so it stays when
anyone leaves or deletes their account, and a member acts on it by their role
where it lives (`require_shared_role`). Someone who may only look at a team
(`team_access`) views its rows and joins it to act on them; without joining,
an owner or admin of the organization may still remove a connection there,
and see or stop a workflow's shares (`grant_access`), but not share one. In the
team, they also add and give its connections, as its admins do.
New work in a team organization belongs to its team, or to the
org in the org's home; a personal organization's work stays its person's
(`owner_type_for_new_row`).
"""

from enum import Enum

from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import (
    OrgAction,
    TeamAccess,
    TeamAction,
    check_org_permission,
    check_team_permission,
    team_access,
)
from prisma import Prisma
from prisma.enums import OwnerType, TeamJoinPolicy
from prisma.models import OrgMember, Team, TeamMember
from pydantic import BaseModel, ConfigDict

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
    MANAGE_CONNECTIONS = "manage_connections"  # add or give one
    REMOVE_CONNECTION = "remove_connection"


# The role each action needs: in the org's home, then in a team. Someone who
# only views a team may VIEW there and, as the org's owner or an admin,
# REMOVE_CONNECTION; nothing else (`shared_role_refusal`). In a team, the org's
# owner and admins may also MANAGE_CONNECTIONS, whatever their role in it.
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
    SharedAction.REMOVE_CONNECTION: (
        OrgAction.MANAGE_ORG_CREDENTIALS,
        TeamAction.MANAGE_CREDENTIALS,
    ),
}

# Where a row lives: its organization, and its team, or None at the org's home.
Place = tuple[str | None, str | None]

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
    row their role there decides. On a team's row they need an active
    membership of the team, not archived, whose role allows it; the
    organization's owner and admins need no more than that membership to
    MANAGE_CONNECTIONS. Someone who may only look at the team (`team_access`)
    may VIEW its rows and do nothing else there until they join it, except that
    the organization's owner and admins may REMOVE_CONNECTION on any of its live
    teams, in it or not.
    """
    refusal, _, _ = await _decide(user_id, organization_id, team_id, action, client)
    return refusal


def may_delete(context: RequestContext) -> bool:
    """`shared_role_refusal` for a delete, answered from the caller's live
    roles where the row lives, which the request has read already: at the
    org's home, or in a live team as its member."""
    org_action, team_action = _ROLES[SharedAction.DELETE]
    if context.team_id is None:
        return check_org_permission(context, org_action)
    return (
        check_org_permission(context, OrgAction.VIEW_RESOURCES)
        and not context.team_view_only
        and check_team_permission(context, team_action)
    )


async def deletable_places(user_id: str, places: set[Place]) -> set[Place]:
    """Which of *places* *user_id*'s role lets them delete a row in, by the
    rules of `shared_role_refusal`, read for all of them in one query."""
    members = await OrgMember.prisma().find_many(
        where={
            "userId": user_id,
            "orgId": {"in": list({org for org, _ in places if org is not None})},
            "status": "ACTIVE",
            "Org": {"is": {"deletedAt": None}},
        },
        include={
            "Org": {
                "include": {
                    "Teams": {
                        "where": {
                            "id": {"in": [t for _, t in places if t is not None]}
                        },
                        "include": {
                            "Members": {
                                "where": {"userId": user_id, "status": "ACTIVE"}
                            }
                        },
                    }
                }
            }
        },
    )
    allowed: set[Place] = set()
    for member in members:
        context = _context(member)
        if may_delete(context):
            allowed.add((member.orgId, None))
        for team in (member.Org.Teams if member.Org else None) or []:
            team_member = team.Members[0] if team.Members else None
            refusal, _ = decide_in_team(context, team, team_member, SharedAction.DELETE)
            if refusal is None:
                allowed.add((member.orgId, team.id))
    return allowed & places


async def shared_access(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    client: Prisma | None = None,
) -> TeamAccess | None:
    """How *user_id* may see a row the team *team_id* owns, or the
    organization *organization_id* owns when *team_id* is None: MEMBER when
    their role where it lives lets them see it as one of its own; VIEW when
    they only look at it from outside the team (`team_access`); None when
    they may not see it."""
    access, _ = await shared_access_in_team(user_id, organization_id, team_id, client)
    return access


async def shared_access_in_team(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    client: Prisma | None = None,
) -> tuple[TeamAccess | None, Team | None]:
    """`shared_access`, and the team *team_id* itself as the same read found
    it, with *user_id*'s active membership of it, if any, in its `Members`:
    archived if it was deleted, and None in the org's home, for a team that
    isn't the organization's, and when they have no standing in the
    organization to read it with."""
    refusal, access, team = await _decide(
        user_id, organization_id, team_id, SharedAction.VIEW, client
    )
    return (None if refusal is not None else access), team


class TeamRoles(BaseModel):
    """Someone's live roles where a team's rows live."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # Their roles in the organization, and whether it is personal.
    org: RequestContext
    team: Team
    access: TeamAccess
    is_team_admin: bool


async def team_roles(
    user_id: str, organization_id: str, team_id: str, client: Prisma | None = None
) -> TeamRoles | None:
    """*user_id*'s live roles in the organization and its live team *team_id*,
    when they may see the team's rows (`decide_in_team`); None otherwise."""
    db = client or prisma
    org_member = await _active_org_member(db, user_id, organization_id)
    if org_member is None:
        return None
    org = _context(org_member)
    team, team_member = await _team_with_membership(db, org_member, team_id)
    return _roles(org, team, team_member)


async def roles_of_team_members(
    organization_id: str, team_id: str
) -> dict[str, TeamRoles]:
    """`team_roles` of everybody in the live team, by their user id, in two reads
    however many they are."""
    team = await Team.prisma().find_first(
        where={"id": team_id, "orgId": organization_id, "archivedAt": None},
        include={"Members": {"where": {"status": "ACTIVE"}}},
    )
    in_team = {each.userId: each for each in (team.Members or [] if team else [])}
    org_members = await OrgMember.prisma().find_many(
        where={
            "userId": {"in": list(in_team)},
            "orgId": organization_id,
            "status": "ACTIVE",
            "Org": {"is": {"deletedAt": None}},
        },
        include={"Org": True},
    )
    found = {
        each.userId: _roles(_context(each), team, in_team[each.userId])
        for each in org_members
    }
    return {user_id: roles for user_id, roles in found.items() if roles is not None}


def _roles(
    org: RequestContext, team: Team | None, team_member: TeamMember | None
) -> TeamRoles | None:
    refusal, access = decide_in_team(org, team, team_member, SharedAction.VIEW)
    if refusal is not None or access is None or team is None:
        return None
    return TeamRoles(
        org=org,
        team=team,
        access=access,
        is_team_admin=team_member is not None and team_member.isAdmin,
    )


async def member_organization_ids(user_id: str) -> list[str]:
    """The organizations *user_id* is an active member of: the only places a
    row a team or an organization owns, which names no user, can be theirs to
    reach (`shared_role_refusal` decides what they may do with each)."""
    members = await OrgMember.prisma().find_many(
        where={"userId": user_id, "status": "ACTIVE"}
    )
    return [member.orgId for member in members]


async def _decide(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    action: SharedAction,
    client: Prisma | None,
) -> tuple[str | None, TeamAccess | None, Team | None]:
    """`shared_role_refusal`'s answer, how the caller stands where the row
    lives (MEMBER for their role in its org or team, VIEW from outside its
    team), and the team it lives in, live or deleted, if it was read."""
    if organization_id is None:
        return NOT_A_MEMBER, None, None
    db = client or prisma
    org_member = await _active_org_member(db, user_id, organization_id)
    if org_member is None:
        return NOT_A_MEMBER, None, None
    org_action, _ = _ROLES[action]
    if team_id is None:
        if check_org_permission(_context(org_member), org_action):
            return None, TeamAccess.MEMBER, None
        return ROLE_REFUSES, None, None
    if not check_org_permission(_context(org_member), OrgAction.VIEW_RESOURCES):
        return ROLE_REFUSES, None, None
    team, team_member = await _team_with_membership(db, org_member, team_id)
    refusal, access = decide_in_team(_context(org_member), team, team_member, action)
    return refusal, access, team


def decide_in_team(
    org_context: RequestContext,
    team: Team | None,
    team_member: TeamMember | None,
    action: SharedAction,
) -> tuple[str | None, TeamAccess | None]:
    """Why someone may not do *action* to a row *team* owns, None when they
    may, and how they stand there: MEMBER in it, VIEW from outside it
    (`team_access`), or None. *org_context* is their active organization
    membership's roles, with whether the organization is personal, and
    *team_member* their active membership of *team*, live or deleted
    (archived), which gives no one access.

    The one rule for a team's rows: `shared_role_refusal` answers with it,
    and so does the All teams page's workflow count
    (`team_details.may_view_workflows`). The count follows it from outside a
    team too: its owner and admins get one for every team, and everyone else
    in the organization for an open one. The library doesn't list a team's
    workflows to someone outside it (it refuses them `X-Team-Id`), so the
    count can be higher than the library shows them.
    """
    if not check_org_permission(org_context, OrgAction.VIEW_RESOURCES):
        return ROLE_REFUSES, None
    live = team if team is not None and team.archivedAt is None else None
    access = team_access(
        is_org_owner=org_context.is_org_owner,
        is_org_admin=org_context.is_org_admin,
        org_is_personal=org_context.org_is_personal,
        team_is_live=live is not None,
        team_is_open=live is not None and live.joinPolicy == TeamJoinPolicy.OPEN,
        is_active_team_member=live is not None and team_member is not None,
    )
    if access is None or live is None:
        return NOT_IN_THE_TEAM, None
    if action is SharedAction.REMOVE_CONNECTION and check_org_permission(
        org_context, OrgAction.MANAGE_ORG_CREDENTIALS
    ):
        # The org's owner and admins remove a team's connection, in the team
        # or not; outside it they still may not use one.
        return None, access
    if access is TeamAccess.VIEW or team_member is None:
        # Looking is all they may do there; anything else takes joining.
        return (None if action is SharedAction.VIEW else NOT_IN_THE_TEAM), access
    if action is SharedAction.MANAGE_CONNECTIONS and check_org_permission(
        org_context, OrgAction.MANAGE_ORG_CREDENTIALS
    ):
        # In the team, they also add and give its connections.
        return None, access
    in_team = org_context.in_team(
        live.id,
        is_admin=team_member.isAdmin,
        is_billing_manager=team_member.isBillingManager,
    )
    if check_team_permission(in_team, _ROLES[action][1]):
        return None, access
    return ROLE_REFUSES, access


async def _active_org_member(
    db: Prisma, user_id: str, organization_id: str
) -> OrgMember | None:
    """*user_id*'s active membership of the live organization, with it."""
    return await db.orgmember.find_first(
        where={
            "userId": user_id,
            "orgId": organization_id,
            "status": "ACTIVE",
            "Org": {"is": {"deletedAt": None}},
        },
        include={"Org": True},
    )


async def _team_with_membership(
    db: Prisma, org_member: OrgMember, team_id: str
) -> tuple[Team | None, TeamMember | None]:
    """The organization's team *team_id*, live or deleted (archived), and the
    org member's active membership of a live one."""
    team = await db.team.find_first(
        where={"id": team_id, "orgId": org_member.orgId},
        # Only the caller's own membership, so an entry in `Members` is theirs.
        include={
            "Members": {"where": {"userId": org_member.userId, "status": "ACTIVE"}}
        },
    )
    live = team if team is not None and team.archivedAt is None else None
    team_member = live.Members[0] if live and live.Members else None
    return team, team_member


def _context(org_member: OrgMember) -> RequestContext:
    """The role flags of this organization membership, and whether its
    organization is personal, for the permission matrix."""
    return RequestContext(
        user_id=org_member.userId,
        org_id=org_member.orgId,
        team_id=None,
        is_org_owner=org_member.isOwner,
        is_org_admin=org_member.isAdmin,
        is_org_billing_manager=org_member.isBillingManager,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
        org_is_personal=org_member.Org.isPersonal if org_member.Org else None,
    )
