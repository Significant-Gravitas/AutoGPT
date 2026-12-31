"""Who may reach a hired expert: the one rule, in the forms its callers need.

`expert_access` answers for a row already read. `owner_access_where` is its
answer for a person's own expert as a filter, for a query that must not read or
write a row its caller can't reach. `backend/util/architecture_expert_access_test.py`
fails on a query elsewhere that names an expert's owner.

An expert a team owns names no person. Who reaches it is their standing in that
team (`team_expert_standing`), which the caller reads and passes in, and
`team_experts_where` is the filter for the rows. Only
`backend.api.features.experts.team_experts` and what it calls use those two:
everything else asks for the person's own, so a team's expert is not found
there.

Whether the expert is archived is its state, not access, so each query says
that for itself. So is whether the person still belongs to the organization it
works in (`tenancy.has_live_resource_access`), which takes reads of its own.
"""

from enum import Enum

from autogpt_libs.auth.permissions import TeamAccess
from prisma import Prisma
from prisma.enums import (
    OrgMemberStatus,
    OwnerType,
    ResourceVisibility,
    TeamExpertManagers,
)
from prisma.models import Expert, OrgMember, Team
from prisma.types import (
    ExpertRoutineUpdateManyMutationInput,
    ExpertWhereInput,
    OrgMemberWhereInput,
)
from pydantic import BaseModel

from backend.data import ownership


class ExpertAccess(str, Enum):
    """What a person is to a hired expert: its owner, or, for one a team owns,
    an admin or a member of that team, or someone who may only look at it."""

    OWNER = "owner"
    TEAM_ADMIN = "team_admin"
    TEAM_MEMBER = "team_member"
    VIEW = "view"


# What archiving a team's expert, by hand or with its team, leaves of its routines:
# they are off, and nobody is responsible for them.
ROUTINES_WHEN_ARCHIVED: ExpertRoutineUpdateManyMutationInput = {
    "enabledAt": None,
    "nextRunAt": None,
    "connectionIds": [],
    "responsibleUserId": None,
}


class TeamExpertStanding(BaseModel):
    """What someone may do with the experts of one team."""

    organization_id: str
    team_id: str
    access: ExpertAccess
    # Hire, change, pause and archive them: in the team, its admins, every
    # member if the team is set that way, and the organization's owner and admins.
    may_manage: bool
    # Pause and archive them, which the organization's owner and admins may do
    # without being in the team.
    may_stop: bool


def expert_access(
    user_id: str, expert: Expert, standing: TeamExpertStanding | None = None
) -> ExpertAccess | None:
    """What *user_id* is to *expert*, or None when they may not reach it: it is
    someone else's, a roster template, or a row whose columns disagree about
    who owns it. *standing* is theirs in the team of an expert a team owns,
    which nobody reaches without it."""
    if expert.isTemplate:
        return None
    if expert.ownerType == OwnerType.USER:
        own = expert.ownerUserId == user_id
        private = expert.visibility == ResourceVisibility.PRIVATE
        return ExpertAccess.OWNER if own and private else None
    if (
        standing is not None
        and expert.ownerType == OwnerType.TEAM
        and expert.ownerUserId is None
        and expert.visibility == ResourceVisibility.TEAM
        and (expert.organizationId, expert.teamId)
        == (standing.organization_id, standing.team_id)
    ):
        return standing.access
    return None


async def team_expert_standing(
    user_id: str, organization_id: str, team_id: str, client: Prisma | None = None
) -> TeamExpertStanding | None:
    """What *user_id* may do with the experts *team_id* owns, from their live
    roles; None when they may not see the team, or it isn't a live team of a
    company organization *organization_id*.

    A write reads it in its own transaction, under the shared tenancy locks
    (`backend.data.tenancy.lock_live_scope_shared`), so a role taken away
    meanwhile is either seen here or waits for the write."""
    roles = await ownership.team_roles(user_id, organization_id, team_id, client)
    if roles is None or roles.org.org_is_personal is not False:
        return None
    in_team = roles.access is TeamAccess.MEMBER
    team_admin = in_team and roles.is_team_admin
    runs_the_organization = roles.org.is_org_owner or roles.org.is_org_admin
    may_manage = in_team and (
        team_admin
        or runs_the_organization
        or roles.team.expertManagers == TeamExpertManagers.MEMBERS
    )
    if team_admin:
        access = ExpertAccess.TEAM_ADMIN
    else:
        access = ExpertAccess.TEAM_MEMBER if in_team else ExpertAccess.VIEW
    return TeamExpertStanding(
        organization_id=organization_id,
        team_id=team_id,
        access=access,
        may_manage=may_manage,
        may_stop=may_manage or runs_the_organization,
    )


async def manages_team_experts(
    user_id: str, organization_id: str, team_id: str
) -> bool:
    standing = await team_expert_standing(user_id, organization_id, team_id)
    return standing is not None and standing.may_manage


async def who_manages_team_experts(organization_id: str, team_id: str) -> list[str]:
    """Everybody `manages_team_experts` says yes for: the team's admins first, then the
    others, each in the order they joined it. Nobody for a team that isn't a live one of
    a company organization *organization_id*."""
    team = await Team.prisma().find_first(
        where={
            "id": team_id,
            "orgId": organization_id,
            "archivedAt": None,
            "Org": {"is": {"deletedAt": None, "isPersonal": False}},
        },
        include={
            "Members": {
                "where": {"status": OrgMemberStatus.ACTIVE},
                "order_by": [{"joinedAt": "asc"}, {"id": "asc"}],
            }
        },
    )
    in_team = (team.Members if team else None) or []
    if team is None or not in_team:
        return []
    in_organization = {
        member.userId: member.isOwner or member.isAdmin
        for member in await OrgMember.prisma().find_many(
            where={
                "orgId": organization_id,
                "userId": {"in": [member.userId for member in in_team]},
                "status": OrgMemberStatus.ACTIVE,
            }
        )
    }
    everyone = team.expertManagers == TeamExpertManagers.MEMBERS
    managers = [
        member
        for member in in_team
        if member.userId in in_organization
        and (member.isAdmin or in_organization[member.userId] or everyone)
    ]
    managers.sort(key=lambda member: not member.isAdmin)
    return [member.userId for member in managers]


def team_experts_where(standing: TeamExpertStanding) -> ExpertWhereInput:
    """The experts the team of *standing* owns: the rows `expert_access`
    answers for that standing."""
    return all_team_experts_where(standing.organization_id, standing.team_id)


def all_team_experts_where(organization_id: str, team_id: str) -> ExpertWhereInput:
    """The same, for the team's end, which is no one person's standing in it."""
    return {
        "ownerType": OwnerType.TEAM,
        "ownerUserId": None,
        "organizationId": organization_id,
        "teamId": team_id,
        "visibility": ResourceVisibility.TEAM,
        "isTemplate": False,
    }


def team_expert_at_work_where(user_id: str) -> ExpertWhereInput:
    """The experts *user_id* may start work with because their team owns them:
    not archived, in a live team of a live company organization they're an active
    member of, both. Someone who only looks at the team starts nothing."""
    active: OrgMemberWhereInput = {
        "userId": user_id,
        "status": OrgMemberStatus.ACTIVE,
    }
    return {
        "ownerType": OwnerType.TEAM,
        "ownerUserId": None,
        "visibility": ResourceVisibility.TEAM,
        "isTemplate": False,
        "isArchived": False,
        "Team": {
            "is": {
                "archivedAt": None,
                "Members": {
                    "some": {"userId": user_id, "status": OrgMemberStatus.ACTIVE}
                },
                "Org": {
                    "is": {
                        "deletedAt": None,
                        "isPersonal": False,
                        "Members": {"some": active},
                    }
                },
            }
        },
    }


def owner_access_where(user_id: str) -> ExpertWhereInput:
    """The experts `expert_access` answers OWNER for. A query for anyone wider
    needs a filter of its own, so widening one never widens the rest."""
    return {**owned_rows_where(user_id), **_PRIVATE_HIRES}


def owned_rows_where(user_id: str) -> ExpertWhereInput:
    """Every row with *user_id* as its owner, whatever its visibility.

    Not access: for the queries that also have to find a row its owner can't
    reach at the moment (whether it still exists, how many they hold, what is
    left to clean up), and for those that have never asked its visibility.

    Raises:
        ValueError: there is no person. The rows with no owner are the teams'.
    """
    if user_id is None:
        raise ValueError("A person's own experts need a person")
    return {"ownerUserId": user_id}


OWNED_ROWS_SQL = '"ownerUserId" = $1'
"""`owned_rows_where` in raw SQL, the person being the query's first parameter."""

_PRIVATE_HIRES: ExpertWhereInput = {
    "ownerType": OwnerType.USER,
    "isTemplate": False,
    "visibility": ResourceVisibility.PRIVATE,
}
