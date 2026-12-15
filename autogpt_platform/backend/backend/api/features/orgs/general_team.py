"""A company's default team is General. Everyone in the company is in it, with
their organization role, so nobody leaves it or is removed from it but by
leaving the company, and its roles aren't changed on their own
(`team_db`, `member_removal`). A personal organization's one default team
keeps the name "Default", which nobody sees.

The roles mirror the organization's at every write that sets them: the
organization's owner and admins are the default team's admins, and its billing
managers its billing managers (`is_admin`, `mirror_org_roles`, and the
migration `20261214130000_general_team_name`). Its name stays as it is, and no
other team takes the name General."""

from prisma import Prisma
from prisma.models import OrgMember

from backend.data.db import execute_raw_with_schema

GENERAL_TEAM_NAME = "General"
PERSONAL_DEFAULT_TEAM_NAME = "Default"


def is_admin(member: OrgMember) -> bool:
    """Whether *member* is an admin of their organization's default team: its
    owner and its admins are."""
    return member.isOwner or member.isAdmin


async def mirror_org_roles(client: Prisma, org_id: str, user_id: str) -> None:
    """Set *user_id*'s roles in every live default team of *org_id* from their
    organization membership, as `is_admin` says."""
    await execute_raw_with_schema(_MIRROR_ROLES, org_id, user_id, client=client)


async def name_default_team_general(client: Prisma, org_id: str) -> None:
    """Rename *org_id*'s live default team from "Default" to "General", as the
    organization becomes a company. A default team an admin already renamed
    keeps its name, and so does one whose company already has a team called
    General: team names are unique in an organization."""
    await execute_raw_with_schema(
        _NAME_GENERAL,
        org_id,
        GENERAL_TEAM_NAME,
        PERSONAL_DEFAULT_TEAM_NAME,
        client=client,
    )


def is_reserved_name(name: str) -> bool:
    """Whether a team other than the default one may not take *name*."""
    return name.strip().casefold() == GENERAL_TEAM_NAME.casefold()


def removal_refusal(team_name: str) -> str:
    return (
        f"Everyone in the organization is in {team_name}. To remove this person, "
        "remove them from the organization."
    )


def leave_refusal(team_name: str) -> str:
    return (
        f"Everyone in the organization is in {team_name}, so it can't be left on "
        "its own. Leave the organization instead."
    )


def roles_refusal(team_name: str) -> str:
    return (
        f"{team_name}'s roles follow the organization's. Change the person's "
        "organization role instead."
    )


def add_refusal(team_name: str) -> str:
    return (
        f"Everyone in the organization is in {team_name} already, with their "
        "organization role."
    )


def rename_refusal(team_name: str) -> str:
    return (
        f"{team_name} is the team everyone in the organization is in, so its "
        "name can't be changed."
    )


RESERVED_NAME_REFUSAL = (
    f"{GENERAL_TEAM_NAME} is the name of the team everyone in the organization "
    "is in. Choose another name."
)


_MIRROR_ROLES = """
    UPDATE {schema_prefix}"TeamMember" m
    SET "isAdmin" = (o."isOwner" OR o."isAdmin"),
        "isBillingManager" = o."isBillingManager",
        "updatedAt" = now() AT TIME ZONE 'UTC'
    FROM {schema_prefix}"Team" t, {schema_prefix}"OrgMember" o
    WHERE m."teamId" = t."id"
      AND t."orgId" = $1
      AND t."isDefault"
      AND t."archivedAt" IS NULL
      AND m."userId" = $2
      AND o."orgId" = t."orgId"
      AND o."userId" = m."userId"
"""

_NAME_GENERAL = """
    UPDATE {schema_prefix}"Team" t
    SET "name" = $2, "updatedAt" = now() AT TIME ZONE 'UTC'
    WHERE t."orgId" = $1
      AND t."isDefault"
      AND t."archivedAt" IS NULL
      AND t."name" = $3
      AND NOT EXISTS (
          SELECT 1 FROM {schema_prefix}"Team" g
          WHERE g."orgId" = t."orgId" AND g."name" = $2
      )
"""
