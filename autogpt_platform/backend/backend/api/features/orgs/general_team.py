"""A company's default team is General. Everyone in the company is in it, with
their organization role, so nobody leaves it or is removed from it but by
leaving the company, and its roles aren't changed on their own
(`team_db`, `member_removal`). A personal organization's one default team
keeps the name "Default", which nobody sees.

The roles mirror the organization's at every write that sets them: the
organization's owner and admins are the default team's admins, and its billing
managers its billing managers (`is_admin`, `mirror_org_roles`, and the
migration `20261214130000_general_team_name`).

The name General is the default team's alone: no other team takes it, in any
case or spacing (`is_reserved_name`). A company's default team can be renamed
only to General, so one left on "Default" beside another team called General
gets the name once that team is renamed; a personal organization's can't be
renamed."""

import logging
import unicodedata

from prisma import Prisma
from prisma.models import OrgMember

from backend.data.db import execute_raw_with_schema

logger = logging.getLogger(__name__)

GENERAL_TEAM_NAME = "General"
PERSONAL_DEFAULT_TEAM_NAME = "Default"


def is_admin(member: OrgMember) -> bool:
    """Whether *member* is an admin of their organization's default team: its
    owner and its admins are."""
    return member.isOwner or member.isAdmin


async def mirror_org_roles(client: Prisma, org_id: str, user_id: str) -> int:
    """Set *user_id*'s roles in every live default team of *org_id* from their
    organization membership, as `is_admin` says, and return how many
    memberships that was. None is logged: everyone in a company is in its
    default team."""
    mirrored = await execute_raw_with_schema(
        _MIRROR_ROLES, org_id, user_id, client=client
    )
    if mirrored == 0:
        logger.warning(
            f"Organization {org_id} has no live default team membership of "
            f"user {user_id} to give their organization role"
        )
    return mirrored


async def name_default_team_general(client: Prisma, org_id: str) -> None:
    """Rename *org_id*'s live default team from "Default" to "General", as the
    organization becomes a company. A default team an admin already renamed
    keeps its name, and so does one whose company already has a team called
    General, in any case or spacing."""
    await execute_raw_with_schema(
        _NAME_GENERAL,
        org_id,
        GENERAL_TEAM_NAME,
        PERSONAL_DEFAULT_TEAM_NAME,
        client=client,
    )


def is_reserved_name(name: str) -> bool:
    """Whether *name* is General's, which a team other than the default one may
    not take: compared without case, surrounding spaces, invisible formatting
    characters or compatibility forms such as full-width letters."""
    return _comparable(name) == _comparable(GENERAL_TEAM_NAME)


def _comparable(name: str) -> str:
    normal = unicodedata.normalize("NFKC", name)
    shown = "".join(char for char in normal if unicodedata.category(char) != "Cf")
    return shown.strip().casefold()


def removal_refusal(team_name: str, is_personal: bool) -> str:
    team = "this team" if is_personal else team_name
    return (
        f"Everyone in the organization is in {team}. To remove this person, "
        "remove them from the organization."
    )


def leave_refusal(team_name: str, is_personal: bool) -> str:
    if is_personal:
        return "You can't leave this team."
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


def rename_refusal(team_name: str, is_personal: bool) -> str:
    if is_personal:
        return "This team's name can't be changed."
    if team_name == GENERAL_TEAM_NAME:
        return (
            f"{GENERAL_TEAM_NAME} is the team everyone in the organization is "
            "in, so its name can't be changed."
        )
    return (
        f"{team_name} is the team everyone in the organization is in, so it can "
        f"only be renamed {GENERAL_TEAM_NAME}."
    )


def general_taken_refusal(other_team_name: str) -> str:
    return (
        f"Another team is already called {other_team_name}. Rename that team "
        f"first, and then this one can be called {GENERAL_TEAM_NAME}."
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

# Any team of the organization counts, an archived one too: archiving renames
# a team with a "[deleted ...]" suffix, so one never matches, and an archived
# team keeps its name under the unique constraint.
_NAME_GENERAL = """
    UPDATE {schema_prefix}"Team" t
    SET "name" = $2, "updatedAt" = now() AT TIME ZONE 'UTC'
    WHERE t."orgId" = $1
      AND t."isDefault"
      AND t."archivedAt" IS NULL
      AND t."name" = $3
      AND NOT EXISTS (
          SELECT 1 FROM {schema_prefix}"Team" g
          WHERE g."orgId" = t."orgId"
            AND lower(btrim(g."name")) = lower($2)
      )
"""
