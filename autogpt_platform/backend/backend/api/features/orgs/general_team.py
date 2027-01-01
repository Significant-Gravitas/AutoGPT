"""A company's default team is General. Everyone in the company is in it, with
their organization role, so nobody leaves it or is removed from it but by
leaving the company, and its roles aren't changed on their own
(`team_db`, `member_removal`). A personal organization's one default team
keeps the name "Default", which nobody sees.

The roles mirror the organization's at every write that sets them: the
organization's owner and admins are the default team's admins, and its billing
managers its billing managers (`is_admin`, `mirror_org_roles`, and migration
`20261222120201_general_team`). A personal organization that
becomes a company may have members from before this rule: the conversion puts
them all in the default team and gives them their roles there
(`add_to_default_teams`).

The name General is the default team's alone: no other team takes it, in any
case or spacing (`is_reserved_name`). A company's default team can be renamed
only to General, in any such spelling, which is saved as General; so one left
on "Default" beside another team called General gets the name once that team
is renamed. A personal organization's can't be renamed."""

import logging
import re
import unicodedata

from prisma import Prisma
from prisma.models import OrgMember

from backend.data.db import execute_raw_with_schema, query_raw_with_schema
from backend.data.team_names import GENERAL_TEAM_NAME, PERSONAL_DEFAULT_TEAM_NAME
from backend.util.invisible_characters import INVISIBLE_CHARACTERS

logger = logging.getLogger(__name__)

# How a team's name is compared with General: the same way here
# (`is_reserved_name`) as in the SQL that renames a default team General
# (`_NAME_GENERAL`, and migration `20261222120201_general_team`, which spells
# out the same two values below):
# 1. in NFKC, which turns full-width letters and the like into plain ones;
# 2. without `INVISIBLE_CHARACTERS`;
# 3. without the spaces around it: the other characters `str.isspace` names
#    that NFKC keeps, so stripping them after the first two steps strips what
#    `strip()` would;
# 4. case-folded: `casefold` here, `lower` in SQL, which agree for any name that
#    could equal General after NFKC.
# NFKC follows each side's own Unicode tables, Python's and PostgreSQL's, which
# differ only in characters added since the older of the two.
SPACES = " \u1680\u2028\u2029"
_INVISIBLE = re.compile(INVISIBLE_CHARACTERS)


def is_admin(member: OrgMember) -> bool:
    """Whether *member* is an admin of their organization's default team: its
    owner and its admins are."""
    return member.isOwner or member.isAdmin


async def mirror_org_roles(client: Prisma, org_id: str, user_ids: list[str]) -> int:
    """Set each of *user_ids*' roles in every live default team of *org_id*
    from their organization membership, as `is_admin` says, in one statement,
    and return how many memberships that was. Everyone in a company is in its
    default team, so one of them with no membership there is logged. A
    personal organization's members from before that rule may have none."""
    rows = await query_raw_with_schema(_MIRROR_ROLES, org_id, user_ids, client=client)
    missing = sorted(set(user_ids) - {row["userId"] for row in rows})
    if missing and not await is_personal_org(client, org_id):
        for user_id in missing:
            logger.warning(
                f"Organization {org_id} has no live default team membership of "
                f"user {user_id} to give their organization role"
            )
    return len(rows)


async def add_to_default_teams(client: Prisma, org_id: str, user_ids: list[str]) -> int:
    """Put each of *user_ids* who is active in *org_id* in each of its live
    default teams they have no membership of, with their organization role
    (`is_admin`), in one statement; how many memberships that was."""
    return await execute_raw_with_schema(
        _ADD_TO_DEFAULT_TEAMS, org_id, user_ids, client=client
    )


async def is_personal_org(client: Prisma, org_id: str) -> bool:
    """Whether *org_id* is a personal organization, read through *client*."""
    org = await client.organization.find_unique(where={"id": org_id})
    return org is not None and org.isPersonal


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
        INVISIBLE_CHARACTERS,
        SPACES,
        client=client,
    )


def is_reserved_name(name: str) -> bool:
    """Whether *name* is General's, which a team other than the default one may
    not take: compared as `INVISIBLE_CHARACTERS` says, without case, surrounding
    spaces, invisible characters or compatibility forms such as
    full-width letters."""
    return _comparable(name) == _comparable(GENERAL_TEAM_NAME)


def _comparable(name: str) -> str:
    return _readable(name).casefold()


def _readable(name: str) -> str:
    """*name* as `is_reserved_name` compares it, but with its case: in NFKC,
    without invisible characters or the spaces around it."""
    normal = unicodedata.normalize("NFKC", name)
    return _INVISIBLE.sub("", normal).strip(SPACES)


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


def roles_refusal(team_name: str, is_personal: bool) -> str:
    team = "This team" if is_personal else team_name
    return (
        f"{team}'s roles follow the organization's. Change the person's "
        "organization role instead."
    )


def add_refusal(team_name: str, is_personal: bool) -> str:
    team = "this team" if is_personal else team_name
    return (
        f"Everyone in the organization is in {team} already, with their "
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
    """Names the other team as it reads, without the invisible characters or
    the full-width letters its stored name may have."""
    return (
        f'Another team is already called "{_readable(other_team_name)}". Rename '
        f"that team first, and then this one can be called {GENERAL_TEAM_NAME}."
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
      AND m."userId" = ANY($2::text[])
      AND o."orgId" = t."orgId"
      AND o."userId" = m."userId"
    RETURNING m."userId"
"""

_ADD_TO_DEFAULT_TEAMS = """
    INSERT INTO {schema_prefix}"TeamMember"
        ("id", "teamId", "userId", "isAdmin", "isBillingManager", "status",
         "updatedAt")
    SELECT
        gen_random_uuid()::text,
        t."id",
        o."userId",
        o."isOwner" OR o."isAdmin",
        o."isBillingManager",
        'ACTIVE'::{schema_prefix}"OrgMemberStatus",
        now() AT TIME ZONE 'UTC'
    FROM {schema_prefix}"Team" t
    JOIN {schema_prefix}"OrgMember" o ON o."orgId" = t."orgId"
    WHERE t."orgId" = $1
      AND t."isDefault"
      AND t."archivedAt" IS NULL
      AND o."userId" = ANY($2::text[])
      AND o."status" = 'ACTIVE'
      AND NOT EXISTS (
          SELECT 1 FROM {schema_prefix}"TeamMember" m
          WHERE m."teamId" = t."id" AND m."userId" = o."userId"
      )
"""

# Any team of the organization counts, an archived one too: archiving renames
# a team with a "[deleted ...]" suffix, so one never matches, and an archived
# team keeps its name under the unique constraint. The name is compared as
# `is_reserved_name` compares it, and as the three statements of migration
# `20261222120201_general_team` that compare one do.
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
            AND lower(btrim(regexp_replace(normalize(g."name", NFKC), $4, '', 'g'), $5))
                = lower($2)
      )
"""
