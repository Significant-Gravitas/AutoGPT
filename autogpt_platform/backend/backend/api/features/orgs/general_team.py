"""A company's default team is General. Everyone in the company is in it, with
their organization role, so nobody leaves it or is removed from it but by
leaving the company, and its roles aren't changed on their own
(`team_db`, `member_removal`). A personal organization's one default team
keeps the name "Default", which nobody sees."""

from prisma import Prisma

from backend.data.db import execute_raw_with_schema

GENERAL_TEAM_NAME = "General"
PERSONAL_DEFAULT_TEAM_NAME = "Default"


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
