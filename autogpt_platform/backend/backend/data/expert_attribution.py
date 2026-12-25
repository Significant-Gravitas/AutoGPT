from typing import LiteralString, cast

from prisma import Prisma

from backend.data.db import get_database_schema
from backend.data.expert_access import OWNED_ROWS_SQL, team_expert_at_work_where


async def resolve_attributable_expert(
    client: Prisma,
    user_id: str,
    expert_id: str | None,
    *,
    lock_for_update: bool = False,
) -> str | None:
    """Resolve an active, hired expert owned by ``user_id``.

    Durable expert-attributed writes call this inside their transaction with
    ``lock_for_update=True``. The row lock serializes the write against expert
    archival, closing the validation-to-persistence race.
    """
    if not expert_id:
        return None

    schema = get_database_schema()
    schema_prefix = f'"{schema}".' if schema != "public" else ""
    lock_clause = " FOR UPDATE" if lock_for_update else ""
    query = cast(
        LiteralString,
        f"""
        SELECT "id"
        FROM {schema_prefix}"Expert"
        WHERE "id" = $2
          AND {OWNED_ROWS_SQL}
          AND "isTemplate" = FALSE
          AND "isArchived" = FALSE
        {lock_clause}
        """,
    )
    rows = await client.query_raw(
        query,
        user_id,
        expert_id,
    )
    return str(rows[0]["id"]) if rows else None


async def resolve_attributable_team_expert(
    client: Prisma, user_id: str, expert_id: str
) -> str | None:
    """The same for an expert a team owns: one *user_id* may work with now. Its
    row is locked against being archived meanwhile, for a write that attributes
    itself to it; other members' writes don't wait."""
    schema = get_database_schema()
    schema_prefix = f'"{schema}".' if schema != "public" else ""
    query = cast(
        LiteralString,
        f"""SELECT "id" FROM {schema_prefix}"Expert" WHERE "id" = $1 FOR SHARE""",
    )
    await client.query_raw(query, expert_id)
    row = await client.expert.find_first(
        where={"id": expert_id, **team_expert_at_work_where(user_id)}
    )
    return row.id if row else None
