"""How many rows a collection, and a user across all of theirs, may still take.

A collection's own count is read under its row lock, so its limit holds exactly;
the user's total is not locked, so concurrent writes to different collections
can pass it by their own rows."""

from typing import Any

from backend.data.db import query_raw_with_schema

from .model import MAX_ROWS, MAX_ROWS_PER_USER, CollectionError


async def user_rows(tx: Any, user_id: str) -> int:
    """The rows in all of the user's collections, from their stored counts."""
    found = await query_raw_with_schema(
        'SELECT coalesce(sum("rowCount"), 0)::int AS n FROM {schema_prefix}"Collection" '
        'WHERE "userId" = $1',
        user_id,
        client=tx,
    )
    return int(found[0]["n"]) if found else 0


def refuse_when_full(name: str, in_collection: int, for_user: int) -> None:
    if in_collection >= MAX_ROWS:
        raise CollectionError(
            f"'{name}' holds the most rows a collection takes ({MAX_ROWS:,})"
        )
    if for_user >= MAX_ROWS_PER_USER:
        raise CollectionError(
            f"Your collections hold the most rows they take together "
            f"({MAX_ROWS_PER_USER:,}); delete some to add more"
        )
