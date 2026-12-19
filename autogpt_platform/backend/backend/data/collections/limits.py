"""How many rows a collection, and a user across all of theirs, may still take.
Deleted rows still kept count, so a deleted row's space is free once it is
deleted for good or its 30 days are up.

A collection's own count is read under its row lock, so its limit holds exactly;
the user's total is not locked, so concurrent writes to different collections
can pass it by their own rows."""

from typing import Any

from prisma.models import Collection

from backend.data.db import query_raw_with_schema

from .model import MAX_ROWS, MAX_ROWS_PER_USER, CollectionFullError


async def user_rows(tx: Any, user_id: str) -> int:
    """The rows in all of the user's collections, kept ones included, from their
    stored counts."""
    found = await query_raw_with_schema(
        'SELECT coalesce(sum("rowCount" + "trashCount"), 0)::int AS n '
        'FROM {schema_prefix}"Collection" WHERE "userId" = $1',
        user_id,
        client=tx,
    )
    return int(found[0]["n"]) if found else 0


def held(collection: Collection) -> int:
    """The collection's rows, and the deleted ones it still keeps."""
    return collection.rowCount + collection.trashCount


def refuse_when_full(name: str, in_collection: int, for_user: int) -> None:
    if in_collection >= MAX_ROWS:
        raise CollectionFullError(
            f"'{name}' holds the most rows a collection takes ({MAX_ROWS:,}), "
            "counting the rows deleted in the last 30 days; delete some of those "
            "for good to add more"
        )
    if for_user >= MAX_ROWS_PER_USER:
        raise CollectionFullError(
            f"Your collections hold the most rows they take together "
            f"({MAX_ROWS_PER_USER:,}), counting the rows deleted in the last 30 "
            "days; delete some for good to add more"
        )
