"""Deleted rows, kept whole for ``DELETED_RECORD_DAYS`` with the rows that went with them,
so a restore can bring them back; meanwhile they count toward their collection's
limit. A row's history and notes stay where they are and go when it is purged or
deleted for good."""

from datetime import UTC, datetime, timedelta
from typing import Any

from prisma.models import (
    Collection,
    CollectionDeletedRow,
    CollectionRow,
    CollectionRowChange,
    CollectionRowNote,
)

from backend.data.db import execute_raw_with_schema, query_raw_with_schema, transaction
from backend.util.json import SafeJson

from . import paging, titles
from .model import DELETED_RECORD_DAYS, CollectionError, Writer
from .undo_model import DeletedRow, TrashPage

TRASH_PAGE = 50
PURGE_BATCH = 1_000


async def keep(
    tx: Any,
    rows: list[CollectionRow],
    owners: dict[str, Collection],
    *,
    top_of: dict[str, str],
    incoming: dict[str, list[dict[str, Any]]],
    writer: Writer,
    run_id: str | None,
) -> None:
    """Each row about to be deleted, kept under the row the delete named."""
    await CollectionDeletedRow.prisma(tx).create_many(
        data=[
            {
                "id": row.id,
                "collectionId": row.collectionId,
                "userId": row.userId,
                "topId": top_of.get(row.id, row.id),
                "top": top_of.get(row.id, row.id) == row.id,
                "deletedBy": writer,
                "runId": run_id,
                "rowTitle": titles.row_title(owners[row.collectionId], row),
                "key": row.key,
                "writeId": row.writeId,
                "data": SafeJson(_dict(row.data)),
                "sourceData": SafeJson(_dict(row.sourceData)),
                "pending": SafeJson(_dict(row.pending)),
                "pendingFrom": SafeJson(_dict(row.pendingFrom)),
                "manualFields": list(row.manualFields or []),
                "writtenBy": row.writtenBy,
                "revision": row.revision,
                "createdAt": row.createdAt,
                "updatedAt": row.updatedAt,
                "incoming": SafeJson(incoming.get(row.id, [])),
            }
            for row in rows
            if row.collectionId in owners
        ]
    )


async def page(
    user_id: str, collection_id: str, cursor: str | None, limit: int = TRASH_PAGE
) -> TrashPage:
    """The rows a delete named, newest first, each with how many went with it;
    one past its 30 days is listed until the hourly purge, as it still counts."""
    where: dict[str, Any] = {
        "userId": user_id,
        "collectionId": collection_id,
        "top": True,
    }
    total = await CollectionDeletedRow.prisma().count(where=where)
    if cursor:
        mark = paging.decode_time(cursor)
        where["OR"] = [
            {"deletedAt": {"lt": mark.at}},
            {"deletedAt": mark.at, "id": {"lt": mark.id}},
        ]
    found = await CollectionDeletedRow.prisma().find_many(
        where=where, order=[{"deletedAt": "desc"}, {"id": "desc"}], take=limit + 1
    )
    shown = found[:limit]
    went = await _went_with(user_id, [r.id for r in shown])
    return TrashPage(
        rows=[
            DeletedRow(
                id=r.id,
                title=r.rowTitle,
                deleted_at=r.deletedAt,
                deleted_by=r.deletedBy,
                values=_dict(r.data),
                with_rows=went.get(r.id, 0),
                expires_at=r.deletedAt + timedelta(days=DELETED_RECORD_DAYS),
            )
            for r in shown
        ],
        total=total,
        next_cursor=(
            paging.encode_time(shown[-1].deletedAt, shown[-1].id)
            if len(found) > limit
            else None
        ),
    )


async def batch(tx: Any, user_id: str, row_id: str) -> list[CollectionDeletedRow]:
    """The rows one delete named *row_id* with, top row first and held until the
    transaction ends, so the purge passes them by; refused when it is not kept,
    or not the row the delete named."""
    # Held before it is read, so a purge that took it first has deleted it by then.
    await query_raw_with_schema(
        'SELECT "id" FROM {schema_prefix}"CollectionDeletedRow" WHERE "topId" = $1 '
        'AND "userId" = $2 ORDER BY "id" FOR UPDATE',
        row_id,
        user_id,
        client=tx,
    )
    found = await CollectionDeletedRow.prisma(tx).find_first(
        where={"id": row_id, "userId": user_id}
    )
    if found is None:
        raise CollectionError("That row isn't among your deleted rows any more")
    if not found.top:
        raise CollectionError(
            "That row went with the row it belonged to; restore that one instead"
        )
    rows = await CollectionDeletedRow.prisma(tx).find_many(
        where={"topId": found.id, "userId": user_id}
    )
    return sorted(rows, key=lambda r: r.id != found.id)


async def forget(tx: Any, user_id: str, ids: list[str], *, keep_record: bool) -> None:
    """Deletes kept rows for good, with their history and notes; with
    *keep_record* the record of the deletion stays, no longer naming the row,
    until it expires."""
    if not ids:
        return
    where: dict[str, Any] = {"userId": user_id, "rowId": {"in": ids}}
    if keep_record:
        await CollectionRowChange.prisma(tx).update_many(
            where={**where, "kind": "deleted"}, data={"rowId": None}
        )
    await CollectionRowChange.prisma(tx).delete_many(where=where)
    await CollectionRowNote.prisma(tx).delete_many(
        where={"userId": user_id, "rowId": {"in": ids}}
    )
    await CollectionDeletedRow.prisma(tx).delete_many(
        where={"userId": user_id, "id": {"in": ids}}
    )


async def stand_alone(tx: Any, user_id: str, collection_id: str) -> None:
    """Kept rows elsewhere that went with a row of the collection, each made a
    deleted row of its own, as the collection and its kept rows go."""
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"CollectionDeletedRow" SET "topId" = "id", "top" = true '
        'WHERE "userId" = $1 AND "collectionId" <> $2 AND "topId" IN (SELECT "id" '
        'FROM {schema_prefix}"CollectionDeletedRow" WHERE "collectionId" = $2)',
        user_id,
        collection_id,
        client=tx,
    )


async def purge_collection_trash(now: datetime | None = None) -> int:
    """Rows kept past ``DELETED_RECORD_DAYS``, for every user, deleted for good with their
    history and notes, and the deletion records whose rows are gone; how many."""
    cutoff = (now or datetime.now(UTC)) - timedelta(days=DELETED_RECORD_DAYS)
    purged = 0
    while True:
        # A batch goes whole, and passes by a row whose kept row or collection a
        # restore holds, so the count its delete updates never waits on one.
        async with transaction() as tx:
            expired = await query_raw_with_schema(
                'SELECT d."id" FROM {schema_prefix}"CollectionDeletedRow" d JOIN '
                '{schema_prefix}"Collection" c ON c."id" = d."collectionId" WHERE '
                "d.\"deletedAt\" < ($1::timestamptz AT TIME ZONE 'UTC') "
                "LIMIT $2 FOR UPDATE OF d, c SKIP LOCKED",
                cutoff,
                PURGE_BATCH,
                client=tx,
            )
            if not expired:
                break
            ids = [str(r["id"]) for r in expired]
            await CollectionRowChange.prisma(tx).delete_many(
                where={"rowId": {"in": ids}}
            )
            await CollectionRowNote.prisma(tx).delete_many(where={"rowId": {"in": ids}})
            purged += await CollectionDeletedRow.prisma(tx).delete_many(
                where={"id": {"in": ids}}
            )
    # Records of rows deleted for good, or before rows were kept; the (rowId, at)
    # index serves this.
    await CollectionRowChange.prisma().delete_many(
        where={"rowId": None, "kind": "deleted", "at": {"lt": cutoff}}
    )
    return purged


async def _went_with(user_id: str, top_ids: list[str]) -> dict[str, int]:
    if not top_ids:
        return {}
    counted = await query_raw_with_schema(
        'SELECT "topId" AS top, count(*)::int AS n FROM {schema_prefix}"CollectionDeletedRow" '
        'WHERE "userId" = $1 AND "topId" = ANY($2::text[]) AND NOT "top" GROUP BY 1',
        user_id,
        top_ids,
    )
    return {r["top"]: int(r["n"]) for r in counted}


def _dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}
