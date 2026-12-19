"""Formula fields worked out as each row is written and stored in the row, so
every query, filter, chart and export reads them like any other value; the
rows elsewhere that read a written row are brought up to date in the same
transaction, and a changed formula recomputes its collection in batches."""

import json
import logging
import math
from typing import Any

from prisma.errors import DataError
from prisma.models import Collection, CollectionRow, CollectionRowLink

from backend.data.db import execute_raw_with_schema, query_raw_with_schema, transaction
from backend.data.db_errors import DEADLOCK_DETECTED, sqlstate_of
from backend.data.redis_client import get_redis_async
from backend.util.json import SafeJson

from . import history
from .fields import FieldSet, name_key, stored_fields
from .formula_check import Checked, Rollup, Scope, check_formulas
from .formula_eval import work_out
from .model import CollectionError, FieldType, Writer
from .rule_model import NO_CAUSE, RuleCause

logger = logging.getLogger(__name__)

RECOMPUTE_BATCH = 500
# A recompute renews its claim on the collection each batch; one that died lets
# go after this long.
RECOMPUTE_CLAIM_SECONDS = 120
# Tries at a batch Postgres keeps stopping for a deadlock, before the change fails.
RECOMPUTE_TRIES = 3
# How often a refresh re-reads a row another write keeps changing; after that the
# row's formulas wait for its next write, which works them out again.
REFRESH_TRIES = 3

Row = tuple[str | None, dict[str, Any]]


class Formulas:
    """One write's formulas: each row worked out as it is saved, and the rows
    elsewhere that read the written rows updated once, at the end."""

    def __init__(
        self, tx: Any, user_id: str, collection: Collection, plan: list[Checked]
    ):
        self.tx = tx
        self.user_id = user_id
        self.collection = collection
        self.plan = plan
        self.written: list[tuple[CollectionRow | None, CollectionRow]] = []

    async def row(self, row_id: str | None, data: dict[str, Any]) -> dict[str, Any]:
        if not self.plan:
            return data
        return (
            await work_out_rows(self.tx, self.user_id, self.plan, [(row_id, data)])
        )[0]

    def saved(self, before: CollectionRow | None, after: CollectionRow) -> None:
        self.written.append((before, after))

    async def finish(self, writer: Writer, cause: RuleCause = NO_CAUSE) -> None:
        await refresh_readers(
            self.tx, self.user_id, self.collection, self.written, writer, cause
        )


async def formulas(
    tx: Any, user_id: str, collection: Collection, fields: FieldSet
) -> Formulas:
    return Formulas(
        tx, user_id, collection, await plan_for(tx, user_id, collection, fields)
    )


async def plan_for(
    tx: Any, user_id: str, collection: Collection, fields: FieldSet
) -> list[Checked]:
    """The collection's formulas in the order a row works them out. A formula
    that no longer checks is left as it is rather than failing the write."""
    if not any(f.formula for f in fields.fields):
        return []
    scope = await scope_of(
        tx,
        user_id,
        collection.id,
        collection.name,
        FieldSet(fields.fields),
        collection.organizationId,
    )
    try:
        return check_formulas(scope)
    except CollectionError as e:
        logger.warning(f"Formulas of collection {collection.id} left as they are: {e}")
        return []


async def scope_of(
    tx: Any,
    user_id: str,
    collection_id: str,
    name: str,
    fields: FieldSet,
    organization_id: str,
) -> Scope:
    """What the collection's formulas can read: its *fields* as they will be,
    and the owner's other collections in its organization as stored."""
    owned = await Collection.prisma(tx).find_many(
        where={"userId": user_id, "organizationId": organization_id}
    )
    collections = {c.id: (c.name, FieldSet(stored_fields(c.fields))) for c in owned}
    collections[collection_id] = (name, fields)
    return Scope(collection_id, collections)


async def lock_for_change(
    tx: Any, user_id: str, ref: str, organization_id: str
) -> None:
    """Before a schema change to *ref*: it and the collections whose formulas read
    it, locked in id order, so changes to two that read each other take turns."""
    await lock_schema_changes(tx, user_id)
    found = await query_raw_with_schema(
        'SELECT "id" FROM {schema_prefix}"Collection" '
        'WHERE "userId" = $1 AND "organizationId" = $4 '
        'AND ("id" = $2 OR "nameKey" = $3) '
        'ORDER BY ("id" = $2) DESC LIMIT 1',
        user_id,
        ref,
        name_key(ref),
        organization_id,
        client=tx,
    )
    if not found:
        return
    target = found[0]["id"]
    readers = {reader.id for reader in await readers_of(tx, user_id, target)}
    for collection_id in sorted(readers | {target}):
        await _lock(tx, user_id, collection_id)


async def lock_schema_changes(tx: Any, user_id: str) -> None:
    """One owner's schema changes, and new collections with formulas, take turns,
    so none adds a reader to a collection another is changing."""
    await execute_raw_with_schema(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"collection-schema:{user_id}",
        client=tx,
    )


async def check_change(
    tx: Any,
    user_id: str,
    collection_id: str,
    name: str,
    fields: FieldSet,
    organization_id: str,
) -> None:
    """*fields* checked as the collection's next shape: its own formulas, which
    takes each formula field's type and reads from its expression, and the
    formulas of the collections that read it, which must still hold. A reader's
    formula whose type moves with the change is saved with its new type."""
    check_formulas(
        await scope_of(tx, user_id, collection_id, name, fields, organization_id)
    )
    for reader in await readers_of(tx, user_id, collection_id):
        if reader.id == collection_id:
            continue
        reading = FieldSet(stored_fields(reader.fields))
        before = _formula_types(reading)
        scope = await scope_of(
            tx, user_id, reader.id, reader.name, reading, reader.organizationId
        )
        scope.collections[collection_id] = (name, FieldSet(fields.fields))
        try:
            check_formulas(scope)
        except CollectionError as e:
            raise CollectionError(f"'{reader.name}' reads this collection. {e}") from e
        if _formula_types(reading) != before:
            await _save_reader(tx, user_id, reader, reading)


async def readers_of(tx: Any, user_id: str, collection_id: str) -> list[Collection]:
    """The owner's collections with a formula that reads *collection_id*."""
    found = await query_raw_with_schema(
        'SELECT "id" FROM {schema_prefix}"Collection" '
        'WHERE "userId" = $1 AND "fields" @> $2::jsonb',
        user_id,
        json.dumps([{"reads": [collection_id]}]),
        client=tx,
    )
    if not found:
        return []
    return await Collection.prisma(tx).find_many(
        where={"id": {"in": [r["id"] for r in found]}, "userId": user_id}
    )


async def work_out_rows(
    tx: Any, user_id: str, plan: list[Checked], rows: list[Row]
) -> list[dict[str, Any]]:
    """Each row's data with its formula fields worked out, in *plan*'s order."""
    hops = await _hop_values(tx, user_id, plan, rows)
    rollups = await _rollup_values(tx, plan, [rid for rid, _ in rows if rid])
    empty = _no_children(plan)
    worked: list[dict[str, Any]] = []
    for index, (row_id, data) in enumerate(rows):
        values = dict(data)
        for checked in plan:
            value = work_out(
                checked,
                values,
                hops.get(index, {}),
                rollups.get(row_id, empty) if row_id else empty,
            )
            if value is None:
                values.pop(checked.field, None)
            else:
                values[checked.field] = value
        worked.append(values)
    return worked


async def refresh_readers(
    tx: Any,
    user_id: str,
    collection: Collection,
    written: list[tuple[CollectionRow | None, CollectionRow]],
    writer: Writer,
    cause: RuleCause,
) -> None:
    """The rows that read the written rows worked out again: those a written row
    links to, through a roll-up, and those linking to one, through a lookup. They
    read only values a row works out from itself, so their own change is read by
    no other row and nothing cascades."""
    if not written:
        return
    readers = await readers_of(tx, user_id, collection.id)
    if not readers:
        return
    links = FieldSet(stored_fields(collection.fields)).links()
    written_ids = list({after.id for _, after in written})
    for reader in readers:
        plan = await plan_for(
            tx, user_id, reader, FieldSet(stored_fields(reader.fields))
        )
        rolled = {r.link for c in plan for r in c.rollups if r.source == collection.id}
        rolling_up = {
            target
            for link in links
            if link.target == reader.id and link.name in rolled
            for before, after in written
            for row in (before, after)
            if row is not None
            for target in _as_list(_data(row).get(link.name))
        }
        pointing = await CollectionRowLink.prisma(tx).find_many(
            where={"fromCollectionId": reader.id, "toRowId": {"in": written_ids}}
        )
        looking_up = {link.fromRowId for link in pointing}
        await refresh_reading(
            tx, user_id, reader, rolling_up, looking_up, writer=writer, cause=cause
        )


async def refresh_reading(
    tx: Any,
    user_id: str,
    collection: Collection,
    rolling_up: set[str],
    looking_up: set[str],
    *,
    writer: Writer,
    cause: RuleCause,
) -> None:
    """*collection*'s rows worked out again after a write to rows they read. A
    changed roll-up can start the row's rules; a looked-up value starts none."""
    if rolling_up:
        await refresh_rows(
            tx, user_id, collection, sorted(rolling_up), writer=writer, cause=cause
        )
    if looking_up - rolling_up:
        await refresh_rows(
            tx,
            user_id,
            collection,
            sorted(looking_up - rolling_up),
            writer=writer,
            cause=cause.model_copy(update={"quiet": True, "looked_up": True}),
        )


async def refresh_rows(
    tx: Any,
    user_id: str,
    collection: Collection,
    row_ids: list[str],
    *,
    writer: Writer,
    cause: RuleCause = NO_CAUSE,
    record: bool = True,
) -> None:
    """The formulas of *row_ids* worked out again, and each change saved. Only the
    formula fields are written, and only over the revision read, so a row another
    write changed meanwhile is read and worked out again."""
    plan = await plan_for(
        tx, user_id, collection, FieldSet(stored_fields(collection.fields))
    )
    shared = False
    pending = row_ids
    for _ in range(REFRESH_TRIES):
        if not plan:
            return
        changed = await _changed_rows(tx, user_id, collection.id, plan, pending)
        if changed and not shared:
            # Shared from the first save, before any of its rows is locked: a formula
            # change or recompute of it waits, or has committed and is read here.
            locked = await _share(tx, user_id, collection.id)
            if locked is None:
                return
            collection, shared = locked, True
            # Planned and worked out again under it: a schema change the first read
            # missed, here or in a collection the formulas read, is in what it saves.
            plan = await plan_for(
                tx, user_id, collection, FieldSet(stored_fields(collection.fields))
            )
            if not plan:
                return
            changed = await _changed_rows(tx, user_id, collection.id, plan, pending)
        pending = []
        for row, data in changed:
            updated = await _write_formulas(tx, row, data, plan)
            if updated is None:
                pending.append(row.id)
            elif record:
                await history.computed(tx, row, updated, collection, writer, cause)
        if not pending:
            return
    logger.warning(
        f"Formulas of {len(pending)} rows in collection {collection.id} left to "
        f"their next write: each changed {REFRESH_TRIES} times under the refresh"
    )


async def _changed_rows(
    tx: Any, user_id: str, collection_id: str, plan: list[Checked], ids: list[str]
) -> list[tuple[CollectionRow, dict[str, Any]]]:
    rows = await CollectionRow.prisma(tx).find_many(
        where={"id": {"in": ids}, "collectionId": collection_id}
    )
    worked = await work_out_rows(tx, user_id, plan, [(r.id, _data(r)) for r in rows])
    return [
        (row, data) for row, data in zip(rows, worked) if _differs(data, _data(row))
    ]


async def _write_formulas(
    tx: Any, row: CollectionRow, data: dict[str, Any], plan: list[Checked]
) -> CollectionRow | None:
    """*row*'s formula fields set as in *data*, while it is still the revision
    read; None when another write changed it first."""
    names = [checked.field for checked in plan]
    written = await query_raw_with_schema(
        'UPDATE {schema_prefix}"CollectionRow" SET "data" = ("data" - ARRAY('
        "SELECT jsonb_array_elements_text($3::jsonb))) || $4::jsonb, "
        '"revision" = "revision" + 1, '
        "\"updatedAt\" = now() AT TIME ZONE 'UTC' "
        'WHERE "id" = $1 AND "revision" = $2 RETURNING "id"',
        row.id,
        row.revision,
        json.dumps([name for name in names if name not in data]),
        json.dumps({name: data[name] for name in names if name in data}),
        client=tx,
    )
    if not written:
        return None
    return await CollectionRow.prisma(tx).find_unique(where={"id": row.id})


async def recompute(user_id: str, collection_id: str) -> None:
    """Every row's formulas worked out again, RECOMPUTE_BATCH rows to a
    transaction, then the same for the collections that read this one. The
    collection says it is recomputing until the last batch is in. No history
    is recorded and no rule fires: the owner changed a formula, not a row."""
    await _recompute_batches(user_id, collection_id)
    async with transaction() as tx:
        readers = await readers_of(tx, user_id, collection_id)
    for reader in readers:
        if reader.id != collection_id:
            await _recompute_batches(user_id, reader.id)


def formulas_moved(before: Collection, after: Collection) -> bool:
    """Whether a field's type or formula differs, so a stored formula value can."""
    return _shapes(before) != _shapes(after)


def _shapes(collection: Collection) -> dict[str, tuple[Any, Any]]:
    return {
        field.name: (field.type, field.formula)
        for field in stored_fields(collection.fields)
    }


async def claim_recompute(collection: Collection) -> None:
    """One recompute of a collection at a time: refused while another runs."""
    redis = await get_redis_async()
    claimed = await redis.set(
        _claim_key(collection.id), "1", nx=True, ex=RECOMPUTE_CLAIM_SECONDS
    )
    if not claimed:
        raise CollectionError(
            f"'{collection.name}' is still working out its formulas; change it "
            "again when that's done"
        )


async def release_recompute(collection_id: str) -> None:
    redis = await get_redis_async()
    await redis.delete(_claim_key(collection_id))


def _claim_key(collection_id: str) -> str:
    return f"collection:recompute:{collection_id}"


async def _recompute_batches(user_id: str, collection_id: str) -> None:
    redis = await get_redis_async()
    await _set_recomputing(collection_id, True)
    try:
        after: str | None = ""
        tried = 0
        while after is not None:
            await redis.set(_claim_key(collection_id), "1", ex=RECOMPUTE_CLAIM_SECONDS)
            try:
                after = await _recompute_batch(user_id, collection_id, after)
                tried = 0
            except DataError as e:
                # Two collections that read each other, recomputed at once, each share
                # the other before their own lock: no order prevents it, so try again.
                tried += 1
                if sqlstate_of(e) != DEADLOCK_DETECTED:
                    raise
                if tried == RECOMPUTE_TRIES:
                    logger.error(
                        "A formula recompute batch deadlocked on every try",
                        extra={"collection_id": collection_id, "tries": tried},
                    )
                    raise
    finally:
        await _set_recomputing(collection_id, False)
        await release_recompute(collection_id)


async def _recompute_batch(user_id: str, collection_id: str, after: str) -> str | None:
    """One batch from the row after *after*; the last id done, or None at the end."""
    async with transaction() as tx:
        # Before its own lock, so a write in flight to a collection it reads commits
        # first and is read here; the other order deadlocks with that write's refresh.
        await _share_read(tx, user_id, collection_id)
        collection = await _lock(tx, user_id, collection_id)
        if collection is None:
            return None
        fields = FieldSet(stored_fields(collection.fields))
        plan = await plan_for(tx, user_id, collection, fields)
        rows = await CollectionRow.prisma(tx).find_many(
            where={"collectionId": collection_id, "id": {"gt": after}},
            order={"id": "asc"},
            take=RECOMPUTE_BATCH,
        )
        if not rows:
            return None
        worked = await work_out_rows(
            tx, user_id, plan, [(r.id, _data(r)) for r in rows]
        )
        changed = [
            {"id": row.id, "data": data}
            for row, data in zip(rows, worked)
            if _differs(data, _data(row))
        ]
        if changed:
            await execute_raw_with_schema(
                'UPDATE {schema_prefix}"CollectionRow" AS r SET "data" = v."data" '
                "FROM jsonb_to_recordset($2::jsonb) AS v(id text, data jsonb) "
                'WHERE r."id" = v."id" AND r."collectionId" = $1',
                collection_id,
                json.dumps(changed),
                client=tx,
            )
        return rows[-1].id if len(rows) == RECOMPUTE_BATCH else None


def _differs(worked: dict[str, Any], stored: dict[str, Any]) -> bool:
    # 1 == True in Python, but a checkbox stores true and a number 1.
    return worked != stored or any(
        isinstance(value, bool) != isinstance(stored[name], bool)
        for name, value in worked.items()
    )


async def _lock(tx: Any, user_id: str, collection_id: str) -> Collection | None:
    found = await query_raw_with_schema(
        'SELECT "id" FROM {schema_prefix}"Collection" '
        'WHERE "id" = $1 AND "userId" = $2 FOR UPDATE',
        collection_id,
        user_id,
        client=tx,
    )
    if not found:
        return None
    return await Collection.prisma(tx).find_unique(where={"id": collection_id})


async def _share_read(tx: Any, user_id: str, collection_id: str) -> None:
    """The collections *collection_id*'s formulas read, other than itself, shared."""
    found = await Collection.prisma(tx).find_first(
        where={"id": collection_id, "userId": user_id}
    )
    fields = stored_fields(found.fields) if found else []
    read = sorted({r for f in fields for r in f.reads if r != collection_id})
    if read:
        await query_raw_with_schema(
            'SELECT "id" FROM {schema_prefix}"Collection" '
            'WHERE "id" = ANY($1::text[]) AND "userId" = $2 ORDER BY "id" FOR KEY SHARE',
            read,
            user_id,
            client=tx,
        )


async def _share(tx: Any, user_id: str, collection_id: str) -> Collection | None:
    # The lock a history row's foreign key takes: it waits only for a FOR UPDATE.
    found = await query_raw_with_schema(
        'SELECT "id" FROM {schema_prefix}"Collection" '
        'WHERE "id" = $1 AND "userId" = $2 FOR KEY SHARE',
        collection_id,
        user_id,
        client=tx,
    )
    if not found:
        return None
    return await Collection.prisma(tx).find_unique(where={"id": collection_id})


async def _save_reader(
    tx: Any, user_id: str, reader: Collection, fields: FieldSet
) -> None:
    # Held already by lock_for_change, or a collection made since, which nothing
    # holding it can be waiting on this change for.
    await _lock(tx, user_id, reader.id)
    await Collection.prisma(tx).update(
        where={"id": reader.id},
        data={
            "fields": SafeJson([f.model_dump(mode="json") for f in fields.fields]),
            "revision": {"increment": 1},
        },
    )


def _formula_types(fields: FieldSet) -> dict[str, FieldType]:
    return {f.name: f.type for f in fields.fields if f.formula}


async def _set_recomputing(collection_id: str, on: bool) -> None:
    await Collection.prisma().update_many(
        where={"id": collection_id}, data={"recomputing": on}
    )


async def _hop_values(
    tx: Any, user_id: str, plan: list[Checked], rows: list[Row]
) -> dict[int, dict[tuple[str, str], Any]]:
    hops = {hop for checked in plan for hop in checked.hops}
    if not hops:
        return {}
    first = {
        (index, link): ids[0]
        for index, (_, data) in enumerate(rows)
        for link in {link for link, _ in hops}
        if (ids := _as_list(data.get(link)))
    }
    if not first:
        return {}
    targets = await CollectionRow.prisma(tx).find_many(
        where={"id": {"in": list(set(first.values()))}, "userId": user_id}
    )
    by_id = {target.id: _data(target) for target in targets}
    out: dict[int, dict[tuple[str, str], Any]] = {}
    for (index, link), target_id in first.items():
        target = by_id.get(target_id, {})
        for hop_link, field in hops:
            if hop_link == link:
                out.setdefault(index, {})[(link, field)] = target.get(field)
    return out


async def _rollup_values(
    tx: Any, plan: list[Checked], row_ids: list[str]
) -> dict[str, dict[str, Any]]:
    """Per row, each roll-up over the rows linking to it: one query per roll-up."""
    rollups = {r.key: r for checked in plan for r in checked.rollups}
    if not rollups or not row_ids:
        return {}
    out = {row_id: _no_children(plan) for row_id in row_ids}
    for rollup in rollups.values():
        found = await query_raw_with_schema(
            'SELECT l."toRowId" AS "rowId", '
            f'{_aggregate(rollup)} AS "value" '
            'FROM {schema_prefix}"CollectionRowLink" l '
            'JOIN {schema_prefix}"CollectionRow" r ON r."id" = l."fromRowId" '
            'WHERE l."fromCollectionId" = $1 AND l."field" = $2 '
            'AND l."toRowId" IN (SELECT jsonb_array_elements_text($3::jsonb)) '
            'GROUP BY l."toRowId"',
            rollup.source,
            rollup.link,
            json.dumps(row_ids),
            rollup.field or "",
            client=tx,
        )
        for result in found:
            out[result["rowId"]][rollup.key] = _rollup_value(rollup, result["value"])
    return out


def _rollup_value(rollup: Rollup, value: Any) -> Any:
    if value is None or rollup.type is FieldType.DATE:
        return value
    if rollup.fn == "count":
        return int(value)
    # A numeric sum can pass a float's range, which no formula can take.
    number = float(value)
    return number if math.isfinite(number) else None


def _aggregate(rollup: Rollup) -> str:
    if rollup.fn == "count":
        return "COUNT(*)"
    cell = 'r."data" -> $4'
    if rollup.type is FieldType.CHECKBOX:
        return f"SUM(CASE WHEN {cell} = 'true'::jsonb THEN 1 ELSE 0 END)"
    if rollup.type is FieldType.DATE:
        value = f"CASE WHEN jsonb_typeof({cell}) = 'string' THEN r.\"data\" ->> $4 END"
    else:
        # Numeric: a cell keeps every digit of a whole number, past a float's range.
        value = (
            f"CASE WHEN jsonb_typeof({cell}) = 'number' "
            f'THEN (r."data" ->> $4)::numeric END'
        )
    fn = {"sum": "SUM", "average": "AVG", "min": "MIN", "max": "MAX"}[rollup.fn]
    total = f"{fn}({value})"
    return f"COALESCE({total}, 0)" if rollup.fn == "sum" else total


def _no_children(plan: list[Checked]) -> dict[str, Any]:
    """A row nothing links to yet: sums and counts are 0, the rest empty."""
    return {
        r.key: 0 if r.fn in ("sum", "count") else None
        for checked in plan
        for r in checked.rollups
    }


def _data(row: CollectionRow) -> dict[str, Any]:
    return dict(row.data) if isinstance(row.data, dict) else {}


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    return (
        [v for v in value if isinstance(v, str)]
        if isinstance(value, list)
        else ([value] if isinstance(value, str) else [])
    )
