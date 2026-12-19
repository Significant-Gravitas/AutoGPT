"""The collection store. Every function takes the owner, and a collection or
row that is not theirs answers as if it did not exist.

Each write runs in one transaction holding the collection's row lock, so
parallel writers to one collection take turns: two upserts of one key make one
row, and parallel adds cannot pass the row limit together.
"""

import asyncio
import logging
import uuid
from datetime import date, datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from prisma.errors import DataError
from prisma.models import Collection, CollectionRow

from backend.data.db import query_raw_with_schema, transaction
from backend.data.db_errors import DEADLOCK_DETECTED, sqlstate_of
from backend.data.user import get_user_by_id
from backend.data.workspace_scope import WorkspaceScope, resolve_expert_workspace_scope
from backend.util.json import SafeJson
from backend.util.timezone_utils import get_user_timezone_or_utc

from . import (
    computed,
    files,
    history,
    history_list,
    limits,
    links,
    notes,
    paging,
    restore,
    rules,
    titles,
    trash,
    undo,
    views,
)
from .fields import (
    FieldSet,
    check_field_name,
    check_key_field,
    check_row_size,
    coerce,
    key_text,
    name_key,
    stored_fields,
)
from .merge import (
    HeldBy,
    RowState,
    accept_pending,
    automated_write,
    keep_mine,
    new_row,
    person_edit,
)
from .model import (
    MAX_CHANGES_PER_ROW,
    MAX_COLLECTIONS_PER_USER,
    MAX_GROUPS,
    MAX_NAME_CHARS,
    MAX_NOTES_PER_ROW,
    OWNER,
    Aggregate,
    Bucket,
    ChangeKind,
    CollectionError,
    CollectionField,
    CollectionInfo,
    CollectionNotFoundError,
    CollectionRowRecord,
    Condition,
    FieldSpec,
    FieldType,
    GroupValue,
    HeldFrom,
    LinkRef,
    RelatedRows,
    RowChange,
    RowDetail,
    RowNote,
    RowNotFoundError,
    RowPage,
    RowQuery,
    StaleRowError,
    Writer,
    WriteResult,
    expert_of,
)
from .query import (
    RELATIVE_OPS,
    Params,
    aggregate_expr,
    group_expr,
    order_clause,
    sort_expr,
    where_clause,
    where_conditions,
)
from .rule_model import NO_CAUSE, TAKE_BACK, RuleCause
from .schema import SchemaChange, apply_schema_change
from .undo_model import (
    MAX_HISTORY_PAGE,
    HistoryPage,
    PutBackResult,
    RestoreResult,
    RunWrites,
    TrashPage,
    UndoResult,
)
from .writers import name_held
from .zones import owner_zone

TITLE_RESULTS = 10
# Rows listed per collection that links to a row.
RELATED_ROWS = 20
MAX_ACTIVITY = 30
# Tries at a schema change Postgres keeps stopping for a deadlock with a recompute.
SCHEMA_CHANGE_TRIES = 3
# Tries at a write Postgres keeps stopping for a deadlock with another write.
WRITE_TRIES = 3

logger = logging.getLogger(__name__)


async def list_collections(
    user_id: str, *, organization_id: str
) -> list[CollectionInfo]:
    rows = await Collection.prisma().find_many(
        where={"userId": user_id, "organizationId": organization_id},
        order={"updatedAt": "desc"},
        take=MAX_COLLECTIONS_PER_USER,
    )
    return [_info(row, row.rowCount) for row in rows]


async def get_collection(
    user_id: str, ref: str, *, organization_id: str
) -> CollectionInfo | None:
    """The user's collection by id, or by name without case."""
    row = await _find(user_id, ref, organization_id=organization_id)
    if row is None:
        return None
    return _info(row, row.rowCount)


async def create_collection(
    user_id: str,
    name: str,
    fields: list[FieldSpec],
    key_field: str | None = None,
    *,
    writer: Writer,
    organization_id: str,
    team_id: str | None = None,
) -> CollectionInfo:
    async with transaction() as tx:
        row = await _create(
            tx,
            user_id,
            name,
            fields,
            key_field,
            outside=writer != OWNER,
            organization_id=organization_id,
            team_id=team_id,
        )
    return _info(row, 0)


async def write_rows(
    user_id: str,
    collection: str,
    rows: list[dict[str, Any]],
    *,
    writer: Writer,
    match_on_key: bool = False,
    write_id: str | None = None,
    create: bool = True,
    create_missing_links: bool = False,
    run: str | None = None,
    session: str | None = None,
    expert: str | None = None,
    organization_id: str,
    team_id: str | None = None,
) -> WriteResult:
    """Add *rows*, or with *match_on_key* update the row each key names and
    add the rest. A field no row had before is added with an inferred type;
    *write_id* makes a retried add of a keyless row a no-op. A link names a
    row by key or id; with *create_missing_links* a key no row has is added.
    *run* is the workflow run writing, so a rule's run is known by its writes;
    *session* is the chat writing, for Otto and experts, and *expert* the expert
    whose workflow writes, whose file scope a new file is checked against."""
    zone = await owner_zone(user_id)
    scope = await _file_scope(user_id, expert or expert_of(writer), session)
    tried = 0
    while True:
        tried += 1
        try:
            async with transaction() as tx:
                locked = await _lock(
                    tx,
                    user_id,
                    collection,
                    create=create,
                    writer=writer,
                    organization_id=organization_id,
                    team_id=team_id,
                )
                cause = await rules.cause_of_write(tx, user_id, run, session)
                fields = FieldSet(_fields(locked), zone=zone)
                formulas = await computed.formulas(tx, user_id, locked, fields)
                key_field = _key_field(fields, locked.keyField)
                if match_on_key and key_field is None:
                    raise CollectionError(
                        f"'{locked.name}' has no key field to match on; give it one, or add "
                        "without matching"
                    )
                count, held = locked.rowCount, limits.held(locked)
                total = await limits.user_rows(tx, user_id)
                result = WriteResult(collection=_info(locked, count), rows=[])
                written: list[CollectionRow] = []
                for index, raw in enumerate(rows):
                    values = fields.coerce_row(raw, grow=True)
                    key = key_text(values.get(key_field)) if key_field else None
                    step = (
                        f"{write_id}#{index}"
                        if write_id and len(rows) > 1
                        else write_id
                    )
                    existing = await _existing(
                        tx, locked.id, key, None if key else step
                    )
                    # The same step's row is its own retry: a redispatch or a client retry.
                    if existing is not None and (
                        key is None or (step is not None and existing.writeId == step)
                    ):
                        written.append(existing)
                        continue
                    values = await links.resolve(
                        tx,
                        locked,
                        fields,
                        values,
                        writer=writer,
                        row_id=existing.id if existing else None,
                        create_missing=create_missing_links,
                        cause=cause,
                    )
                    if create_missing_links and fields.links():
                        # A row a missing link added counts too, here or elsewhere.
                        now = await Collection.prisma(tx).find_unique(
                            where={"id": locked.id}
                        )
                        if now is not None:
                            count, held = now.rowCount, limits.held(now)
                        total = await limits.user_rows(tx, user_id)
                    values = await files.resolve(
                        tx,
                        user_id,
                        fields,
                        values,
                        _as_dict(existing.data) if existing else None,
                        scope,
                    )
                    if existing is not None:
                        if not match_on_key:
                            raise CollectionError(
                                f"A row with {key_field} '{key}' exists; match on key to update it"
                            )
                        merged = automated_write(
                            _state(existing), values, _by(writer, cause)
                        )
                        for name in merged.held:
                            result.held[name] = result.held.get(name, 0) + 1
                        saved = (
                            await _save(
                                tx,
                                locked,
                                existing,
                                merged.state,
                                writer,
                                fields,
                                key=key,
                                cause=cause,
                                formulas=formulas,
                            )
                            if merged.changed
                            else existing
                        )
                        result.updated += int(merged.changed)
                        written.append(saved)
                        continue
                    limits.refuse_when_full(locked.name, held, total)
                    created = await _insert(
                        tx,
                        locked,
                        new_row(values, by_person=False),
                        writer,
                        fields,
                        key,
                        step,
                        cause=cause,
                        formulas=formulas,
                    )
                    count += 1
                    held += 1
                    total += 1
                    result.added += 1
                    written.append(created)
                await formulas.finish(writer, cause)
                locked = await _store_fields(tx, locked, fields)
        except DataError as e:
            # A write locks its own collection before those it adds rows to, so two
            # writes can wait on each other's; a fresh transaction goes after.
            if sqlstate_of(e) != DEADLOCK_DETECTED:
                raise
            if tried == WRITE_TRIES:
                logger.error(
                    "A collection write deadlocked on every try",
                    extra={"user_id": user_id, "tries": tried},
                )
                raise
            continue
        result.collection = _info(locked, count)
        result.rows = await _with_links(user_id, written, fields.fields)
        return result


async def update_row(
    user_id: str,
    collection: str,
    values: dict[str, Any],
    *,
    writer: Writer,
    key: str | None = None,
    row_id: str | None = None,
    run: str | None = None,
    session: str | None = None,
    expert: str | None = None,
    organization_id: str,
) -> CollectionRowRecord:
    """An automated change to the named fields of one row, found by key or id;
    *expert* as for write_rows."""
    zone = await owner_zone(user_id)
    scope = await _file_scope(user_id, expert or expert_of(writer), session)
    async with transaction() as tx:
        locked = await _lock(
            tx, user_id, collection, create=False, organization_id=organization_id
        )
        cause = await rules.cause_of_write(tx, user_id, run, session)
        fields = FieldSet(_fields(locked), zone=zone)
        formulas = await computed.formulas(tx, user_id, locked, fields)
        row = await _one(tx, locked, key=key, row_id=row_id)
        key_field = _key_field(fields, locked.keyField)
        coerced = await links.resolve(
            tx,
            locked,
            fields,
            fields.coerce_row(values, grow=True),
            writer=writer,
            row_id=row.id,
            cause=cause,
        )
        coerced = await files.resolve(
            tx, user_id, fields, coerced, _as_dict(row.data), scope
        )
        merged = automated_write(_state(row), coerced, _by(writer, cause))
        saved = row
        if merged.changed:
            new_key = key_text(merged.state.data.get(key_field)) if key_field else None
            await _refuse_duplicate_key(tx, locked, new_key, row.id)
            saved = await _save(
                tx,
                locked,
                row,
                merged.state,
                writer,
                fields,
                key=new_key,
                cause=cause,
                formulas=formulas,
            )
        await formulas.finish(writer, cause)
        await _store_fields(tx, locked, fields)
    return (await _with_links(user_id, [saved], fields.fields))[0]


async def get_row(
    user_id: str,
    collection: str,
    *,
    key: str | None = None,
    row_id: str | None = None,
    organization_id: str,
) -> CollectionRowRecord | None:
    found = await _find(user_id, collection, organization_id=organization_id)
    if found is None:
        raise CollectionNotFoundError(f"No collection named '{collection}'")
    # An id wins over a key, so a key on a collection without one is never read.
    key = None if row_id else _lookup_key(found, key)
    row = await CollectionRow.prisma().find_first(
        where=_row_where(user_id, found.id, key=key, row_id=row_id)
    )
    return (await _with_links(user_id, [row], _fields(found)))[0] if row else None


async def row_detail(
    user_id: str,
    collection: str,
    *,
    key: str | None = None,
    row_id: str | None = None,
    notes_shown: int = MAX_NOTES_PER_ROW,
    changes_shown: int = MAX_CHANGES_PER_ROW,
    hops: list[str] | None = None,
    organization_id: str,
) -> RowDetail | None:
    """One row with what links to it, its newest notes and its newest changes."""
    found = await _find(user_id, collection, organization_id=organization_id)
    if found is None:
        raise CollectionNotFoundError(f"No collection named '{collection}'")
    # An id wins over a key, as in get_row.
    key = None if row_id else _lookup_key(found, key)
    row = await CollectionRow.prisma().find_first(
        where=_row_where(user_id, found.id, key=key, row_id=row_id)
    )
    if row is None:
        return None
    (record,) = await _with_links(user_id, [row], _fields(found), hops)
    return RowDetail(
        row=record,
        related=await _related(user_id, row.id),
        notes=await notes.of_row(user_id, row.id, notes_shown),
        history=await history_list.annotate(
            user_id, found, await history.row_history(user_id, row.id, changes_shown)
        ),
    )


async def related_rows(
    user_id: str,
    collection_id: str,
    row_id: str,
    *,
    linking: str,
    field: str,
    organization_id: str,
) -> RowPage:
    """The rows of *linking* whose *field* links to the row, the first few."""
    await _owned_row(user_id, collection_id, row_id, organization_id=organization_id)
    return await query_rows(
        user_id,
        linking,
        RowQuery(
            conditions=[Condition(field=field, op="is", value=row_id)],
            limit=RELATED_ROWS,
        ),
        organization_id=organization_id,
    )


async def add_note(
    user_id: str,
    collection: str,
    body: str,
    *,
    author: Writer,
    key: str | None = None,
    row_id: str | None = None,
    organization_id: str,
) -> RowNote:
    async with transaction() as tx:
        found = await _lock(
            tx, user_id, collection, create=False, organization_id=organization_id
        )
        row = await _one(tx, found, key=key, row_id=row_id)
        return await notes.add(tx, row, body, author)


async def row_notes(
    user_id: str, collection_id: str, row_id: str, *, organization_id: str
) -> list[RowNote]:
    await _owned_row(user_id, collection_id, row_id, organization_id=organization_id)
    return await notes.of_row(user_id, row_id)


async def delete_note(
    user_id: str,
    collection_id: str,
    row_id: str,
    note_id: str,
    *,
    organization_id: str,
) -> bool:
    await _owned_row(user_id, collection_id, row_id, organization_id=organization_id)
    return await notes.delete(user_id, row_id, note_id)


async def row_history(
    user_id: str, collection_id: str, row_id: str, *, organization_id: str
) -> list[RowChange]:
    await _owned_row(user_id, collection_id, row_id, organization_id=organization_id)
    return await history.row_history(user_id, row_id)


async def collection_activity(
    user_id: str,
    collection: str,
    limit: int = MAX_ACTIVITY,
    *,
    organization_id: str,
) -> list[RowChange]:
    found = await _find(user_id, collection, organization_id=organization_id)
    if found is None:
        raise CollectionNotFoundError(f"No collection named '{collection}'")
    return await history_list.annotate(
        user_id,
        found,
        await history.activity(user_id, found.id, min(limit, MAX_ACTIVITY)),
    )


async def delete_rows(
    user_id: str,
    collection: str,
    *,
    keys: list[str] | None = None,
    row_ids: list[str] | None = None,
    with_children: bool = False,
    writer: Writer,
    run: str | None = None,
    session: str | None = None,
    organization_id: str,
) -> int:
    """Deletes the rows named; a row other rows belong to is refused, saying how
    many, unless *with_children* deletes them with it. *run* is the workflow run
    deleting."""
    try:
        return await _delete_rows(
            user_id,
            collection,
            keys,
            row_ids,
            with_children,
            writer,
            run,
            session,
            organization_id=organization_id,
        )
    except DataError as e:
        if sqlstate_of(e) != DEADLOCK_DETECTED:
            raise
    # A row that starts linking to a doomed row after the first read can deadlock
    # the delete, which no lock order prevents; a fresh transaction reads it in time.
    return await _delete_rows(
        user_id,
        collection,
        keys,
        row_ids,
        with_children,
        writer,
        run,
        session,
        organization_id=organization_id,
    )


async def collection_history(
    user_id: str,
    collection_id: str,
    *,
    writer: str | None = None,
    cursor: str | None = None,
    limit: int = MAX_HISTORY_PAGE,
    organization_id: str,
) -> HistoryPage:
    found = await _find(user_id, collection_id, organization_id=organization_id)
    if found is None:
        raise CollectionNotFoundError(f"No collection named '{collection_id}'")
    return await history_list.page(
        user_id, found, writer=writer, cursor=cursor, limit=limit
    )


async def deleted_rows(
    user_id: str,
    collection_id: str,
    *,
    cursor: str | None = None,
    organization_id: str,
) -> TrashPage:
    found = await _find(user_id, collection_id, organization_id=organization_id)
    if found is None:
        raise CollectionNotFoundError(f"No collection named '{collection_id}'")
    return await trash.page(user_id, found.id, cursor)


async def restore_deleted(
    user_id: str,
    collection_id: str,
    row_id: str,
    *,
    organization_id: str,
) -> RestoreResult:
    """The deleted row back, with the rows that went with it."""
    async with transaction() as tx:
        locked = await _lock(
            tx, user_id, collection_id, create=False, organization_id=organization_id
        )
        return await restore.restore(tx, user_id, locked, row_id)


async def forget_deleted(
    user_id: str, collection_id: str, row_id: str, *, organization_id: str
) -> bool:
    """Deletes a deleted row for good, with the rows that went with it."""
    async with transaction() as tx:
        locked = await _lock(
            tx, user_id, collection_id, create=False, organization_id=organization_id
        )
        try:
            kept = await trash.batch(tx, user_id, row_id)
        except CollectionError:
            return False
        if kept[0].collectionId != locked.id:
            return False
        await trash.forget(tx, user_id, [k.id for k in kept], keep_record=True)
    return True


async def put_back_change(
    user_id: str,
    collection_id: str,
    change_id: str,
    *,
    organization_id: str,
) -> PutBackResult:
    """The values a change replaced, back as the owner's, in each cell that
    still holds what it wrote."""
    async with transaction() as tx:
        locked = await _lock(
            tx, user_id, collection_id, create=False, organization_id=organization_id
        )
        row, values, skipped = await undo.values_to_put_back(
            tx, user_id, locked, change_id
        )
        fields = FieldSet(_fields(locked))
        merged = person_edit(_state(row), values)
        key = await _put_back_key(tx, locked, row, merged.state, fields)
        saved = await _put_back(tx, locked, row, merged.state, fields, key)
    (record,) = await _with_links(user_id, [saved], fields.fields)
    return PutBackResult(row=record, put_back=sorted(values), skipped=skipped)


async def run_writes(user_id: str, run_id: str) -> RunWrites:
    async with transaction() as tx:
        return await undo.run_writes(tx, user_id, run_id)


async def undo_run(user_id: str, run_id: str, *, organization_id: str) -> UndoResult:
    """Every row the run wrote that nothing else changed since, taken back: an
    added row deleted, a deleted one restored, changed values put back."""
    async with transaction() as tx:
        # Locked before the plan is read, so a write that lands meanwhile counts.
        locked = {
            cid: await _lock(
                tx, user_id, cid, create=False, organization_id=organization_id
            )
            for cid in sorted(await undo.run_collections(tx, user_id, run_id))
        }
        plans = [
            p
            for p in await undo.run_plan(tx, user_id, run_id)
            if p.collection_id in locked
        ]
        # A row that went with a deleted one comes back with it, and counts with it;
        # one the run both added and deleted counts for nothing.
        went_with = {p.row_id for p in plans if p.deleted and p.kept and not p.top}
        tops = [
            p
            for p in plans
            if p.row_id not in went_with and not (p.added and p.deleted)
        ]
        result = UndoResult(skipped=sum(not p.undoable for p in tops))
        ours = {p.row_id for p in tops if p.added and p.undoable}
        undoable = [p for p in plans if p.undoable]
        # A cell the run changed gets its value from before the run, not a relink.
        changed = {
            (p.row_id, f.name)
            for p in undoable
            for n in p.fields
            if (f := FieldSet(_fields(locked[p.collection_id])).find(n))
        }
        # Every row comes back first, newest delete first, so the links between
        # them hold; then values go back, then the rows the run added go.
        for plan in sorted(
            (p for p in tops if p.undoable and p.did == "deleted"),
            key=lambda p: p.last_seq,
            reverse=True,
        ):
            result = await _undo_row(
                tx, user_id, locked[plan.collection_id], plan, result, ours, changed
            )
        for plan in [p for p in undoable if p.deleted and (p.fields or p.held)]:
            if await CollectionRow.prisma(tx).find_unique(where={"id": plan.row_id}):
                await _undo_values(tx, locked[plan.collection_id], plan)
        for plan in sorted(
            (p for p in tops if p.undoable and p.did != "deleted"),
            key=lambda p: p.added,
        ):
            result = await _undo_row(
                tx, user_id, locked[plan.collection_id], plan, result, ours, changed
            )
    return result


async def query_rows(
    user_id: str, collection: str, query: RowQuery, *, organization_id: str
) -> RowPage:
    found = await _find(user_id, collection, organization_id=organization_id)
    if found is None:
        raise CollectionNotFoundError(f"No collection named '{collection}'")
    fields = FieldSet(_fields(found))
    descending = bool(query.sort and query.sort.direction == "desc")
    order_key = paging.order_key(
        query.sort.field if query.sort else None, "desc" if descending else "asc"
    )
    if query.cursor and query.offset:
        raise CollectionError("Page by cursor or by offset, not both")
    mark = paging.decode(query.cursor, order_key) if query.cursor else None
    if mark is not None and mark.today:
        # A later page reads "today" as its first page did, or rows are skipped.
        query = query.model_copy(update={"today": mark.today})
    today = await _reading_day(user_id, query.today, query.conditions)
    params = await _params(user_id, found.id, fields, today)
    where = where_clause(fields, query, params)
    order = order_clause(fields, query.sort, params)
    sortable = sort_expr(fields, query.sort, params) if query.sort else None
    if mark is not None:
        where += " AND " + paging.after(mark, sortable, descending, params)
    value = f"({sortable[0]})::text" if sortable else "NULL"
    limit, offset = params.add(query.limit + 1), params.add(query.offset)
    narrowed = (
        query.conditions
        or query.search
        or query.chips
        or query.links_to
        or query.waiting_only
    )
    # The page and the count of every match each scan the collection; run together.
    found_ids, (total, waiting) = await asyncio.gather(
        query_raw_with_schema(
            f'SELECT r."id", r."createdAt"::text AS "created", {value} AS "value" '
            f'FROM {{schema_prefix}}"CollectionRow" r WHERE {where} '
            f"ORDER BY {order} LIMIT {limit} OFFSET {offset}",
            *params.values,
        ),
        (
            _count_where(fields, query, user_id, found.id, today)
            if narrowed
            else _whole(found)
        ),
    )
    ids = found_ids[: query.limit]
    next_cursor = (
        paging.encode(
            paging.Mark(
                order=order_key,
                value=ids[-1]["value"],
                created=ids[-1]["created"],
                id=ids[-1]["id"],
                today=params.today,
            )
        )
        if len(found_ids) > query.limit
        else None
    )
    ordered = [row["id"] for row in ids]
    rows = (
        await CollectionRow.prisma().find_many(
            where={"id": {"in": ordered}, "userId": user_id}
        )
        if ordered
        else []
    )
    by_id = {row.id: row for row in rows}
    shown = [by_id[i] for i in ordered if i in by_id]
    return RowPage(
        rows=await _with_links(user_id, shown, fields.fields, query.hops),
        total=total,
        next_cursor=next_cursor,
        waiting=waiting,
    )


async def search_titles(
    user_id: str,
    collection_id: str,
    search: str,
    limit: int = TITLE_RESULTS,
    *,
    organization_id: str,
) -> list[LinkRef]:
    found = await _find(user_id, collection_id, organization_id=organization_id)
    if found is None:
        raise CollectionNotFoundError(f"No collection named '{collection_id}'")
    return await links.search_titles(user_id, found, search, limit)


async def aggregate_rows(
    user_id: str,
    collection: str,
    aggregates: list[Aggregate],
    conditions: list[Condition] | None = None,
    today: date | None = None,
    *,
    organization_id: str,
) -> list[float | None]:
    """Each aggregate over the rows that meet *conditions*, in one query."""
    found = await _find(user_id, collection, organization_id=organization_id)
    if found is None:
        raise CollectionNotFoundError(f"No collection named '{collection}'")
    if not aggregates:
        return []
    fields = FieldSet(_fields(found))
    today = await _reading_day(user_id, today, conditions or [])
    params = await _params(user_id, found.id, fields, today)
    where = where_conditions(fields, conditions or [], params)
    columns = ", ".join(
        f"{aggregate_expr(fields, a, params)} AS a{i}" for i, a in enumerate(aggregates)
    )
    (row,) = await query_raw_with_schema(
        f'SELECT {columns} FROM {{schema_prefix}}"CollectionRow" r WHERE {where}',
        *params.values,
    )
    return [_float(row[f"a{i}"]) for i in range(len(aggregates))]


async def group_rows(
    user_id: str,
    collection: str,
    group_by: str,
    aggregate: Aggregate,
    *,
    bucket: Bucket | None = None,
    conditions: list[Condition] | None = None,
    today: date | None = None,
    organization_id: str,
) -> list[GroupValue]:
    """*aggregate* per group, in label order, a select's in its options' order;
    for a date, the newest MAX_GROUPS of them."""
    found = await _find(user_id, collection, organization_id=organization_id)
    if found is None:
        raise CollectionNotFoundError(f"No collection named '{collection}'")
    fields = FieldSet(_fields(found))
    field = fields.require(group_by)
    today = await _reading_day(user_id, today, conditions or [])
    params = await _params(user_id, found.id, fields, today)
    label = group_expr(field, bucket, params)
    value = aggregate_expr(fields, aggregate, params)
    where = where_conditions(fields, conditions or [], params)
    # A date keeps its newest groups, so a chart past the cap still reaches today.
    newest = field.type is FieldType.DATE
    order = "1 DESC NULLS FIRST" if newest else "1 NULLS LAST"
    rows = await query_raw_with_schema(
        f"SELECT {label} AS label, {value} AS value "
        f'FROM {{schema_prefix}}"CollectionRow" r WHERE {where} '
        f"GROUP BY 1 ORDER BY {order} LIMIT {MAX_GROUPS}",
        *params.values,
    )
    if newest:
        rows.reverse()
    groups = [GroupValue(label=r["label"], value=_float(r["value"])) for r in rows]
    if field.options:
        order = {option: i for i, option in enumerate(field.options)}
        groups.sort(key=lambda g: order.get(g.label or "", len(order)))
    return groups


async def add_row(
    user_id: str,
    collection_id: str,
    values: dict[str, Any],
    *,
    organization_id: str,
) -> CollectionRowRecord:
    """A row the owner adds by hand: every field they fill is theirs."""
    zone = await owner_zone(user_id)
    async with transaction() as tx:
        locked = await _lock(
            tx, user_id, collection_id, create=False, organization_id=organization_id
        )
        fields = FieldSet(_fields(locked), zone=zone)
        key_field = _key_field(fields, locked.keyField)
        coerced = await links.resolve(
            tx,
            locked,
            fields,
            fields.coerce_row(values, grow=False),
            writer=OWNER,
            row_id=None,
        )
        coerced = await files.resolve(tx, user_id, fields, coerced)
        key = key_text(coerced.get(key_field)) if key_field else None
        await _refuse_duplicate_key(tx, locked, key, None)
        limits.refuse_when_full(
            locked.name, limits.held(locked), await limits.user_rows(tx, user_id)
        )
        formulas = await computed.formulas(tx, user_id, locked, fields)
        created = await _insert(
            tx,
            locked,
            new_row(coerced, by_person=True),
            OWNER,
            fields,
            key,
            None,
            formulas=formulas,
        )
        await formulas.finish(OWNER)
        await _store_fields(tx, locked, fields)
    return (await _with_links(user_id, [created], fields.fields))[0]


async def edit_row(
    user_id: str,
    collection_id: str,
    row_id: str,
    values: dict[str, Any],
    *,
    based_on: int,
    organization_id: str,
) -> CollectionRowRecord:
    """The owner's edit, refused when the row changed after the version they saw."""
    zone = await owner_zone(user_id)
    async with transaction() as tx:
        locked = await _lock(
            tx, user_id, collection_id, create=False, organization_id=organization_id
        )
        fields = FieldSet(_fields(locked), zone=zone)
        row = await _one(tx, locked, row_id=row_id)
        if row.revision != based_on:
            raise StaleRowError(
                "This row changed since you opened it; it shows the new values now",
                _record(row),
            )
        formulas = await computed.formulas(tx, user_id, locked, fields)
        saved = await _person_edit(tx, locked, fields, row, values, formulas)
        await formulas.finish(OWNER)
        await _store_fields(tx, locked, fields)
    return (await _with_links(user_id, [saved], fields.fields))[0]


async def edit_rows(
    user_id: str,
    collection_id: str,
    row_ids: list[str],
    field: str,
    value: Any,
    *,
    organization_id: str,
) -> int:
    """The owner setting one field on many rows; no version check, since that
    is the point. A formula, file or key field is refused."""
    zone = await owner_zone(user_id)
    async with transaction() as tx:
        locked = await _lock(
            tx, user_id, collection_id, create=False, organization_id=organization_id
        )
        fields = FieldSet(_fields(locked), zone=zone)
        target = fields.require(field)
        if (
            target.formula
            or target.type is FieldType.FILE
            or target.name == _key_field(fields, locked.keyField)
        ):
            raise CollectionError(f"'{target.name}' can't be set on many rows at once")
        rows = await CollectionRow.prisma(tx).find_many(
            where={"collectionId": locked.id, "id": {"in": row_ids}}
        )
        formulas = await computed.formulas(tx, user_id, locked, fields)
        for row in rows:
            await _person_edit(tx, locked, fields, row, {target.name: value}, formulas)
        await formulas.finish(OWNER)
        await _store_fields(tx, locked, fields)
    return len(rows)


async def accept_pending_values(
    user_id: str,
    collection_id: str,
    row_id: str,
    names: list[str],
    *,
    based_on: int,
    organization_id: str,
) -> CollectionRowRecord:
    """Apply the newer automated values held back on *names*."""
    async with transaction() as tx:
        locked = await _lock(
            tx, user_id, collection_id, create=False, organization_id=organization_id
        )
        row = await _one(tx, locked, row_id=row_id)
        if row.revision != based_on:
            raise StaleRowError(
                "This row changed since you opened it; it shows the new values now",
                _record(row),
            )
        merged = accept_pending(_state(row), names)
        fields = FieldSet(_fields(locked))
        saved = row
        if merged.changed:
            # A held link or file was checked when it was held; since then its row
            # or file may be gone, or the ownership tree may have moved under it.
            held = {n: v for n, v in _state(row).pending.items() if n in names}
            await links.resolve(tx, locked, fields, held, writer=OWNER, row_id=row.id)
            await files.resolve(tx, user_id, fields, held, _as_dict(row.data))
            key_field = _key_field(fields, locked.keyField)
            key = key_text(merged.state.data.get(key_field)) if key_field else None
            await _refuse_duplicate_key(tx, locked, key, row.id)
            formulas = await computed.formulas(tx, user_id, locked, fields)
            saved = await _save(
                tx,
                locked,
                row,
                merged.state,
                OWNER,
                fields,
                key=key,
                kind="accepted",
                formulas=formulas,
            )
            await formulas.finish(OWNER)
    return (await _with_links(user_id, [saved], fields.fields))[0]


async def keep_pending_values(
    user_id: str,
    collection_id: str,
    row_id: str,
    names: list[str],
    *,
    based_on: int,
    organization_id: str,
) -> CollectionRowRecord:
    """Decline the newer automated values held back on *names*: the owner's stay."""
    async with transaction() as tx:
        locked = await _lock(
            tx, user_id, collection_id, create=False, organization_id=organization_id
        )
        row = await _one(tx, locked, row_id=row_id)
        if row.revision != based_on:
            raise StaleRowError(
                "This row changed since you opened it; it shows the new values now",
                _record(row),
            )
        merged = keep_mine(_state(row), names)
        fields = FieldSet(_fields(locked))
        saved = row
        if merged.changed:
            formulas = await computed.formulas(tx, user_id, locked, fields)
            saved = await _save(
                tx,
                locked,
                row,
                merged.state,
                OWNER,
                fields,
                key=row.key,
                kind="kept",
                formulas=formulas,
            )
            await formulas.finish(OWNER)
    return (await _with_links(user_id, [saved], fields.fields))[0]


async def delete_collection(
    user_id: str, collection: str, *, organization_id: str
) -> bool:
    """Deletes the collection and its rows; refused while another collection links to it."""
    async with transaction() as tx:
        # First, as a formula change takes it, so one of the two sees the other.
        await computed.lock_schema_changes(tx, user_id)
        try:
            found = await _lock(
                tx, user_id, collection, create=False, organization_id=organization_id
            )
        except CollectionNotFoundError:
            return False
        reading = [
            r
            for r in await computed.readers_of(tx, user_id, found.id)
            if r.id != found.id
        ]
        if reading:
            raise CollectionError(
                f"A formula in {', '.join(repr(r.name) for r in reading)} is worked "
                f"out from '{found.name}'; change it first"
            )
        pointing = await links.linked_from(tx, user_id, found.id)
        if pointing:
            raise CollectionError(
                f"{', '.join(pointing)} link to '{found.name}'; remove "
                f"{'that field' if len(pointing) == 1 else 'those fields'} first"
            )
        await trash.stand_alone(tx, user_id, found.id)
        deleted = await Collection.prisma(tx).delete_many(
            where={"id": found.id, "userId": user_id}
        )
    return deleted > 0


async def change_schema(
    user_id: str,
    collection: str,
    change: SchemaChange,
    *,
    writer: Writer,
    organization_id: str,
) -> CollectionInfo:
    """A change to a collection's name, fields or key, by the owner or Otto."""
    zone = await owner_zone(user_id)
    claimed: str | None = None
    tried = 0
    try:
        while True:
            tried += 1
            try:
                async with transaction() as tx:
                    await computed.lock_for_change(
                        tx, user_id, collection, organization_id
                    )
                    locked = await _lock(
                        tx,
                        user_id,
                        collection,
                        create=False,
                        organization_id=organization_id,
                    )
                    # A retry keeps the first try's claim; claiming again refuses it.
                    if change.recomputes() and claimed is None:
                        await computed.claim_recompute(locked)
                        claimed = locked.id
                    if change.rename and name_key(change.rename) != locked.nameKey:
                        await _refuse_taken_name(
                            tx, user_id, change.rename, locked.organizationId
                        )
                    await rules.pause_on_removed_fields(
                        tx, locked, change.remove_fields
                    )
                    updated = await apply_schema_change(
                        tx, locked, change, user_id, outside=writer != OWNER, zone=zone
                    )
            except DataError as e:
                # A recompute batch shares a collection this locks and waits on one
                # this holds; no lock order prevents it, so try again.
                if sqlstate_of(e) != DEADLOCK_DETECTED:
                    raise
                if tried == SCHEMA_CHANGE_TRIES:
                    logger.error(
                        "A schema change deadlocked on every try",
                        extra={"user_id": user_id, "tries": tried},
                    )
                    raise
                continue
            if claimed and (
                computed.formulas_moved(locked, updated) or change.adds_back()
            ):
                await computed.recompute(user_id, updated.id)
            return _info(updated, updated.rowCount)
    finally:
        if claimed:
            await computed.release_recompute(claimed)


async def list_views(
    user_id: str, collection: str, *, organization_id: str
) -> list[views.CollectionView]:
    found = await _find(user_id, collection, organization_id=organization_id)
    if found is None:
        raise CollectionNotFoundError(f"No collection named '{collection}'")
    return views.stored_views(found.views)


async def save_view(
    user_id: str,
    collection: str,
    spec: views.ViewSpec,
    view_id: str | None = None,
    *,
    organization_id: str,
) -> views.CollectionView:
    """A new saved view, or *view_id*'s replaced by *spec*."""
    async with transaction() as tx:
        locked = await _lock(
            tx, user_id, collection, create=False, organization_id=organization_id
        )
        return await views.save(tx, locked, spec, view_id)


async def delete_view(
    user_id: str, collection: str, view_id: str, *, organization_id: str
) -> bool:
    async with transaction() as tx:
        locked = await _lock(
            tx, user_id, collection, create=False, organization_id=organization_id
        )
        return await views.delete(tx, locked, view_id)


async def _delete_rows(
    user_id: str,
    collection: str,
    keys: list[str] | None,
    row_ids: list[str] | None,
    with_children: bool,
    writer: Writer,
    run: str | None,
    session: str | None,
    *,
    organization_id: str,
) -> int:
    # Under the collection lock, so a delete waits for an edit that read the row.
    async with transaction() as tx:
        locked = await _lock(
            tx, user_id, collection, create=False, organization_id=organization_id
        )
        cause = await rules.cause_of_write(tx, user_id, run, session)
        ids = list(row_ids or [])
        if keys:
            keyed = await CollectionRow.prisma(tx).find_many(
                where={
                    "collectionId": locked.id,
                    "key": {"in": [_lookup_key(locked, k) for k in keys]},
                }
            )
            ids += [row.id for row in keyed]
        if not ids:
            return 0
        return await links.delete_rows(
            tx,
            user_id,
            locked.id,
            ids,
            with_children=with_children,
            writer=writer,
            cause=cause,
        )


async def _find(user_id: str, ref: str, *, organization_id: str) -> Collection | None:
    by_id = await Collection.prisma().find_first(
        where={"id": ref, "userId": user_id, "organizationId": organization_id}
    )
    if by_id is not None:
        return by_id
    return await Collection.prisma().find_first(
        where={
            "userId": user_id,
            "organizationId": organization_id,
            "nameKey": name_key(ref),
        }
    )


async def _lock(
    tx: Any,
    user_id: str,
    ref: str,
    *,
    create: bool,
    organization_id: str,
    team_id: str | None = None,
    writer: Writer | None = None,
) -> Collection:
    """The collection, its row locked for this transaction; with *create*, made
    first in the organization (and team), as *writer*'s, when the user has none
    by that name."""
    found = await _select_locked(tx, user_id, ref, organization_id)
    if not found and create:
        # A parallel first write may have made it while this one waited on the owner.
        await _lock_owner(tx, user_id)
        found = await _select_locked(tx, user_id, ref, organization_id)
        if not found:
            created = await _create(
                tx,
                user_id,
                ref,
                [],
                None,
                outside=writer != OWNER,
                organization_id=organization_id,
                team_id=team_id,
            )
            return await _lock(
                tx, user_id, created.id, create=False, organization_id=organization_id
            )
    if not found:
        raise CollectionNotFoundError(f"No collection named '{ref}'")
    row = await Collection.prisma(tx).find_unique(where={"id": found[0]["id"]})
    assert row is not None
    return row


async def _create(
    tx: Any,
    user_id: str,
    name: str,
    specs: list[FieldSpec],
    key_field: str | None,
    *,
    outside: bool,
    organization_id: str,
    team_id: str | None,
) -> Collection:
    clean = " ".join(name.split())
    if not clean or len(clean) > MAX_NAME_CHARS:
        raise CollectionError(f"A collection name is 1 to {MAX_NAME_CHARS} characters")
    # Parallel first writes take turns on the owner, so the cap and the name hold.
    await _lock_owner(tx, user_id)
    await _refuse_taken_name(tx, user_id, clean, organization_id)
    if await Collection.prisma(tx).count(where={"userId": user_id}) >= (
        MAX_COLLECTIONS_PER_USER
    ):
        raise CollectionError(
            "You have the most collections one account can keep "
            f"({MAX_COLLECTIONS_PER_USER})"
        )
    collection_id = str(uuid.uuid4())
    fields = FieldSet([])
    for spec in specs:
        check_field_name(spec.name)
        field = await links.link_field(
            tx,
            user_id,
            spec,
            self_id=collection_id,
            self_name=clean,
            organization_id=organization_id,
        )
        field.named_from_outside = outside
        fields.add(field)
    key = check_key_field(fields, key_field) if key_field else None
    if any(spec.formula for spec in specs):
        await computed.lock_schema_changes(tx, user_id)
        await computed.check_change(
            tx, user_id, collection_id, clean, fields, organization_id
        )
    return await Collection.prisma(tx).create(
        data={
            "id": collection_id,
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            "name": clean,
            "nameKey": name_key(clean),
            "namedFromOutside": outside,
            "fields": SafeJson([f.model_dump(mode="json") for f in fields.fields]),
            "keyField": key,
        }
    )


async def _refuse_taken_name(
    tx: Any, user_id: str, name: str, organization_id: str
) -> None:
    taken = await Collection.prisma(tx).find_first(
        where={
            "userId": user_id,
            "organizationId": organization_id,
            "nameKey": name_key(name),
        }
    )
    if taken is not None:
        raise CollectionError(f"You already have a collection named '{taken.name}'")


async def _select_locked(
    tx: Any, user_id: str, ref: str, organization_id: str
) -> list[dict]:
    return await query_raw_with_schema(
        'SELECT "id" FROM {schema_prefix}"Collection" '
        'WHERE "userId" = $1 AND "organizationId" = $4 '
        'AND ("id" = $2 OR "nameKey" = $3) '
        'ORDER BY ("id" = $2) DESC LIMIT 1 FOR UPDATE',
        user_id,
        ref,
        name_key(ref),
        organization_id,
        client=tx,
    )


async def _lock_owner(tx: Any, user_id: str) -> None:
    # NO KEY: still one first write at a time, while the user's inserts elsewhere,
    # which take KEY SHARE on this row for their foreign key, go ahead.
    await query_raw_with_schema(
        'SELECT "id" FROM {schema_prefix}"User" WHERE "id" = $1 FOR NO KEY UPDATE',
        user_id,
        client=tx,
    )


async def _existing(
    tx: Any, collection_id: str, key: str | None, write_id: str | None
) -> CollectionRow | None:
    if key is not None:
        return await CollectionRow.prisma(tx).find_first(
            where={"collectionId": collection_id, "key": key}
        )
    if write_id is not None:
        return await CollectionRow.prisma(tx).find_first(
            where={"collectionId": collection_id, "writeId": write_id}
        )
    return None


async def _one(
    tx: Any, locked: Collection, *, key: str | None = None, row_id: str | None = None
) -> CollectionRow:
    """The row, locked and then read: a write that waited on a delete clearing its
    links reads the version the delete made, so a stale edit says so."""
    lookup = None if row_id else _lookup_key(locked, key)
    row = await CollectionRow.prisma(tx).find_first(
        where=_row_where(locked.userId, locked.id, key=lookup, row_id=row_id)
    )
    if row is not None:
        await query_raw_with_schema(
            'SELECT "id" FROM {schema_prefix}"CollectionRow" WHERE "id" = $1 FOR UPDATE',
            row.id,
            client=tx,
        )
        row = await CollectionRow.prisma(tx).find_unique(where={"id": row.id})
    if row is None:
        what = f"id '{row_id}'" if row_id else f"key '{key}'"
        raise RowNotFoundError(f"'{locked.name}' has no row with {what}")
    return row


def _row_where(
    user_id: str, collection_id: str, *, key: str | None, row_id: str | None
) -> Any:
    # A blank id is an unset input (a cleared builder field), so the key names the row.
    row_id = row_id or None
    if key is None and row_id is None:
        raise CollectionError("Name the row by its key or its id")
    where: dict[str, Any] = {"userId": user_id, "collectionId": collection_id}
    if row_id is not None:
        where["id"] = row_id
    else:
        where["key"] = key
    return where


async def _refuse_duplicate_key(
    tx: Any, locked: Collection, key: str | None, row_id: str | None
) -> None:
    if key is None:
        return
    clash = await CollectionRow.prisma(tx).find_first(
        where={"collectionId": locked.id, "key": key}
    )
    if clash is not None and clash.id != row_id:
        raise CollectionError(
            f"Another row in '{locked.name}' already has {locked.keyField} '{key}'"
        )


async def _insert(
    tx: Any,
    locked: Collection,
    state: RowState,
    writer: Writer,
    fields: FieldSet,
    key: str | None,
    write_id: str | None,
    *,
    cause: RuleCause = NO_CAUSE,
    formulas: computed.Formulas,
) -> CollectionRow:
    state = state.model_copy(update={"data": await formulas.row(None, state.data)})
    check_row_size(state.data, fields)
    created = await CollectionRow.prisma(tx).create(
        data={
            "collectionId": locked.id,
            "userId": locked.userId,
            "key": key,
            "writeId": write_id,
            "data": SafeJson(state.data),
            "sourceData": SafeJson(state.source),
            "pending": SafeJson(state.pending),
            "pendingFrom": SafeJson(state.pending_from),
            "manualFields": state.manual,
            "writtenBy": writer,
        }
    )
    await links.sync(tx, created, fields.fields)
    await history.created(tx, created, _current(locked, fields), cause)
    formulas.saved(None, created)
    return created


async def _save(
    tx: Any,
    locked: Collection,
    row: CollectionRow,
    state: RowState,
    writer: Writer,
    fields: FieldSet,
    *,
    key: str | None,
    kind: ChangeKind = "changed",
    cause: RuleCause = NO_CAUSE,
    formulas: computed.Formulas,
) -> CollectionRow:
    state = state.model_copy(update={"data": await formulas.row(row.id, state.data)})
    check_row_size(state.data, fields)
    saved = await CollectionRow.prisma(tx).update(
        where={"id": row.id},
        data={
            "key": key,
            "data": SafeJson(state.data),
            "sourceData": SafeJson(state.source),
            "pending": SafeJson(state.pending),
            "pendingFrom": SafeJson(state.pending_from),
            "manualFields": state.manual,
            "writtenBy": writer,
            "revision": {"increment": 1},
        },
    )
    assert saved is not None
    await links.sync(tx, saved, fields.fields)
    await history.saved(tx, row, saved, _current(locked, fields), cause, kind=kind)
    formulas.saved(row, saved)
    return saved


async def _put_back(
    tx: Any,
    locked: Collection,
    row: CollectionRow,
    state: RowState,
    fields: FieldSet,
    key: str | None,
) -> CollectionRow:
    formulas = await computed.formulas(tx, locked.userId, locked, fields)
    saved = await _save(
        tx,
        locked,
        row,
        state,
        OWNER,
        fields,
        key=key,
        kind="put_back",
        cause=TAKE_BACK,
        formulas=formulas,
    )
    await formulas.finish(OWNER, TAKE_BACK)
    return saved


async def _put_back_key(
    tx: Any, locked: Collection, row: CollectionRow, state: RowState, fields: FieldSet
) -> str | None:
    """The row's key with *state* back; refused when another row has it now, or
    when a parent link would make the row belong to itself, as an edit is."""
    key_field = _key_field(fields, locked.keyField)
    key = key_text(state.data.get(key_field)) if key_field else None
    await _refuse_duplicate_key(tx, locked, key, row.id)
    await links.refuse_ownership_cycles(tx, fields, row.id, state.data)
    return key


async def _undo_row(
    tx: Any,
    user_id: str,
    locked: Collection,
    plan: undo.RowPlan,
    result: UndoResult,
    ours: set[str],
    changed: set[tuple[str, str]],
) -> UndoResult:
    if plan.added:
        # Its delete takes the rows under it, so only while they are the run's too.
        if await links.owned_by(tx, user_id, plan.row_id) - ours:
            return result.model_copy(update={"skipped": result.skipped + 1})
        deleted = await links.delete_rows(
            tx,
            user_id,
            locked.id,
            [plan.row_id],
            with_children=True,
            writer=OWNER,
            cause=TAKE_BACK,
        )
        return result.model_copy(update={"deleted": result.deleted + deleted})
    if plan.deleted:
        try:
            back = await restore.restore(
                tx, user_id, locked, plan.row_id, leave=changed
            )
        except CollectionError:
            return result.model_copy(update={"skipped": result.skipped + 1})
        return result.model_copy(update={"restored": result.restored + back.restored})
    if await _undo_values(tx, locked, plan):
        return result.model_copy(update={"put_back": result.put_back + 1})
    return result.model_copy(update={"skipped": result.skipped + 1})


async def _undo_values(tx: Any, locked: Collection, plan: undo.RowPlan) -> bool:
    """The run's changes to the row put back; whether there was any to put back."""
    row = await _one(tx, locked, row_id=plan.row_id)
    fields = FieldSet(_fields(locked))
    data = _state(row).data
    # The run's records name fields as they were called then, so a field renamed
    # while it ran has an entry per name, the first written first.
    changed: dict[str, tuple[Any, Any]] = {}
    for name, (was, now) in plan.fields.items():
        if field := fields.find(name):
            changed[field.name] = (changed.get(field.name, (was, now))[0], now)
    before = {n: was for n, (was, now) in changed.items() if data.get(n) == now}
    values = await undo.without_gone_links(
        tx, locked.userId, fields, undo.fitting(fields, before)
    )
    state = undo.undo_write(_state(row), values)
    held = [
        f.name
        for n, v in plan.held.items()
        if (f := fields.find(n)) and (f.name, v) in state.pending.items()
    ]
    for name in held:
        state.drop_held(name)
    if not values and not held:
        return False
    try:
        key = await _put_back_key(tx, locked, row, state, fields)
    except CollectionError:
        return False
    await _put_back(tx, locked, row, state, fields, key)
    return True


def _current(locked: Collection, fields: FieldSet) -> Collection:
    # Fields a write inferred are stored on the collection only after its rows.
    return locked.model_copy(
        update={"fields": [f.model_dump(mode="json") for f in fields.fields]}
    )


async def _person_edit(
    tx: Any,
    locked: Collection,
    fields: FieldSet,
    row: CollectionRow,
    values: dict[str, Any],
    formulas: computed.Formulas,
) -> CollectionRow:
    typed = await links.resolve(
        tx,
        locked,
        fields,
        fields.coerce_row(values, grow=False),
        writer=OWNER,
        row_id=row.id,
    )
    typed = await files.resolve(tx, locked.userId, fields, typed, _as_dict(row.data))
    merged = person_edit(_state(row), typed)
    key_field = _key_field(fields, locked.keyField)
    key = key_text(merged.state.data.get(key_field)) if key_field else None
    await _refuse_duplicate_key(tx, locked, key, row.id)
    return await _save(
        tx, locked, row, merged.state, OWNER, fields, key=key, formulas=formulas
    )


async def _store_fields(tx: Any, locked: Collection, fields: FieldSet) -> Collection:
    if not fields.changed:
        return locked
    updated = await Collection.prisma(tx).update(
        where={"id": locked.id},
        data={
            "fields": SafeJson([f.model_dump(mode="json") for f in fields.fields]),
            "revision": {"increment": 1},
        },
    )
    assert updated is not None
    return updated


async def _whole(collection: Collection) -> tuple[int, int]:
    """The stored row count, and the held values, read from the rows holding one."""
    (row,) = await query_raw_with_schema(WAITING_SQL, collection.id, collection.userId)
    return collection.rowCount, int(row["waiting"])


# The literal '{}' (doubled for str.format) is what lets the partial index on
# rows holding a value serve this; jsonb_build_object() does not match it.
WAITING_SQL = (
    "SELECT coalesce(sum(held.n), 0)::int AS waiting "
    'FROM {schema_prefix}"CollectionRow" r CROSS JOIN LATERAL '
    '(SELECT count(*) AS n FROM jsonb_object_keys(r."pending")) held '
    'WHERE r."collectionId" = $1 AND r."userId" = $2 '
    "AND r.\"pending\" <> '{{}}'::jsonb"
)


async def _count_where(
    fields: FieldSet,
    query: RowQuery,
    user_id: str,
    collection_id: str,
    today: date | None,
) -> tuple[int, int]:
    """The rows *query* matches, and the held values on them."""
    params = await _params(user_id, collection_id, fields, today)
    where = where_clause(fields, query, params)
    (row,) = await query_raw_with_schema(
        "SELECT count(*)::int AS n, coalesce(sum(held.n), 0)::int AS waiting "
        f'FROM {{schema_prefix}}"CollectionRow" r CROSS JOIN LATERAL '
        '(SELECT count(*) AS n FROM jsonb_object_keys(r."pending")) held '
        f"WHERE {where}",
        *params.values,
    )
    return int(row["n"]), int(row["waiting"])


async def _params(
    user_id: str, collection_id: str, fields: FieldSet, today: date | None
) -> Params:
    """The query's parameters, with the title field of each link's target so
    "is" can match a linked row by its title."""
    targets = {f.target for f in fields.links() if f.target}
    found = (
        await Collection.prisma().find_many(
            where={"id": {"in": list(targets)}, "userId": user_id}
        )
        if targets
        else []
    )
    title_fields = {c.id: titles.title_field(c) for c in found}
    return Params(
        user_id,
        collection_id,
        today=today,
        zone=await owner_zone(user_id),
        link_titles={f.name: title_fields.get(f.target or "") for f in fields.links()},
    )


async def _with_links(
    user_id: str,
    rows: list[CollectionRow],
    fields: list[CollectionField],
    hops: list[str] | None = None,
) -> list[CollectionRowRecord]:
    refs = await links.link_refs(user_id, rows, fields)
    held = await links.held_titles(user_id, rows, fields)
    reached = (
        await links.hop_values(user_id, rows, FieldSet(fields), hops) if hops else {}
    )
    records = [
        _record(row).model_copy(
            update={"links": refs.get(row.id, {}), "hops": reached.get(row.id, {})}
        )
        for row in rows
    ]
    await files.mark_removed(user_id, records, FieldSet(fields))
    for record in records:
        for name, linked in held.get(record.id, {}).items():
            if name in record.pending_from:
                record.pending_from[name].titles = linked
    await name_held(user_id, records)
    return records


async def _owned_row(
    user_id: str, collection_id: str, row_id: str, *, organization_id: str
) -> CollectionRow:
    found = await _find(user_id, collection_id, organization_id=organization_id)
    if found is None:
        raise CollectionNotFoundError(f"No collection named '{collection_id}'")
    row = await CollectionRow.prisma().find_first(
        where={"id": row_id, "userId": user_id, "collectionId": found.id}
    )
    if row is None:
        raise RowNotFoundError(f"'{found.name}' has no row with id '{row_id}'")
    return row


async def _related(user_id: str, row_id: str) -> list[RelatedRows]:
    counts = await query_raw_with_schema(
        'SELECT "fromCollectionId" AS cid, "field", count(*)::int AS n '
        'FROM {schema_prefix}"CollectionRowLink" WHERE "toRowId" = $1 AND "userId" = $2 '
        "GROUP BY 1, 2 ORDER BY 1, 2",
        row_id,
        user_id,
    )
    owners = await titles.collections_by_id(user_id, {c["cid"] for c in counts})
    return [
        RelatedRows(
            collection_id=c["cid"],
            collection_name=owners[c["cid"]].name,
            field=c["field"],
            count=c["n"],
            title_field=titles.title_field(owners[c["cid"]]),
        )
        for c in counts
        if c["cid"] in owners
    ]


async def _reading_day(
    user_id: str, today: date | None, conditions: list[Condition]
) -> date | None:
    """*today*; or where a condition counts from today and none was given, the
    owner's day where they are, UTC's when their time zone is unknown."""
    if today is not None or not any(c.op in RELATIVE_OPS for c in conditions):
        return today
    user = await get_user_by_id(user_id)
    return datetime.now(ZoneInfo(get_user_timezone_or_utc(user.timezone))).date()


def _lookup_key(row: Collection, key: str | None) -> str | None:
    """*key* in the form rows store it, read as the key field's type."""
    if key is None:
        return None
    fields = FieldSet(_fields(row))
    key_field = _key_field(fields, row.keyField)
    if key_field is None:
        raise CollectionError(f"'{row.name}' has no key field; name the row by its id")
    try:
        return key_text(coerce(fields.require(key_field), key))
    except (TypeError, ValueError):
        return key


def _key_field(fields: FieldSet, key_field: str | None) -> str | None:
    if key_field is None:
        return None
    found = fields.find(key_field)
    return found.name if found else None


def _fields(row: Collection) -> list[CollectionField]:
    return stored_fields(row.fields)


def _state(row: CollectionRow) -> RowState:
    return RowState(
        data=_as_dict(row.data),
        source=_as_dict(row.sourceData),
        pending=_as_dict(row.pending),
        pending_from=_as_dict(row.pendingFrom),
        manual=list(row.manualFields or []),
    )


def _info(row: Collection, count: int) -> CollectionInfo:
    return CollectionInfo(
        id=row.id,
        name=row.name,
        fields=_fields(row),
        key_field=row.keyField,
        title_field=titles.title_field(row),
        revision=row.revision,
        row_count=count,
        deleted_rows=row.trashCount,
        updated_at=row.updatedAt,
        recomputing=row.recomputing,
        named_from_outside=row.namedFromOutside,
    )


def _record(row: CollectionRow) -> CollectionRowRecord:
    return CollectionRowRecord(
        id=row.id,
        key=row.key,
        values=_as_dict(row.data),
        pending=_as_dict(row.pending),
        pending_from=_held_from(row),
        manual_fields=list(row.manualFields or []),
        typed_fields=_typed(row),
        written_by=row.writtenBy,
        revision=row.revision,
        created_at=row.createdAt,
        updated_at=row.updatedAt,
    )


def _held_from(row: CollectionRow) -> dict[str, HeldFrom]:
    held = _as_dict(row.pending)
    return {
        name: HeldFrom.model_validate(where)
        for name, where in _as_dict(row.pendingFrom).items()
        if name in held and isinstance(where, dict)
    }


def _typed(row: CollectionRow) -> list[str]:
    # An automated write leaves its value in sourceData, also under the owner's
    # later edit, so an edit of outside text never counts as typed.
    if not isinstance(row.sourceData, dict):
        return []
    return [name for name in row.manualFields or [] if name not in row.sourceData]


def _by(writer: Writer, cause: RuleCause) -> HeldBy:
    return HeldBy(
        writer=writer,
        at=datetime.now(timezone.utc),
        run_id=cause.run_id,
        session_id=cause.session_id,
    )


async def _file_scope(
    user_id: str, expert: str | None, session: str | None
) -> WorkspaceScope | None:
    # As for a block's files: an expert's write from its chat keeps to its scope,
    # one with no chat (a schedule) keeps the owner's files, as the block does.
    if expert is None or session is None:
        return None
    return (await resolve_expert_workspace_scope(user_id, expert)).with_session(session)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _float(value: Any) -> float | None:
    return None if value is None else float(value)
