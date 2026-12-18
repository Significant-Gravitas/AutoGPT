"""Each row's change history, written in the same transaction as the change.

A write that changes no value records nothing, so an hourly upsert of the same
rows leaves the history as it was. A row keeps its newest ``MAX_CHANGES_PER_ROW``
records; deleting it adds a "deleted" record and keeps them all while the row is
kept, ``DELETED_RECORD_DAYS``. While the collection has a rule switched on, each
record is flagged for the rule dispatcher, unless it is too many runs deep.
"""

from typing import Any

from prisma.models import Collection, CollectionRow, CollectionRowChange

from backend.data.db import execute_raw_with_schema
from backend.util.json import SafeJson

from . import titles
from .fields import stored_fields
from .model import (
    IMPORTED,
    MAX_CHANGES_PER_ROW,
    OWNER,
    ChangeKind,
    CollectionField,
    FieldChange,
    FieldType,
    RowChange,
    RuleRan,
    StoredChange,
    Writer,
)
from .rule_model import MAX_RULE_DEPTH, TAKE_BACK, RuleCause
from .writers import library_entries


async def created(
    tx: Any, row: CollectionRow, collection: Collection, cause: RuleCause
) -> None:
    changes = await _diff(tx, {}, _data(row.data), collection)
    await _record(tx, row, collection, row.writtenBy, "created", changes, cause)


async def saved(
    tx: Any,
    before: CollectionRow,
    after: CollectionRow,
    collection: Collection,
    cause: RuleCause,
    *,
    kind: ChangeKind = "changed",
) -> None:
    """The values a save changed, and any newer value it held back."""
    old, new = _data(before.data), _data(after.data)
    if kind == "kept":
        # The person's value as old and the declined one as new, as a hold reads.
        was, now = _data(before.pending), _data(after.pending)
        declined = {k: v for k, v in was.items() if k not in now}
        mine = {k: new.get(k) for k in declined}
        changes = await _diff(tx, mine, declined, collection)
        if changes:
            await _record(
                tx, after, collection, after.writtenBy, "kept", changes, cause
            )
        return
    changed = await _diff(tx, old, new, collection)
    if changed:
        await _record(tx, after, collection, after.writtenBy, kind, changed, cause)
    if kind != "changed":
        return
    was, held = _data(before.pending), _data(after.pending)
    newly = {k: v for k, v in held.items() if k not in was or was[k] != v}
    held_changes = await _diff(tx, {k: new.get(k) for k in newly}, newly, collection)
    if held_changes:
        await _record(
            tx, after, collection, after.writtenBy, "held", held_changes, cause
        )


async def links_cleared(
    tx: Any,
    before: CollectionRow,
    after: dict[str, Any],
    collection: Collection,
    writer: Writer,
    cause: RuleCause,
) -> None:
    changes = await _diff(tx, _data(before.data), after, collection)
    if changes:
        await _record(
            tx,
            before,
            collection,
            writer,
            "link_cleared",
            changes,
            RuleCause(
                run_id=cause.run_id, session_id=cause.session_id, quiet=cause.quiet
            ),
        )


async def restored(tx: Any, row: CollectionRow, collection: Collection) -> None:
    await _record(tx, row, collection, OWNER, "restored", {}, TAKE_BACK)


async def relinked(
    tx: Any, before: CollectionRow, after: CollectionRow, collection: Collection
) -> None:
    changes = await _diff(tx, _data(before.data), _data(after.data), collection)
    if changes:
        await _record(tx, after, collection, OWNER, "relinked", changes, TAKE_BACK)


async def rule_ran(
    tx: Any,
    row: CollectionRow,
    collection: Collection,
    writer: Writer,
    cause: RuleCause,
    ran: RuleRan,
) -> None:
    await _record(tx, row, collection, writer, "rule_ran", {}, cause, ran=ran)


async def deleted(
    tx: Any,
    rows: list[CollectionRow],
    collections: dict[str, Collection],
    writer: Writer,
    cause: RuleCause,
) -> None:
    """One record per deleted row, kept with the row while it is kept."""
    if not rows:
        return
    await CollectionRowChange.prisma(tx).create_many(
        data=[
            {
                "rowId": row.id,
                "collectionId": row.collectionId,
                "userId": row.userId,
                "writer": writer,
                "kind": "deleted",
                "changes": SafeJson({}),
                "rowTitle": titles.row_title(collections[row.collectionId], row),
                "runId": cause.run_id,
                "sessionId": cause.session_id,
            }
            for row in rows
            if row.collectionId in collections
        ]
    )


async def row_history(
    user_id: str, row_id: str, limit: int = MAX_CHANGES_PER_ROW
) -> list[RowChange]:
    found = await CollectionRowChange.prisma().find_many(
        where={"userId": user_id, "rowId": row_id},
        order=[{"at": "desc"}, {"id": "desc"}],
        take=limit,
    )
    return await with_runs(user_id, [as_change(c) for c in found])


async def activity(user_id: str, collection_id: str, limit: int) -> list[RowChange]:
    """The collection's newest changes, deleted rows included while they last."""
    found = await CollectionRowChange.prisma().find_many(
        where={"userId": user_id, "collectionId": collection_id},
        order=[{"at": "desc"}, {"id": "desc"}],
        take=limit,
    )
    return await with_runs(user_id, [as_change(c) for c in found])


async def computed(
    tx: Any,
    before: CollectionRow,
    after: CollectionRow,
    collection: Collection,
    writer: Writer,
    cause: RuleCause,
) -> None:
    """A row's formulas changed by a write to a row it reads."""
    changed = await _diff(tx, _data(before.data), _data(after.data), collection)
    if changed:
        await _record(tx, after, collection, writer, "changed", changed, cause)


async def _record(
    tx: Any,
    row: CollectionRow,
    collection: Collection,
    writer: Writer,
    kind: ChangeKind,
    changes: dict[str, FieldChange],
    cause: RuleCause,
    *,
    ran: RuleRan | None = None,
) -> None:
    # An import starts no rule, so its changes don't queue for the dispatcher.
    watched = (
        collection.activeRules > 0
        and cause.depth < MAX_RULE_DEPTH
        and not cause.quiet
        and writer != IMPORTED
    )
    await CollectionRowChange.prisma(tx).create(
        data={
            "rowId": row.id,
            "collectionId": row.collectionId,
            "userId": row.userId,
            "writer": writer,
            "kind": kind,
            "changes": SafeJson(
                {k: v.model_dump(exclude_none=True) for k, v in changes.items()}
            ),
            "rowTitle": titles.row_title(collection, row),
            "causeRuleId": cause.rule_id,
            "depth": cause.depth,
            "ruleCheck": watched,
            "lookedUp": cause.looked_up,
            "runId": ran.run_id if ran else cause.run_id,
            "sessionId": cause.session_id,
            **({"meta": SafeJson(ran.model_dump())} if ran else {}),
        }
    )
    # A change still waiting for the rule dispatcher is its queue entry: kept
    # until claimed, however many newer changes the row has.
    await execute_raw_with_schema(
        'DELETE FROM {schema_prefix}"CollectionRowChange" WHERE "rowId" = $1 AND '
        'NOT "ruleCheck" AND "id" NOT IN (SELECT "id" FROM '
        '{schema_prefix}"CollectionRowChange" WHERE "rowId" = $1 '
        f'ORDER BY "at" DESC, "seq" DESC LIMIT {MAX_CHANGES_PER_ROW})',
        row.id,
        client=tx,
    )


async def _diff(
    tx: Any, old: dict[str, Any], new: dict[str, Any], collection: Collection
) -> dict[str, FieldChange]:
    """Each field whose value differs, whole; a link keeps the titles it named
    then, since a row it named may be gone by the time anyone reads it."""
    fields = {f.name: f for f in stored_fields(collection.fields)}
    names = [n for n in dict.fromkeys([*old, *new]) if old.get(n) != new.get(n)]
    linked = [n for n in names if _is_link(fields.get(n))]
    ids = {i for n in linked for v in (old.get(n), new.get(n)) for i in _ids(v)}
    named = await titles.titles(tx, collection.userId, list(ids)) if ids else {}
    return {name: _change_of(fields.get(name), old, new, name, named) for name in names}


def _change_of(
    field: CollectionField | None,
    old: dict[str, Any],
    new: dict[str, Any],
    name: str,
    named: dict[str, str],
) -> FieldChange:
    was, now = old.get(name), new.get(name)
    shown_was, shown_now = _shown(field, was, named), _shown(field, now, named)
    stored = (
        StoredChange(old=was, new=now) if (shown_was, shown_now) != (was, now) else None
    )
    return FieldChange(old=shown_was, new=shown_now, stored=stored)


def _shown(field: CollectionField | None, value: Any, named: dict[str, str]) -> Any:
    if _is_link(field) and value is not None:
        shown = [named.get(i, titles.UNTITLED) for i in _ids(value)]
        return shown if isinstance(value, list) else (shown[0] if shown else None)
    if field is not None and field.type is FieldType.FILE and isinstance(value, list):
        return [str(ref.get("name", "")) for ref in value if isinstance(ref, dict)]
    return value


def _is_link(field: CollectionField | None) -> bool:
    return field is not None and field.type is FieldType.LINK


def _ids(value: Any) -> list[str]:
    if value is None:
        return []
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


def as_change(record: CollectionRowChange) -> RowChange:
    return RowChange.model_validate(
        {
            "id": record.id,
            "at": record.at,
            "row_id": record.rowId,
            "row_title": record.rowTitle,
            "writer": record.writer,
            "kind": record.kind,
            "changes": record.changes if isinstance(record.changes, dict) else {},
            "ran": record.meta if isinstance(record.meta, dict) else None,
            "run_id": record.runId,
            "session_id": record.sessionId,
            "looked_up": record.lookedUp,
        }
    )


async def with_runs(user_id: str, changes: list[RowChange]) -> list[RowChange]:
    """Each change a workflow's run made, with the library entry that opens the run."""
    entries = await library_entries(user_id, [c.run_id for c in changes if c.run_id])
    return [
        (
            c.model_copy(update={"library_agent_id": entries.get(c.run_id)})
            if c.run_id
            else c
        )
        for c in changes
    ]


def _data(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}
