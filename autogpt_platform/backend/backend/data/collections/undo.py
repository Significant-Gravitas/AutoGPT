"""Taking back what was written: one change put back, or everything one run
wrote. A value is put back only while its cell still holds what the change
wrote, and a row is undone only while nothing outside the run has changed it,
so an undo never overwrites a later edit."""

from datetime import datetime
from typing import Any, Literal

from prisma.models import (
    Collection,
    CollectionDeletedRow,
    CollectionRow,
    CollectionRowChange,
)
from pydantic import BaseModel, Field

from backend.data.db import query_raw_with_schema

from . import history, titles
from .fields import FieldSet, coerce, stored_fields
from .merge import RowState
from .model import (
    MAX_CHANGES_PER_ROW,
    CollectionError,
    FieldType,
    RowChange,
    RowNotFoundError,
)
from .undo_model import RunWrite, RunWrites

# Kinds whose values can be put back: a deleted row is restored instead, and
# an added one deleted.
PUT_BACK_KINDS = ("changed", "accepted", "put_back")
RUN_ROWS_LISTED = 100

Did = Literal["added", "changed", "deleted"]


async def values_to_put_back(
    tx: Any, user_id: str, locked: Collection, change_id: str
) -> tuple[CollectionRow, dict[str, Any], list[str]]:
    """The row a change wrote, the old value of each field still holding what
    it wrote, and the fields that changed since."""
    record = await CollectionRowChange.prisma(tx).find_first(
        where={"id": change_id, "userId": user_id, "collectionId": locked.id}
    )
    if record is None:
        raise RowNotFoundError(f"'{locked.name}' has no change with id '{change_id}'")
    change = history.as_change(record)
    if change.kind not in PUT_BACK_KINDS or change.row_id is None:
        raise CollectionError("Only a change to a row's values can be put back")
    row = await CollectionRow.prisma(tx).find_first(
        where={"id": change.row_id, "collectionId": locked.id}
    )
    if row is None:
        raise CollectionError("That row was deleted; restore it first")
    fields = FieldSet(stored_fields(locked.fields))
    held = still_held(fields, _dict(row.data), change)
    if not held:
        raise CollectionError(
            "Every value that change wrote has changed since, so nothing was put back"
        )
    # The change names fields as they were called then; *held* as they are now.
    was = {
        f.name: v.stored_or_shown().old
        for n, v in change.changes.items()
        if (f := fields.find(n))
    }
    fitted = fitting(fields, {name: was[name] for name in held})
    if not fitted:
        raise CollectionError(
            "What that change replaced no longer fits its fields, so nothing was "
            "put back"
        )
    values = await without_gone_links(tx, user_id, fields, fitted)
    if not values:
        raise CollectionError(
            "The rows that change linked to were deleted, so nothing was put back"
        )
    written = [
        f.name for n in change.changes if (f := fields.find(n)) and not f.formula
    ]
    return row, values, sorted(set(written) - set(values))


def still_held(fields: FieldSet, data: dict[str, Any], change: RowChange) -> list[str]:
    """The fields whose cell still holds what *change* wrote, formulas aside."""
    if change.kind not in PUT_BACK_KINDS:
        return []
    held = []
    for name, values in change.changes.items():
        field = fields.find(name)
        if field is None or field.formula:
            continue
        if data.get(field.name) == values.stored_or_shown().new:
            held.append(field.name)
    return held


def fitting(fields: FieldSet, values: dict[str, Any]) -> dict[str, Any]:
    """*values* under their fields' names now, each as its field takes it; a
    field since removed, or a value its field no longer takes, is left out."""
    fitted: dict[str, Any] = {}
    for name, value in values.items():
        field = fields.find(name)
        if field is None:
            continue
        try:
            fitted[field.name] = coerce(field, value)
        except (TypeError, ValueError):
            continue
    return fitted


def undo_write(state: RowState, values: dict[str, Any]) -> RowState:
    """*values* back in place as automated values, so the next automated write
    applies rather than waiting beside the cell."""
    undone = state.model_copy(deep=True)
    for name, value in values.items():
        undone.data[name] = value
        undone.source[name] = value
        undone.drop_held(name)
    return undone


class RowPlan(BaseModel):
    """What undoing one run does to one row it wrote."""

    row_id: str
    collection_id: str
    title: str
    added: bool = False
    deleted: bool = False
    top: bool = False
    # Field -> (value before the run's first change, value after its last).
    fields: dict[str, tuple[Any, Any]] = Field(default_factory=dict)
    held: dict[str, Any] = Field(default_factory=dict)
    last_at: datetime | None = None
    last_seq: int = 0
    change_ids: set[str] = Field(default_factory=set)
    changed_since: bool = False
    # The row's history may have lost the run's first changes to its limit.
    cut: bool = False
    alive: bool = False
    kept: bool = False

    @property
    def did(self) -> Did:
        if self.added:
            return "added"
        return "deleted" if self.deleted else "changed"

    @property
    def undoable(self) -> bool:
        # A row the run both added and deleted is as it was before the run.
        if self.changed_since or self.cut or (self.added and self.deleted):
            return False
        if self.deleted:
            return self.kept
        return self.alive


async def run_collections(tx: Any, user_id: str, run_id: str) -> set[str]:
    """The collections the run wrote rows in."""
    found = await query_raw_with_schema(
        'SELECT DISTINCT "collectionId" FROM {schema_prefix}"CollectionRowChange" '
        'WHERE "userId" = $1 AND "runId" = $2 AND "kind" <> $3',
        user_id,
        run_id,
        "rule_ran",
        client=tx,
    )
    return {str(r["collectionId"]) for r in found}


async def run_plan(tx: Any, user_id: str, run_id: str) -> list[RowPlan]:
    """Per row the run wrote, oldest first, what it did and whether anything
    outside the run changed the row after."""
    records = await CollectionRowChange.prisma(tx).find_many(
        where={"userId": user_id, "runId": run_id, "kind": {"not": "rule_ran"}},
        order=[{"at": "asc"}, {"seq": "asc"}],
    )
    plans: dict[str, RowPlan] = {}
    for record in records:
        if record.rowId is None:
            continue
        plan = plans.setdefault(
            record.rowId,
            RowPlan(
                row_id=record.rowId,
                collection_id=record.collectionId,
                title=record.rowTitle,
            ),
        )
        _add(plan, history.as_change(record))
        plan.last_at, plan.last_seq = record.at, record.seq
        plan.change_ids.add(record.id)
    if not plans:
        return []
    await _mark_state(tx, user_id, plans)
    return list(plans.values())


async def run_writes(tx: Any, user_id: str, run_id: str) -> RunWrites:
    plans = await run_plan(tx, user_id, run_id)
    names = await titles.collections_by_id(
        user_id, {p.collection_id for p in plans}, tx
    )
    return RunWrites(
        rows=[
            RunWrite(
                collection_id=p.collection_id,
                collection_name=(
                    names[p.collection_id].name if p.collection_id in names else ""
                ),
                row_id=p.row_id,
                row_title=p.title,
                did=p.did,
                fields=sorted({*p.fields, *p.held}),
                undoable=p.undoable,
                changed_since=p.changed_since,
                row_gone=not p.alive,
            )
            for p in plans[:RUN_ROWS_LISTED]
        ],
        total=len(plans),
        undoable=sum(p.undoable for p in plans),
    )


def _add(plan: RowPlan, change: RowChange) -> None:
    if change.kind == "created":
        plan.added = True
    elif change.kind == "deleted":
        plan.deleted = True
    elif change.kind == "held":
        for name, values in change.changes.items():
            plan.held[name] = values.stored_or_shown().new
    else:
        for name, values in change.changes.items():
            stored = values.stored_or_shown()
            first = plan.fields.get(name, (stored.old, stored.new))[0]
            plan.fields[name] = (first, stored.new)


async def _mark_state(tx: Any, user_id: str, plans: dict[str, RowPlan]) -> None:
    ids = sorted(plans)
    alive = await CollectionRow.prisma(tx).find_many(
        where={"id": {"in": ids}, "userId": user_id}
    )
    kept = await CollectionDeletedRow.prisma(tx).find_many(
        where={"id": {"in": ids}, "userId": user_id}
    )
    first_at = min(p.last_at for p in plans.values() if p.last_at)
    later = await CollectionRowChange.prisma(tx).find_many(
        where={
            "userId": user_id,
            "rowId": {"in": ids},
            "at": {"gte": first_at},
            "kind": {"not": "rule_ran"},
        }
    )
    # A row at its record limit whose oldest record is the run's may have lost
    # the run's first records, and with them the value from before the run.
    oldest = await query_raw_with_schema(
        'SELECT DISTINCT ON ("rowId") "rowId", "id", '
        'count(*) OVER (PARTITION BY "rowId")::int AS n '
        'FROM {schema_prefix}"CollectionRowChange" '
        'WHERE "userId" = $1 AND "rowId" = ANY($2::text[]) '
        'ORDER BY "rowId", "at", "seq"',
        user_id,
        ids,
        client=tx,
    )
    for found in oldest:
        plan = plans[found["rowId"]]
        if int(found["n"]) >= MAX_CHANGES_PER_ROW and found["id"] in plan.change_ids:
            plan.cut = not plan.added
    for row in alive:
        plans[row.id].alive = True
    for row in kept:
        plans[row.id].kept = True
        plans[row.id].top = row.top
    for change in later:
        plan = plans.get(change.rowId or "")
        if plan is None or change.id in plan.change_ids or plan.last_at is None:
            continue
        # Within one moment, only a change written after the run's last is later.
        if (change.at, change.seq) > (plan.last_at, plan.last_seq):
            plan.changed_since = True


async def without_gone_links(
    tx: Any, user_id: str, fields: FieldSet, values: dict[str, Any]
) -> dict[str, Any]:
    """*values* with each link to a row that is gone left out."""
    linked = {
        name: _ids(value)
        for name, value in values.items()
        if (f := fields.find(name)) and f.type is FieldType.LINK
    }
    wanted = {i for ids in linked.values() for i in ids}
    if not wanted:
        return values
    found = await CollectionRow.prisma(tx).find_many(
        where={"id": {"in": sorted(wanted)}, "userId": user_id}
    )
    alive = {r.id for r in found}
    kept = dict(values)
    for name, ids in linked.items():
        if not ids:
            continue
        field = fields.require(name)
        back = [i for i in ids if i in alive]
        if len(back) < len(ids) and not (field.many and back):
            kept.pop(name)
            continue
        kept[name] = back if field.many else back[0]
    return kept


def _ids(value: Any) -> list[str]:
    if value is None:
        return []
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


def _dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}
