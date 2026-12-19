"""A deleted row brought back with the rows that went with it, under their own
ids, and the links that rows which stayed had to them put back where nobody has
changed those cells since."""

from typing import Any

from prisma.models import Collection, CollectionDeletedRow, CollectionRow

from backend.data.db import query_raw_with_schema
from backend.util.json import SafeJson

from . import computed, history, links, titles, trash
from .fields import FieldSet, coerce, key_text, stored_fields
from .model import OWNER, CollectionError, FieldType, RowNotFoundError
from .rule_model import TAKE_BACK
from .undo_model import RestoreResult


async def restore(
    tx: Any,
    user_id: str,
    locked: Collection,
    row_id: str,
    *,
    leave: set[tuple[str, str]] | None = None,
) -> RestoreResult:
    """The batch *row_id* heads, back in place; refused when a key it held is
    another row's now. Values for fields since removed, or that no longer fit,
    are left out, as are links to rows that are gone. The (row, field) cells in
    *leave* get no link back: the caller sets them itself."""
    kept = await trash.batch(tx, user_id, row_id)
    if kept[0].collectionId != locked.id:
        raise RowNotFoundError(f"'{locked.name}' has no deleted row with id '{row_id}'")
    owners = await titles.collections_by_id(user_id, {k.collectionId for k in kept}, tx)
    keys = {
        k.id: _key(k, owners[k.collectionId]) for k in kept if k.collectionId in owners
    }
    await _refuse_taken_keys(tx, kept, owners, keys)
    ids = {k.id for k in kept}
    # Each row a link may name, by its collection, so a field linking elsewhere now
    # takes none of them.
    alive = {k.id: k.collectionId for k in kept} | await _live(
        tx, user_id, _linked_ids(kept, owners)
    )
    restored = [
        await _insert(
            tx,
            k,
            FieldSet(stored_fields(owners[k.collectionId].fields)),
            alive,
            keys[k.id],
        )
        for k in kept
        if k.collectionId in owners
    ]
    for row in restored:
        fields = FieldSet(stored_fields(owners[row.collectionId].fields))
        # Checked as each row's links go in, so a loop between two of them is found.
        await links.refuse_ownership_cycles(tx, fields, row.id, _dict(row.data))
        await links.sync(tx, row, fields.fields)
    relinked = await _relink(tx, user_id, kept, alive, leave or set())
    for collection_id in {r.collectionId for r in restored}:
        await computed.refresh_rows(
            tx,
            user_id,
            owners[collection_id],
            [r.id for r in restored if r.collectionId == collection_id],
            writer=OWNER,
            record=False,
        )
    await links.refresh_readers_of(tx, user_id, ids, writer=OWNER, cause=TAKE_BACK)
    for row in await CollectionRow.prisma(tx).find_many(
        where={"id": {"in": [r.id for r in restored]}}
    ):
        await history.restored(tx, row, owners[row.collectionId])
    await CollectionDeletedRow.prisma(tx).delete_many(
        where={"userId": user_id, "id": {"in": sorted(ids)}}
    )
    return RestoreResult(
        row_id=kept[0].id,
        title=kept[0].rowTitle,
        restored=len(restored),
        relinked=relinked,
    )


def _key(kept: CollectionDeletedRow, owner: Collection) -> str | None:
    """The row's key under the collection's key field now, which may not be the
    field it was deleted under."""
    if not owner.keyField:
        return None
    fields = FieldSet(stored_fields(owner.fields))
    return key_text(_fit(fields, _dict(kept.data), {}).get(owner.keyField))


async def _refuse_taken_keys(
    tx: Any,
    kept: list[CollectionDeletedRow],
    owners: dict[str, Collection],
    keys: dict[str, str | None],
) -> None:
    coming: set[tuple[str, str]] = set()
    for k in kept:
        key = keys.get(k.id)
        if key is None:
            continue
        owner = owners[k.collectionId]
        if (k.collectionId, key) in coming:
            raise CollectionError(
                f"Two rows coming back to '{owner.name}' have {owner.keyField} "
                f"'{key}', so '{k.rowTitle}' can't come back"
            )
        coming.add((k.collectionId, key))
        clash = await CollectionRow.prisma(tx).find_first(
            where={"collectionId": k.collectionId, "key": key}
        )
        if clash is not None:
            raise CollectionError(
                f"'{owner.name}' has a row with {owner.keyField} '{key}' again, so "
                f"'{k.rowTitle}' can't come back; rename or delete that row first"
            )


async def _insert(
    tx: Any,
    kept: CollectionDeletedRow,
    fields: FieldSet,
    alive: dict[str, str],
    key: str | None,
) -> CollectionRow:
    data = _fit(fields, _dict(kept.data), alive)
    pending = _fit(fields, _dict(kept.pending), alive)
    held_from = {
        field.name: where
        for name, where in _dict(kept.pendingFrom).items()
        if (field := fields.find(name)) and field.name in pending
    }
    taken = (
        await CollectionRow.prisma(tx).find_first(
            where={"collectionId": kept.collectionId, "writeId": kept.writeId}
        )
        if kept.writeId
        else None
    )
    return await CollectionRow.prisma(tx).create(
        data={
            "id": kept.id,
            "collectionId": kept.collectionId,
            "userId": kept.userId,
            "key": key,
            "writeId": None if taken else kept.writeId,
            "data": SafeJson(data),
            "sourceData": SafeJson(_known(fields, _dict(kept.sourceData))),
            "pending": SafeJson(pending),
            "pendingFrom": SafeJson(held_from),
            "manualFields": [
                f.name
                for m in kept.manualFields
                if (f := fields.find(m)) and f.name in data
            ],
            "writtenBy": kept.writtenBy,
            "revision": kept.revision + 1,
            "createdAt": kept.createdAt,
        }
    )


def _fit(
    fields: FieldSet, values: dict[str, Any], alive: dict[str, str]
) -> dict[str, Any]:
    """*values* the fields as they are now still take."""
    fitted: dict[str, Any] = {}
    for name, value in values.items():
        field = fields.find(name)
        if field is None or field.formula:
            continue
        # A cleared cell stays cleared, with the protection or proposal it carries.
        if value is None:
            fitted[field.name] = None
            continue
        try:
            typed = coerce(field, value)
        except (TypeError, ValueError):
            continue
        if field.type is FieldType.LINK:
            typed = _alive(typed, alive, field.target)
        if field.type in (FieldType.SELECT, FieldType.MULTI_SELECT):
            typed = _offered(field.options, typed)
        if typed is not None:
            fitted[field.name] = typed
    return fitted


def _known(fields: FieldSet, values: dict[str, Any]) -> dict[str, Any]:
    return {f.name: v for n, v in values.items() if (f := fields.find(n))}


async def _relink(
    tx: Any,
    user_id: str,
    kept: list[CollectionDeletedRow],
    alive: dict[str, str],
    leave: set[tuple[str, str]],
) -> int:
    """The link cells rows that stayed lost to the delete, put back where the
    cell has only lost links since."""
    cells: dict[tuple[str, str], Any] = {}
    for k in kept:
        for cell in k.incoming if isinstance(k.incoming, list) else []:
            if isinstance(cell, dict) and "row_id" in cell and "field" in cell:
                cells.setdefault((cell["row_id"], cell["field"]), cell.get("before"))
    relinked = 0
    for (row_id, name), before in cells.items():
        # Held as the write below holds it, so an edit committed meanwhile is read.
        await query_raw_with_schema(
            'SELECT "id" FROM {schema_prefix}"CollectionRow" WHERE "id" = $1 '
            'AND "userId" = $2 FOR NO KEY UPDATE',
            row_id,
            user_id,
            client=tx,
        )
        row = await CollectionRow.prisma(tx).find_first(
            where={"id": row_id, "userId": user_id}
        )
        if row is None:
            continue
        collection = await Collection.prisma(tx).find_unique(
            where={"id": row.collectionId}
        )
        field = (
            FieldSet(stored_fields(collection.fields)).find(name)
            if collection
            else None
        )
        if collection is None or field is None or field.type is not FieldType.LINK:
            continue
        if (row.id, field.name) in leave:
            continue
        data = _dict(row.data)
        now, was = _ids(data.get(field.name)), _ids(before)
        if not set(now) <= set(was):
            continue
        back = [i for i in was if alive.get(i) == field.target or i in now]
        if back == now:
            continue
        data[field.name] = back if field.many else (back[0] if back else None)
        await links.refuse_ownership_cycles(
            tx,
            FieldSet(stored_fields(collection.fields)),
            row.id,
            {field.name: data[field.name]},
        )
        updated = await CollectionRow.prisma(tx).update(
            where={"id": row.id},
            data={"data": SafeJson(data), "revision": {"increment": 1}},
        )
        assert updated is not None
        await links.sync(tx, updated, stored_fields(collection.fields))
        await history.relinked(tx, row, updated, collection)
        relinked += 1
    return relinked


async def _live(tx: Any, user_id: str, ids: set[str]) -> dict[str, str]:
    if not ids:
        return {}
    found = await CollectionRow.prisma(tx).find_many(
        where={"id": {"in": sorted(ids)}, "userId": user_id}
    )
    return {r.id: r.collectionId for r in found}


def _linked_ids(
    kept: list[CollectionDeletedRow], owners: dict[str, Collection]
) -> set[str]:
    linked: set[str] = set()
    for k in kept:
        if k.collectionId not in owners:
            continue
        fields = FieldSet(stored_fields(owners[k.collectionId].fields))
        # Under the names the fields had then, as _fit reads them, held ones too.
        for values in (_dict(k.data), _dict(k.pending)):
            for name, value in values.items():
                field = fields.find(name)
                if field is not None and field.type is FieldType.LINK:
                    linked.update(_ids(value))
    return linked


def _alive(value: Any, alive: dict[str, str], target: str | None) -> Any:
    if isinstance(value, list):
        kept = [v for v in value if alive.get(v) == target]
        return kept or None
    return value if alive.get(value) == target else None


def _offered(options: list[str], value: Any) -> Any:
    if isinstance(value, list):
        kept = [v for v in value if v in options]
        return kept or None
    return value if value in options else None


def _ids(value: Any) -> list[str]:
    if value is None:
        return []
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


def _dict(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, dict) else {}
