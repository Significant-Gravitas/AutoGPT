"""Links between collections: the rows a link names, the link table kept in
step with each row, and what deleting a linked-to row does.

A link cell holds the target row's id, or a list of ids, like any other value,
so the who-wins rule applies to it unchanged. ``CollectionRowLink`` mirrors the
cells so "which rows point here" is an indexed lookup.
"""

import json
import uuid
from typing import Any

from prisma.models import Collection, CollectionRow, CollectionRowLink

from backend.data.db import execute_raw_with_schema, query_raw_with_schema
from backend.util.json import SafeJson

from . import computed, history, limits, trash
from .fields import FieldSet, coerce, key_text, stored_fields
from .model import (
    CollectionError,
    CollectionField,
    FieldSpec,
    FieldType,
    LinkRef,
    OwnedRowsError,
    Writer,
)
from .rule_model import NO_CAUSE, RuleCause
from .titles import collections_by_id, title_field, titles_by_id

# Rows below a deleted one, and ancestors above a new owner, are walked at most
# this deep; an ownership cycle is refused before it can form.
MAX_DEPTH = 50


async def link_field(
    tx: Any, user_id: str, spec: FieldSpec, *, self_id: str, self_name: str
) -> CollectionField:
    """The field *spec* declares, its link target resolved to a collection of
    the same owner; a collection may link to itself."""
    field = CollectionField(**spec.model_dump(exclude={"target", "many", "owns"}))
    if spec.formula and spec.type is FieldType.LINK:
        raise CollectionError(f"Formula field '{spec.name}' can't be a link")
    if spec.type is not FieldType.LINK:
        if spec.target or spec.many or spec.owns:
            raise CollectionError(
                f"Field '{spec.name}': target, many and owns are for link fields"
            )
        return field
    if not spec.target:
        raise CollectionError(
            f"Link field '{spec.name}' names the collection it links to"
        )
    wanted = spec.target.strip()
    if wanted == self_id or wanted.casefold() == self_name.strip().casefold():
        target_id = self_id
    else:
        target = await _collection(tx, user_id, wanted)
        if target is None:
            raise CollectionError(
                f"Link field '{spec.name}': no collection named '{wanted}'"
            )
        target_id = target.id
    return field.model_copy(
        update={"target": target_id, "many": spec.many, "owns": spec.owns}
    )


async def resolve(
    tx: Any,
    locked: Collection,
    fields: FieldSet,
    values: dict[str, Any],
    *,
    writer: Writer,
    row_id: str | None,
    create_missing: bool = False,
    cause: RuleCause = NO_CAUSE,
) -> dict[str, Any]:
    """*values* with each link cell's keys and ids turned into row ids, refused
    when a row it names is not the owner's."""
    resolved = dict(values)
    for field in fields.links():
        refs = values.get(field.name)
        if refs is None or field.target is None:
            continue
        ids = await _row_ids(
            tx, locked.userId, field, _as_list(refs), writer, create_missing, cause
        )
        if field.owns and row_id is not None:
            await _refuse_ownership_cycle(tx, field, row_id, ids)
        resolved[field.name] = ids if field.many else ids[0]
    return resolved


async def sync(tx: Any, row: CollectionRow, fields: list[CollectionField]) -> None:
    """The link table for *row* rebuilt from its cells."""
    links = [f for f in fields if f.type is FieldType.LINK and f.target]
    if not links:
        return
    await CollectionRowLink.prisma(tx).delete_many(where={"fromRowId": row.id})
    data = row.data if isinstance(row.data, dict) else {}
    entries = [
        {
            "userId": row.userId,
            "fromRowId": row.id,
            "fromCollectionId": row.collectionId,
            "field": field.name,
            "toRowId": to_id,
            "toCollectionId": field.target,
            "owns": field.owns,
        }
        for field in links
        for to_id in _as_list(data.get(field.name))
    ]
    if entries:
        await CollectionRowLink.prisma(tx).create_many(
            data=entries, skip_duplicates=True
        )


async def delete_rows(
    tx: Any,
    user_id: str,
    collection_id: str,
    row_ids: list[str],
    *,
    with_children: bool,
    writer: Writer,
    cause: RuleCause = NO_CAUSE,
) -> int:
    """Deletes the rows and, with *with_children*, the rows that belong to them;
    rows elsewhere that link to a deleted row keep their other values. *cause*
    is the run or chat deleting, recorded on each change it makes."""
    found = await CollectionRow.prisma(tx).find_many(
        where={"id": {"in": row_ids}, "userId": user_id, "collectionId": collection_id}
    )
    ids = {row.id for row in found}
    if not ids:
        return 0
    children = await _descendants(tx, user_id, ids) - ids
    if children and not with_children:
        raise OwnedRowsError(
            f"Deleting {_rows(len(ids))} would also delete the "
            f"{_count(len(children))} that belong to {'it' if len(ids) == 1 else 'them'}",
            len(children),
        )
    doomed = ids | children
    readers = await _readers_of_doomed(tx, user_id, doomed)
    tops = await _tops(tx, user_id, ids, doomed)
    incoming = await _clear_links_to(tx, user_id, doomed, writer, cause)
    going = found + (
        await CollectionRow.prisma(tx).find_many(
            where={"id": {"in": list(children)}, "userId": user_id}
        )
        if children
        else []
    )
    owners = await collections_by_id(user_id, {r.collectionId for r in going}, tx)
    await history.deleted(tx, going, owners, writer, cause)
    await trash.keep(
        tx,
        going,
        owners,
        top_of=tops,
        incoming=incoming,
        writer=writer,
        run_id=cause.run_id,
    )
    deleted = await CollectionRow.prisma(tx).delete_many(
        where={"id": {"in": list(doomed)}, "userId": user_id}
    )
    await _refresh(tx, user_id, readers, writer, cause)
    return deleted


async def refresh_readers_of(
    tx: Any, user_id: str, ids: set[str], *, writer: Writer, cause: RuleCause
) -> None:
    """The formulas of the rows linked to or from *ids*, worked out again."""
    await _refresh(
        tx, user_id, await _readers_of_doomed(tx, user_id, ids), writer, cause
    )


async def owned_by(tx: Any, user_id: str, row_id: str) -> set[str]:
    """The rows that belong to *row_id*, however deep, which its delete takes."""
    return await _descendants(tx, user_id, {row_id}) - {row_id}


async def linked_from(tx: Any, user_id: str, collection_id: str) -> list[str]:
    """Other collections' link fields that point at *collection_id*, as Name.field."""
    others = await Collection.prisma(tx).find_many(
        where={"userId": user_id, "id": {"not": collection_id}}
    )
    return [
        f"{other.name}.{field.name}"
        for other in others
        for field in stored_fields(other.fields)
        if field.type is FieldType.LINK and field.target == collection_id
    ]


async def link_refs(
    user_id: str, rows: list[CollectionRow], fields: list[CollectionField]
) -> dict[str, dict[str, list[LinkRef]]]:
    """Per row and link field, the rows it links to with their titles."""
    links = [f for f in fields if f.type is FieldType.LINK]
    wanted = {
        i for row in rows for f in links for i in _as_list(_data(row).get(f.name))
    }
    if not wanted:
        return {}
    titles = await titles_by_id(user_id, list(wanted))
    return {
        row.id: {
            f.name: [titles[i] for i in _as_list(_data(row).get(f.name)) if i in titles]
            for f in links
            if _data(row).get(f.name) is not None
        }
        for row in rows
    }


async def held_titles(
    user_id: str, rows: list[CollectionRow], fields: list[CollectionField]
) -> dict[str, dict[str, list[str]]]:
    """Per row and link field, the titles of the rows a held value would link."""
    links = [f for f in fields if f.type is FieldType.LINK]
    held = {
        row.id: row.pending if isinstance(row.pending, dict) else {} for row in rows
    }
    wanted = {
        i for row in rows for f in links for i in _as_list(held[row.id].get(f.name))
    }
    if not wanted:
        return {}
    titles = await titles_by_id(user_id, list(wanted))
    return {
        row.id: {
            f.name: [
                titles[i].title for i in _as_list(held[row.id][f.name]) if i in titles
            ]
            for f in links
            if f.name in held[row.id]
        }
        for row in rows
    }


async def hop_values(
    user_id: str, rows: list[CollectionRow], fields: FieldSet, paths: list[str]
) -> dict[str, dict[str, Any]]:
    """Per row, each ``link.field`` value read from the first row the link names.
    A path that is the whole name of one of the row's own fields is that field."""
    hops = [
        (path, *path.split(".", 1))
        for path in paths
        if "." in path and fields.find(path) is None
    ]
    targets = {
        i
        for row in rows
        for _, link, _rest in hops
        if (f := fields.find(link)) and f.type is FieldType.LINK
        for i in _as_list(_data(row).get(f.name))[:1]
    }
    if not targets:
        return {}
    linked = await CollectionRow.prisma().find_many(
        where={"id": {"in": list(targets)}, "userId": user_id}
    )
    collections = await collections_by_id(user_id, {r.collectionId for r in linked})
    by_id = {r.id: r for r in linked}
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        for path, link, name in hops:
            field = fields.find(link)
            if field is None or field.type is not FieldType.LINK:
                continue
            first = _as_list(_data(row).get(field.name))[:1]
            target = by_id.get(first[0]) if first else None
            if target is None:
                continue
            held = FieldSet(stored_fields(collections[target.collectionId].fields))
            found = held.find(name)
            if found is not None:
                out.setdefault(row.id, {})[path] = _data(target).get(found.name)
    return out


async def search_titles(
    user_id: str, collection: Collection, search: str, limit: int
) -> list[LinkRef]:
    """Rows of *collection* whose title or key contains *search*, by title."""
    title = title_field(collection)
    pattern = f"%{_escape_like(search.strip())}%"
    rows = await query_raw_with_schema(
        'SELECT r."id" FROM {schema_prefix}"CollectionRow" r '
        'WHERE r."userId" = $1 AND r."collectionId" = $2 AND '
        "(coalesce(r.\"data\" ->> $3, '') ILIKE $4 ESCAPE '\\' OR "
        "coalesce(r.\"key\", '') ILIKE $4 ESCAPE '\\') "
        'ORDER BY lower(coalesce(r."data" ->> $3, r."key", \'\')), r."id" LIMIT $5',
        user_id,
        collection.id,
        title or "",
        pattern,
        limit,
    )
    titles = await titles_by_id(user_id, [r["id"] for r in rows])
    return [titles[r["id"]] for r in rows if r["id"] in titles]


async def _row_ids(
    tx: Any,
    user_id: str,
    field: CollectionField,
    refs: list[str],
    writer: Writer,
    create_missing: bool,
    cause: RuleCause,
) -> list[str]:
    assert field.target is not None
    target = await _collection(tx, user_id, field.target)
    if target is None:
        raise CollectionError(
            f"The collection '{field.name}' links to no longer exists"
        )
    keys = {ref: _as_key(target, ref) for ref in refs}
    found = await CollectionRow.prisma(tx).find_many(
        where={
            "userId": user_id,
            "collectionId": target.id,
            "OR": [
                {"id": {"in": refs}},
                {"key": {"in": [k for k in keys.values() if k is not None]}},
            ],
        }
    )
    by_id = {row.id: row.id for row in found}
    by_key = {row.key: row.id for row in found if row.key is not None}
    ids: list[str] = []
    for ref in refs:
        row_id = by_id.get(ref) or by_key.get(keys[ref] or "")
        if row_id is None and create_missing:
            row_id = await _add_by_key(tx, target, keys[ref], writer, cause)
        if row_id is None:
            raise CollectionError(
                f"Field '{field.name}': '{target.name}' has no row with the key or id '{ref}'"
            )
        ids.append(row_id)
    return list(dict.fromkeys(ids))


async def _add_by_key(
    tx: Any, target: Collection, key: str | None, writer: Writer, cause: RuleCause
) -> str:
    """A row holding only *key* in *target*; one row however many writers add it."""
    fields = FieldSet(stored_fields(target.fields))
    key_field = fields.find(target.keyField) if target.keyField else None
    if key_field is None or key is None:
        raise CollectionError(
            f"'{target.name}' has no key field, so a missing row can't be added to it"
        )
    current = await Collection.prisma(tx).find_unique(where={"id": target.id})
    limits.refuse_when_full(
        target.name,
        limits.held(current) if current else 0,
        await limits.user_rows(tx, target.userId),
    )
    data = json.dumps({key_field.name: coerce(key_field, key)})
    # ON CONFLICT, not a create: a unique violation would abort the transaction.
    inserted = await execute_raw_with_schema(
        'INSERT INTO {schema_prefix}"CollectionRow" '
        '("id", "collectionId", "userId", "key", "data", "sourceData", "writtenBy") '
        "VALUES ($1, $2, $3, $4, $5::jsonb, $5::jsonb, $6) "
        'ON CONFLICT ("collectionId", "key") DO NOTHING',
        str(uuid.uuid4()),
        target.id,
        target.userId,
        key,
        data,
        writer,
        client=tx,
    )
    row = await CollectionRow.prisma(tx).find_first(
        where={"collectionId": target.id, "key": key}
    )
    assert row is not None
    if inserted:
        # The write's own cause, so a rule's run creating a row keeps its loop guard.
        await history.created(tx, row, target, cause)
    await computed.refresh_rows(
        tx, target.userId, target, [row.id], writer=writer, record=False
    )
    return row.id


async def _refuse_ownership_cycle(
    tx: Any, field: CollectionField, row_id: str, ids: list[str]
) -> None:
    """A row cannot belong to itself, or to a row that belongs to it."""
    # UNION over the id alone stops at a row already reached, so the walk ends
    # however deep the tree; a depth cap would miss an owner above it.
    found = await query_raw_with_schema(
        "WITH RECURSIVE up(id) AS ("
        "SELECT unnest($1::text[]) UNION "
        'SELECT l."toRowId" FROM {schema_prefix}"CollectionRowLink" l '
        'JOIN up ON l."fromRowId" = up.id WHERE l."owns"'
        ") SELECT 1 AS hit FROM up WHERE id = $2 LIMIT 1",
        ids,
        row_id,
        client=tx,
    )
    if found:
        raise CollectionError(
            f"Field '{field.name}': a row can't belong to itself or to a row that "
            "belongs to it"
        )


async def _descendants(tx: Any, user_id: str, ids: set[str]) -> set[str]:
    rows = await query_raw_with_schema(
        "WITH RECURSIVE down(id) AS ("
        "SELECT unnest($1::text[]) UNION "
        'SELECT l."fromRowId" FROM {schema_prefix}"CollectionRowLink" l '
        'JOIN down ON l."toRowId" = down.id WHERE l."owns" AND l."userId" = $2'
        ") SELECT id FROM down",
        list(ids),
        user_id,
        client=tx,
    )
    return {row["id"] for row in rows}


async def _readers_of_doomed(
    tx: Any, user_id: str, doomed: set[str]
) -> dict[str, set[str]]:
    """Per collection, the rows that stay and either link to a doomed row or
    are linked from one: the rows whose formulas may read it."""
    either = await CollectionRowLink.prisma(tx).find_many(
        where={
            "userId": user_id,
            "OR": [
                {"toRowId": {"in": list(doomed)}},
                {"fromRowId": {"in": list(doomed)}},
            ],
        }
    )
    readers: dict[str, set[str]] = {}
    for link in either:
        if link.fromRowId not in doomed:
            readers.setdefault(link.fromCollectionId, set()).add(link.fromRowId)
        if link.toRowId not in doomed:
            readers.setdefault(link.toCollectionId, set()).add(link.toRowId)
    return readers


async def _refresh(
    tx: Any,
    user_id: str,
    readers: dict[str, set[str]],
    writer: Writer,
    cause: RuleCause,
) -> None:
    reading = await collections_by_id(user_id, set(readers), tx)
    for collection_id, stale in readers.items():
        if collection_id in reading:
            await computed.refresh_rows(
                tx,
                user_id,
                reading[collection_id],
                sorted(stale),
                writer=writer,
                cause=cause,
            )


async def _tops(
    tx: Any, user_id: str, ids: set[str], doomed: set[str]
) -> dict[str, str]:
    """Each row going with a deleted one, by the deleted row it belongs to."""
    children = doomed - ids
    if not children:
        return {}
    owned = await CollectionRowLink.prisma(tx).find_many(
        where={"userId": user_id, "owns": True, "fromRowId": {"in": sorted(children)}}
    )
    parent: dict[str, str] = {}
    for link in sorted(owned, key=lambda link: link.toRowId):
        if link.toRowId in doomed:
            parent.setdefault(link.fromRowId, link.toRowId)
    tops: dict[str, str] = {}
    for child in children:
        at, seen = child, {child}
        while at not in ids and parent.get(at) not in (None, *seen):
            at = parent[at]
            seen.add(at)
        tops[child] = at if at in ids else min(ids)
    return tops


async def _clear_links_to(
    tx: Any, user_id: str, doomed: set[str], writer: Writer, cause: RuleCause
) -> dict[str, list[dict[str, Any]]]:
    """Each row that stays drops the deleted rows from its link cells; per
    deleted row, the cells that linked to it and what each held before."""
    pointing = await CollectionRowLink.prisma(tx).find_many(
        where={"userId": user_id, "toRowId": {"in": list(doomed)}}
    )
    gone: dict[str, set[str]] = {}
    for link in pointing:
        if link.fromRowId not in doomed:
            gone.setdefault(link.fromRowId, set()).add(link.field)
    if gone:
        # Locked before they are read: this delete holds only its own collection,
        # so an edit to a row in another could otherwise commit between the two.
        await query_raw_with_schema(
            'SELECT "id" FROM {schema_prefix}"CollectionRow" '
            'WHERE "id" = ANY($1::text[]) ORDER BY "id" FOR UPDATE',
            sorted(gone),
            client=tx,
        )
    owners = await collections_by_id(
        user_id, {link.fromCollectionId for link in pointing}, tx
    )
    before: dict[str, dict[str, Any]] = {}
    for row_id, names in gone.items():
        row = await CollectionRow.prisma(tx).find_unique(where={"id": row_id})
        if row is None or row.collectionId not in owners:
            continue
        before[row_id] = _data(row)
        data, pending = _data(row), (
            dict(row.pending) if isinstance(row.pending, dict) else {}
        )
        for name in names:
            data[name] = _without(data.get(name), doomed)
            if name in pending:
                pending[name] = _without(pending[name], doomed)
        await history.links_cleared(
            tx, row, data, owners[row.collectionId], writer, cause
        )
        await CollectionRow.prisma(tx).update(
            where={"id": row_id},
            data={
                "data": SafeJson(data),
                "pending": SafeJson(pending),
                "revision": {"increment": 1},
            },
        )
    incoming: dict[str, list[dict[str, Any]]] = {}
    for link in pointing:
        if link.fromRowId in before:
            incoming.setdefault(link.toRowId, []).append(
                {
                    "row_id": link.fromRowId,
                    "field": link.field,
                    "before": before[link.fromRowId].get(link.field),
                }
            )
    return incoming


async def _collection(tx: Any, user_id: str, ref: str) -> Collection | None:
    by_id = await Collection.prisma(tx).find_first(where={"id": ref, "userId": user_id})
    if by_id is not None:
        return by_id
    return await Collection.prisma(tx).find_first(
        where={"userId": user_id, "nameKey": ref.strip().casefold()}
    )


def _as_key(target: Collection, ref: str) -> str | None:
    fields = FieldSet(stored_fields(target.fields))
    key_field = fields.find(target.keyField) if target.keyField else None
    if key_field is None:
        return None
    try:
        return key_text(coerce(key_field, ref))
    except (TypeError, ValueError):
        return ref


def _without(value: Any, doomed: set[str]) -> Any:
    if isinstance(value, list):
        return [v for v in value if v not in doomed]
    return None if value in doomed else value


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    return [str(v) for v in value] if isinstance(value, list) else [str(value)]


def _data(row: CollectionRow) -> dict[str, Any]:
    return dict(row.data) if isinstance(row.data, dict) else {}


def _rows(n: int) -> str:
    return "the row" if n == 1 else f"the {n} rows"


def _count(n: int) -> str:
    return "1 row" if n == 1 else f"{n} rows"


def _escape_like(text: str) -> str:
    return text.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
