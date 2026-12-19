"""Changes to a collection's shape, its name, fields and key, by the owner or
Otto. Never a workflow's: a block can only add fields, by writing them.
"""

import json
from typing import Annotated, Any

from prisma.models import Collection, CollectionRow, CollectionRowLink
from pydantic import BaseModel, Field

from backend.data.db import execute_raw_with_schema, query_raw_with_schema
from backend.util.json import SafeJson, sanitize_string

from . import computed, links, views
from .fields import (
    FieldSet,
    as_stored,
    check_field_name,
    check_key_field,
    check_title_field,
    key_text,
    name_key,
    stored_fields,
    written_size,
)
from .model import (
    MAX_FIELD_NAME_CHARS,
    MAX_FIELDS,
    MAX_FORMULA_CHARS,
    MAX_FORMULAS,
    MAX_NAME_CHARS,
    MAX_ROW_BYTES,
    CollectionError,
    CollectionField,
    FieldSpec,
    FieldType,
)

FieldName = Annotated[str, Field(min_length=1, max_length=MAX_FIELD_NAME_CHARS)]
_CHOICES = {FieldType.SELECT, FieldType.MULTI_SELECT}
# Each type change reads and rewrites every row, so one request carries a few.
MAX_TYPE_CHANGES = 5
# Rows a type change reads, and writes, in one statement.
RETYPE_BATCH = 500


class FieldRename(BaseModel):
    field: FieldName
    to: FieldName


class TypeChange(BaseModel):
    field: FieldName
    type: FieldType


class FormulaChange(BaseModel):
    field: FieldName
    formula: str = Field(min_length=1, max_length=MAX_FORMULA_CHARS)


class SchemaChange(BaseModel):
    rename: str | None = Field(default=None, min_length=1, max_length=MAX_NAME_CHARS)
    add_fields: list[FieldSpec] = Field(default_factory=list, max_length=MAX_FIELDS)
    remove_fields: list[Annotated[str, Field(max_length=MAX_FIELD_NAME_CHARS)]] = Field(
        default_factory=list, max_length=MAX_FIELDS
    )
    key_field: str | None = Field(default=None, max_length=MAX_FIELD_NAME_CHARS)
    clear_key: bool = False
    rename_fields: list[FieldRename] = Field(
        default_factory=list, max_length=MAX_FIELDS
    )
    change_types: list[TypeChange] = Field(
        default_factory=list, max_length=MAX_TYPE_CHANGES
    )
    change_formulas: list[FormulaChange] = Field(
        default_factory=list, max_length=MAX_FORMULAS
    )
    title_field: str | None = Field(
        default=None,
        max_length=MAX_FIELD_NAME_CHARS,
        description="The field a row is shown by where it is linked.",
    )
    clear_title: bool = False

    def recomputes(self) -> bool:
        """Whether the change can move a formula's value in rows already there."""
        return bool(
            self.change_formulas
            or self.change_types
            or any(spec.formula for spec in self.add_fields)
            or self.adds_back()
        )

    def adds_back(self) -> bool:
        """Whether a removed field can come back with its cells empty: by any name
        it had, so any change that both removes and adds fields."""
        return bool(self.remove_fields and self.add_fields)


async def apply_schema_change(
    tx: Any,
    locked: Collection,
    change: SchemaChange,
    user_id: str,
    *,
    outside: bool,
    zone: str = "UTC",
) -> Collection:
    """*outside*: the change is not the owner's, so a name it gives is outside text.
    A retype reads a time typed without a zone in *zone*, the owner's."""
    fields = FieldSet(stored_fields(locked.fields), zone=zone)
    key_field = locked.keyField
    title_field = locked.titleField
    renames: dict[str, str] = {}
    key_removed = False
    for name in change.remove_fields:
        removed = fields.require(name)
        fields.fields.remove(removed)
        fields.changed = True
        await _strip_field(tx, locked.id, removed.name)
        if key_field == removed.name:
            key_field, key_removed = None, True
        if title_field == removed.name:
            title_field = None
    for rename in change.rename_fields:
        old = fields.require(rename.field)
        # Cleaned as the stored field list will be, so the rows' key matches it.
        new = sanitize_string(rename.to).strip()
        check_field_name(new)
        clash = fields.find(new)
        if clash is not None and clash is not old:
            raise CollectionError(f"A field named '{clash.name}' already exists")
        await _rename_in_rows(tx, locked.id, old.name, new)
        renames |= {k: new for k, v in renames.items() if v == old.name}
        renames[old.name.casefold()] = new
        old.aliases = [
            a for a in [*old.aliases, old.name] if a.casefold() != new.casefold()
        ]
        if key_field == old.name:
            key_field = new
        if title_field == old.name:
            title_field = new
        old.name = new
        # The old name stays on as an alias, so an outside one keeps the field declared.
        old.named_from_outside = old.named_from_outside or outside
        fields.changed = True
    key_retyped = False
    for retype in change.change_types:
        field = fields.require(retype.field)
        key_retyped |= field.name == key_field and field.type is not retype.type
        await _retype(tx, locked.id, fields, field, retype.type)
    if change.rename_fields or change.change_types:
        await _refuse_a_row_past_its_size(tx, locked.id, fields)
    for spec in change.add_fields:
        field = await links.link_field(
            tx,
            user_id,
            spec,
            self_id=locked.id,
            self_name=locked.name,
            organization_id=locked.organizationId,
        )
        field.named_from_outside = outside
        fields.add(field)
    for edit in change.change_formulas:
        field = fields.require(edit.field)
        if not field.formula:
            raise CollectionError(
                f"'{field.name}' isn't a formula field; add a formula field instead"
            )
        formula = edit.formula.strip()
        if not formula:
            raise CollectionError(f"Formula '{field.name}': A formula can't be empty")
        field.formula = formula
        field.named_from_outside = field.named_from_outside or outside
        fields.changed = True
    if change.clear_key:
        key_field = None
    if change.key_field:
        key_field = check_key_field(fields, change.key_field)
    elif key_retyped and key_field:
        # A key retyped into a type that can't be a key is refused like choosing one.
        check_key_field(fields, key_field)
    name = " ".join(change.rename.split()) if change.rename else locked.name
    await computed.check_change(
        tx, user_id, locked.id, name, fields, locked.organizationId
    )
    if change.clear_title:
        title_field = None
    if change.title_field:
        title_field = check_title_field(fields, change.title_field)
    # A key field removed and added back under its name leaves the old keys
    # behind, and a retyped key reads "0104" as 104: either way every key is rebuilt.
    if key_field != locked.keyField or key_removed or key_retyped:
        await _rekey(tx, locked, key_field)
    data: dict[str, Any] = {
        "fields": SafeJson([f.model_dump(mode="json") for f in fields.fields]),
        "keyField": key_field,
        "titleField": title_field,
        "views": SafeJson(views.carry_views(locked.views, renames, fields)),
    }
    if change.rename:
        clean = " ".join(change.rename.split())
        if not clean:
            raise CollectionError(
                f"A collection name is 1 to {MAX_NAME_CHARS} characters"
            )
        data |= {
            "name": clean,
            "nameKey": name_key(clean),
            "namedFromOutside": outside,
        }
    if (
        fields.changed
        or key_field != locked.keyField
        or title_field != locked.titleField
    ):
        data["revision"] = {"increment": 1}
    updated = await Collection.prisma(tx).update(where={"id": locked.id}, data=data)
    assert updated is not None
    return updated


async def _rename_in_rows(tx: Any, collection_id: str, old: str, new: str) -> None:
    moved = (
        'CASE WHEN jsonb_exists("{column}", $2) '
        'THEN ("{column}" - $2) || jsonb_build_object($3::text, "{column}" -> $2) '
        'ELSE "{column}" END'
    )
    columns = ", ".join(
        f'"{c}" = {moved.replace("{column}", c)}'
        for c in ("data", "sourceData", "pending", "pendingFrom")
    )
    # A new revision makes a Use or Keep chosen on the old field name answer as stale.
    await execute_raw_with_schema(
        f'UPDATE {{schema_prefix}}"CollectionRow" SET {columns}, '
        '"manualFields" = array_replace("manualFields", $2, $3), '
        '"revision" = "revision" + 1 '
        'WHERE "collectionId" = $1',
        collection_id,
        old,
        new,
        client=tx,
    )
    await CollectionRowLink.prisma(tx).update_many(
        where={"fromCollectionId": collection_id, "field": old}, data={"field": new}
    )


async def _refuse_a_row_past_its_size(
    tx: Any, collection_id: str, fields: FieldSet
) -> None:
    # Rows rewritten in SQL skip check_row_size; refusing rolls the whole change back.
    # Postgres writes small numbers in full, so its count only picks rows to measure.
    flagged = await query_raw_with_schema(
        'SELECT "data"::text AS data FROM {schema_prefix}"CollectionRow" '
        'WHERE "collectionId" = $1 AND octet_length(("data" - ARRAY('
        "SELECT jsonb_array_elements_text($3::jsonb)))::text) > $2",
        collection_id,
        MAX_ROW_BYTES,
        json.dumps(fields.formula_names()),
        client=tx,
    )
    sizes = [written_size(json.loads(r["data"]), fields) for r in flagged]
    if any(size > MAX_ROW_BYTES for size in sizes):
        raise CollectionError(
            f"A row holds at most {MAX_ROW_BYTES // 1024} KB; this change would "
            "take one past it"
        )


async def _retype(
    tx: Any,
    collection_id: str,
    fields: FieldSet,
    field: CollectionField,
    to: FieldType,
) -> None:
    """Every row's value, and every value held back on it, converted to *to*,
    refused while any would lose data. The value an automated write last brought
    is converted too, or forgotten where it can't be."""
    if field.formula:
        raise CollectionError(
            f"'{field.name}' takes its type from its formula; change the formula instead"
        )
    if field.type is to:
        return
    if FieldType.LINK in (field.type, to) or FieldType.FILE in (field.type, to):
        kind = "a link" if FieldType.LINK in (field.type, to) else "files"
        raise CollectionError(
            f"'{field.name}' can't change to or from {kind}; add a new field instead"
        )
    # A select and a multi-select keep every option, used or not, in its order.
    options = list(field.options) if {field.type, to} <= _CHOICES else []
    target = CollectionField(name=field.name, type=to, unit=field.unit, options=options)
    staged = FieldSet([target], zone=fields.zone)
    updates: list[dict[str, Any]] = []
    failed: list[str] = []
    async for cell in _cells(tx, collection_id, field.name):
        update: dict[str, Any] = {"id": cell["id"], "s_raw": cell["s"]}
        for column in ("d", "p"):
            raw = cell[column]
            if raw is None:
                continue
            try:
                converted = staged.coerce_row({field.name: raw}, grow=False)
            except CollectionError:
                failed.append(str(raw))
                continue
            update[column] = converted[field.name]
        if len(update) > 2 or update["s_raw"] is not None:
            updates.append(update)
    if failed:
        raise CollectionError(
            f"{len(failed)} values in '{field.name}' are not {to.value}, "
            f"'{failed[0][:40]}' among them"
        )
    # After every row, so the source matches the options the rows settled on.
    for update in updates:
        source = _converted_source(
            staged.require(field.name), {field.name: update.pop("s_raw")}, fields.zone
        )
        if source is not None:
            update["s_op"] = "set" if field.name in source else "drop"
            update["s"] = source.get(field.name)
    for start in range(0, len(updates), RETYPE_BATCH):
        await _write_cells(
            tx, collection_id, field.name, updates[start : start + RETYPE_BATCH]
        )
    field.type = to
    field.options = staged.require(field.name).options
    fields.changed = True


def _converted_source(
    field: CollectionField, raw: Any, zone: str
) -> dict[str, Any] | None:
    """A row's last automated values with *field*'s in its new type, read in the
    owner's *zone* as its rows are, or without it where it can't convert, so the
    next write of it counts as new; None when the row has none to convert."""
    source = raw if isinstance(raw, dict) else {}
    if source.get(field.name) is None:
        return None
    try:
        return {**source, field.name: as_stored(field, source[field.name], zone=zone)}
    except (TypeError, ValueError):
        return {k: v for k, v in source.items() if k != field.name}


async def _cells(tx: Any, collection_id: str, name: str):
    """Each row's value of *name*, held-back value and last automated value, read
    a batch at a time so a large collection is never held whole."""
    after = ""
    while True:
        batch = await query_raw_with_schema(
            'SELECT "id", "data" -> $2 AS d, "pending" -> $2 AS p, '
            '"sourceData" -> $2 AS s FROM {schema_prefix}"CollectionRow" '
            'WHERE "collectionId" = $1 AND "id" > $3 '
            f'ORDER BY "id" LIMIT {RETYPE_BATCH}',
            collection_id,
            name,
            after,
            client=tx,
        )
        for cell in batch:
            yield cell
        if len(batch) < RETYPE_BATCH:
            return
        after = batch[-1]["id"]


async def _write_cells(
    tx: Any, collection_id: str, name: str, updates: list[dict[str, Any]]
) -> None:
    # As a rename does: a new revision makes an edit or a choice read before this stale.
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"CollectionRow" r SET '
        '"data" = CASE WHEN u.d IS NULL THEN r."data" '
        'ELSE jsonb_set(r."data", ARRAY[$2], u.d) END, '
        '"pending" = CASE WHEN u.p IS NULL THEN r."pending" '
        'ELSE jsonb_set(r."pending", ARRAY[$2], u.p) END, '
        "\"sourceData\" = CASE u.s_op WHEN 'set' "
        'THEN jsonb_set(r."sourceData", ARRAY[$2], u.s) '
        'WHEN \'drop\' THEN r."sourceData" - $2 ELSE r."sourceData" END, '
        '"revision" = r."revision" + '
        "CASE WHEN u.d IS NULL AND u.p IS NULL THEN 0 ELSE 1 END, "
        "\"updatedAt\" = (now() AT TIME ZONE 'UTC') "
        "FROM jsonb_to_recordset($3::jsonb) "
        "AS u(id text, d jsonb, p jsonb, s jsonb, s_op text) "
        'WHERE r."id" = u.id AND r."collectionId" = $1',
        collection_id,
        name,
        json.dumps(updates),
        client=tx,
    )


async def _strip_field(tx: Any, collection_id: str, name: str) -> None:
    await execute_raw_with_schema(
        'UPDATE {schema_prefix}"CollectionRow" SET '
        '"data" = "data" - $2, "sourceData" = "sourceData" - $2, '
        '"pending" = "pending" - $2, "pendingFrom" = "pendingFrom" - $2, '
        '"manualFields" = array_remove("manualFields", $2) '
        'WHERE "collectionId" = $1',
        collection_id,
        name,
        client=tx,
    )
    await CollectionRowLink.prisma(tx).delete_many(
        where={"fromCollectionId": collection_id, "field": name}
    )


async def _rekey(tx: Any, locked: Collection, key_field: str | None) -> None:
    """Every row's key read from *key_field*, refused while two rows share one."""
    rows = await CollectionRow.prisma(tx).find_many(where={"collectionId": locked.id})
    keys = {
        row.id: (
            key_text(row.data.get(key_field))
            if key_field and isinstance(row.data, dict)
            else None
        )
        for row in rows
    }
    seen: dict[str, int] = {}
    for key in keys.values():
        if key is not None:
            seen[key] = seen.get(key, 0) + 1
    shared = [key for key, n in seen.items() if n > 1]
    if shared:
        raise CollectionError(
            f"{key_field} cannot be the key: {len(shared)} values appear on more "
            f"than one row, '{shared[0]}' among them"
        )
    await CollectionRow.prisma(tx).update_many(
        where={"collectionId": locked.id}, data={"key": None}
    )
    for row_id, key in keys.items():
        if key is not None:
            await CollectionRow.prisma(tx).update(
                where={"id": row_id}, data={"key": key}
            )
