"""The owner's changes to a collection's shape: its name, fields and key.

Never a workflow's: a block can only add fields, by writing them.
"""

from typing import Annotated, Any

from prisma.models import Collection, CollectionRow, CollectionRowLink
from pydantic import BaseModel, Field

from backend.data.db import execute_raw_with_schema
from backend.util.json import SafeJson

from . import computed, links, views
from .fields import FieldSet, check_field_name, check_key_field, key_text, stored_fields
from .model import (
    MAX_FIELD_NAME_CHARS,
    MAX_FIELDS,
    MAX_FORMULA_CHARS,
    MAX_FORMULAS,
    MAX_NAME_CHARS,
    CollectionError,
    CollectionField,
    FieldSpec,
    FieldType,
)

FieldName = Annotated[str, Field(min_length=1, max_length=MAX_FIELD_NAME_CHARS)]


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
    change_types: list[TypeChange] = Field(default_factory=list, max_length=MAX_FIELDS)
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
        )


async def apply_schema_change(
    tx: Any, locked: Collection, change: SchemaChange, user_id: str
) -> Collection:
    fields = FieldSet(stored_fields(locked.fields))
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
        new = rename.to.strip()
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
        fields.changed = True
    key_retyped = False
    for retype in change.change_types:
        field = fields.require(retype.field)
        key_retyped |= field.name == key_field and field.type is not retype.type
        await _retype(tx, locked.id, fields, field, retype.type)
    for spec in change.add_fields:
        fields.add(
            await links.link_field(
                tx, user_id, spec, self_id=locked.id, self_name=locked.name
            )
        )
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
        fields.changed = True
    if change.clear_key:
        key_field = None
    if change.key_field:
        key_field = check_key_field(fields, change.key_field)
    name = " ".join(change.rename.split()) if change.rename else locked.name
    await computed.check_change(tx, user_id, locked.id, name, fields)
    if change.clear_title:
        title_field = None
    if change.title_field:
        titled = fields.require(change.title_field)
        if titled.type is FieldType.FILE:
            raise CollectionError(
                f"'{titled.name}' holds files; rows can't be titled by it"
            )
        title_field = titled.name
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
        data |= {"name": clean, "nameKey": clean.casefold()}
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


async def _retype(
    tx: Any,
    collection_id: str,
    fields: FieldSet,
    field: CollectionField,
    to: FieldType,
) -> None:
    """Every row's value, and every value held back on it, converted to *to*,
    refused while any would lose data."""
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
    target = CollectionField(name=field.name, type=to, unit=field.unit)
    staged = FieldSet([target])
    rows = await CollectionRow.prisma(tx).find_many(
        where={"collectionId": collection_id}
    )
    updates: list[tuple[str, dict[str, Any]]] = []
    failed: list[str] = []
    for row in rows:
        update: dict[str, Any] = {}
        for column, raw in (("data", row.data), ("pending", row.pending)):
            values = raw if isinstance(raw, dict) else {}
            if values.get(field.name) is None:
                continue
            try:
                converted = staged.coerce_row(
                    {field.name: values[field.name]}, grow=False
                )
            except CollectionError:
                failed.append(str(values[field.name]))
                continue
            update[column] = SafeJson({**values, **converted})
        if update:
            updates.append((row.id, update))
    if failed:
        raise CollectionError(
            f"{len(failed)} values in '{field.name}' are not {to.value}, "
            f"'{failed[0][:40]}' among them"
        )
    for row_id, update in updates:
        await CollectionRow.prisma(tx).update(where={"id": row_id}, data=update)
    field.type = to
    field.options = staged.require(field.name).options
    fields.changed = True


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
