"""Saved views of a collection: a name, a kind, and what the view shows."""

import uuid
from typing import Annotated, Any, Literal

from prisma.models import Collection
from pydantic import BaseModel, Field, ValidationError

from backend.util.json import SafeJson

from .fields import FieldSet, stored_fields
from .model import (
    MAX_CONDITIONS,
    MAX_FIELD_NAME_CHARS,
    MAX_FIELDS,
    WRITTEN_BY,
    AggregateOp,
    Bucket,
    CollectionError,
    CollectionField,
    Condition,
    FieldType,
    RowQuery,
    Sort,
)
from .query import Params, where_clause

MAX_VIEWS = 10
MAX_VIEW_NAME_CHARS = 60

ViewKind = Literal["table", "board", "cards", "chart"]
FieldName = Annotated[str, Field(min_length=1, max_length=MAX_FIELD_NAME_CHARS)]


class ViewSpec(BaseModel):
    name: str = Field(min_length=1, max_length=MAX_VIEW_NAME_CHARS)
    kind: ViewKind = "table"
    conditions: list[Condition] = Field(default_factory=list, max_length=MAX_CONDITIONS)
    sort: Sort | None = None
    hidden: list[FieldName] = Field(
        default_factory=list, max_length=MAX_FIELDS, description="Fields left out."
    )
    group_by: FieldName | None = Field(
        default=None, description="A board's select field; a chart's select or date."
    )
    card_title: FieldName | None = None
    value: AggregateOp = "count"
    value_field: FieldName | None = Field(
        default=None, description="A chart's number field, for any value but count."
    )
    bucket: Bucket = "week"


class CollectionView(ViewSpec):
    id: str


def stored_views(raw: Any) -> list[CollectionView]:
    views = []
    for item in raw if isinstance(raw, list) else []:
        try:
            views.append(CollectionView.model_validate(item))
        except ValidationError:
            continue
    return views


async def save(
    tx: Any, locked: Collection, spec: ViewSpec, view_id: str | None
) -> CollectionView:
    fields = FieldSet(stored_fields(locked.fields))
    checked = check_view(spec, fields)
    views = stored_views(locked.views)
    name = " ".join(checked.name.split())
    if any(v.name.casefold() == name.casefold() and v.id != view_id for v in views):
        raise CollectionError(f"A view named '{name}' already exists")
    if view_id is None:
        if len(views) >= MAX_VIEWS:
            raise CollectionError(f"A collection keeps up to {MAX_VIEWS} views")
        saved = _as_view(checked, str(uuid.uuid4()), name)
        views.append(saved)
    else:
        at = next((i for i, v in enumerate(views) if v.id == view_id), None)
        if at is None:
            raise CollectionError("That view no longer exists")
        saved = _as_view(checked, view_id, name)
        views[at] = saved
    await _store(tx, locked.id, views)
    return saved


async def delete(tx: Any, locked: Collection, view_id: str) -> bool:
    views = stored_views(locked.views)
    kept = [v for v in views if v.id != view_id]
    if len(kept) == len(views):
        return False
    await _store(tx, locked.id, kept)
    return True


def check_view(spec: ViewSpec, fields: FieldSet) -> ViewSpec:
    """*spec* with every field named as the collection names it, or why not."""
    conditions = [_named_condition(c, fields) for c in spec.conditions]
    where_clause(fields, RowQuery(conditions=conditions), Params(None, None))
    group = fields.require(spec.group_by) if spec.group_by else None
    if spec.kind == "board" and (group is None or group.type is not FieldType.SELECT):
        raise CollectionError("A board groups by a select field")
    if spec.kind == "chart":
        if group is None or group.type not in (FieldType.SELECT, FieldType.DATE):
            raise CollectionError("A chart groups by a select or a date field")
        if spec.value != "count":
            numbers = fields.require(spec.value_field or "")
            if numbers.type is not FieldType.NUMBER:
                raise CollectionError(f"'{numbers.name}' isn't a number field")
    return spec.model_copy(
        update={
            "conditions": conditions,
            "sort": _named_sort(spec.sort, fields),
            "hidden": [fields.require(h).name for h in spec.hidden],
            "group_by": group.name if group else None,
            "card_title": _name(spec.card_title, fields),
            "value_field": _name(spec.value_field, fields),
        }
    )


def carry_views(raw: Any, renames: dict[str, str], fields: FieldSet) -> list[dict]:
    """Saved views after a schema change: renamed fields followed, and whatever
    names a field that is gone left out. A board or chart whose group went goes."""
    carried = []
    for view in stored_views(raw):
        moved = _renamed(view, renames)
        conditions = [c for c in moved.conditions if _still_holds(c, fields)]
        group = fields.find(moved.group_by) if moved.group_by else None
        if moved.kind in ("board", "chart") and not _groups(moved.kind, group):
            continue
        value_field = fields.find(moved.value_field) if moved.value_field else None
        counts = value_field is None or value_field.type is not FieldType.NUMBER
        kept = moved.model_copy(
            update={
                "conditions": conditions,
                "sort": (
                    moved.sort if moved.sort and fields.find(moved.sort.field) else None
                ),
                "hidden": [h for h in moved.hidden if fields.find(h)],
                "card_title": (
                    moved.card_title if _found(moved.card_title, fields) else None
                ),
                "value": "count" if counts else moved.value,
                "value_field": None if counts else moved.value_field,
            }
        )
        carried.append(kept.model_dump(mode="json"))
    return carried


def _as_view(spec: ViewSpec, view_id: str, name: str) -> CollectionView:
    return CollectionView.model_validate(
        spec.model_dump() | {"id": view_id, "name": name}
    )


async def _store(tx: Any, collection_id: str, views: list[CollectionView]) -> None:
    await Collection.prisma(tx).update(
        where={"id": collection_id},
        data={"views": SafeJson([v.model_dump(mode="json") for v in views])},
    )


def _renamed(view: CollectionView, renames: dict[str, str]) -> CollectionView:
    def to(name: str | None) -> str | None:
        return renames.get(name.casefold(), name) if name else name

    return view.model_copy(
        update={
            "conditions": [
                c.model_copy(update={"field": to(c.field)}) for c in view.conditions
            ],
            "sort": (
                view.sort.model_copy(update={"field": to(view.sort.field)})
                if view.sort
                else None
            ),
            "hidden": [to(h) for h in view.hidden],
            "group_by": to(view.group_by),
            "card_title": to(view.card_title),
            "value_field": to(view.value_field),
        }
    )


def _still_holds(condition: Condition, fields: FieldSet) -> bool:
    try:
        where_clause(fields, RowQuery(conditions=[condition]), Params(None, None))
    except CollectionError:
        return False
    return True


def _groups(kind: str, group: CollectionField | None) -> bool:
    if group is None:
        return False
    allowed = (
        {FieldType.SELECT} if kind == "board" else {FieldType.SELECT, FieldType.DATE}
    )
    return group.type in allowed


def _named_condition(condition: Condition, fields: FieldSet) -> Condition:
    if condition.field == WRITTEN_BY:
        return condition
    return condition.model_copy(update={"field": fields.require(condition.field).name})


def _named_sort(sort: Sort | None, fields: FieldSet) -> Sort | None:
    if sort is None:
        return None
    return sort.model_copy(update={"field": fields.require(sort.field).name})


def _name(name: str | None, fields: FieldSet) -> str | None:
    return fields.require(name).name if name else None


def _found(name: str | None, fields: FieldSet) -> bool:
    return bool(name) and fields.find(name or "") is not None
