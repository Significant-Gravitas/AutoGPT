"""How a row is named wherever it is shown outside its own collection: in a
link chip, a picker, a history record."""

from typing import Any

from prisma.models import Collection, CollectionRow

from .fields import FieldSet, key_text, stored_fields
from .model import FieldType, LinkRef

UNTITLED = "Untitled"
MAX_TITLE_CHARS = 200


async def titles(tx: Any, user_id: str, ids: list[str]) -> dict[str, str]:
    """Each row's title by id, read inside *tx* so rows it just added are seen."""
    return {i: ref.title for i, ref in (await titles_by_id(user_id, ids, tx)).items()}


def row_title(collection: Collection, row: CollectionRow) -> str:
    return _title(row, title_field(collection))


async def titles_by_id(
    user_id: str, ids: list[str], tx: Any = None
) -> dict[str, LinkRef]:
    rows = await CollectionRow.prisma(tx).find_many(
        where={"id": {"in": ids}, "userId": user_id}
    )
    collections = await collections_by_id(user_id, {r.collectionId for r in rows}, tx)
    fields = {cid: title_field(c) for cid, c in collections.items()}
    return {
        row.id: LinkRef(id=row.id, title=_title(row, fields.get(row.collectionId)))
        for row in rows
    }


async def collections_by_id(
    user_id: str, ids: set[str], tx: Any = None
) -> dict[str, Collection]:
    found = await Collection.prisma(tx).find_many(
        where={"id": {"in": list(ids)}, "userId": user_id}
    )
    return {c.id: c for c in found}


def title_field(collection: Collection) -> str | None:
    """The field its rows are shown by: the title field, else the key, else
    the first text field."""
    fields = FieldSet(stored_fields(collection.fields))
    for name in (collection.titleField, collection.keyField):
        if name and (found := fields.find(name)):
            return found.name
    first = next((f for f in fields.fields if f.type is FieldType.TEXT), None)
    return first.name if first else None


def title_text(value: Any) -> str | None:
    """A title field's value as a row's title shows it; None when empty."""
    if isinstance(value, list):
        value = ", ".join(str(v) for v in value)
    text = key_text(value)
    return text[:MAX_TITLE_CHARS] if text else None


def _title(row: CollectionRow, field: str | None) -> str:
    value = _data(row).get(field) if field else None
    return title_text(value) or (row.key or UNTITLED)[:MAX_TITLE_CHARS]


def _data(row: CollectionRow) -> dict[str, Any]:
    return dict(row.data) if isinstance(row.data, dict) else {}
