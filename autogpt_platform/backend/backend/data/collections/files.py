"""File cells: references to files in the owner's workspace, which holds the
bytes, the quota, the virus scan and the download rules. A cell is checked
against the owner's files when written, and says which files have since been
deleted when read. Clearing a cell leaves the file in the owner's files."""

from typing import Any

from prisma.models import UserWorkspace, UserWorkspaceFile

from .fields import FieldSet
from .model import CollectionError, CollectionRowRecord, FieldType


async def resolve(
    tx: Any,
    user_id: str,
    fields: FieldSet,
    values: dict[str, Any],
    current: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """*values* with each new file reference checked against the owner's files
    and filled in; a file the cell already held stays, deleted or not."""
    names = [
        f.name for f in fields.fields if f.type is FieldType.FILE and values.get(f.name)
    ]
    if not names:
        return values
    held = {
        ref["file_id"]: ref
        for name in names
        for ref in _refs((current or {}).get(name))
    }
    wanted = {ref["file_id"] for name in names for ref in values[name]} - held.keys()
    found = await _owned(tx, user_id, wanted)
    missing = sorted(wanted - found.keys())
    if missing:
        raise CollectionError(f"There's no file '{missing[0]}' in your files")
    known = {**held, **found}
    return {**values, **{n: [known[r["file_id"]] for r in values[n]] for n in names}}


async def mark_removed(
    user_id: str, records: list[CollectionRowRecord], fields: FieldSet
) -> None:
    """Each file a cell names but the owner has since deleted, marked removed."""
    names = [f.name for f in fields.fields if f.type is FieldType.FILE]
    ids = {
        ref["file_id"]
        for record in records
        for name in names
        for ref in _refs(record.values.get(name))
    }
    if not ids:
        return
    live = set(await _owned(None, user_id, ids))
    for record in records:
        for name in names:
            refs = _refs(record.values.get(name))
            if refs:
                record.values[name] = [
                    {**ref, "removed": ref["file_id"] not in live} for ref in refs
                ]


def first_reference(value: Any) -> str | None:
    """A file cell as a workflow input reads it: its first file's reference."""
    refs = _refs(value)
    return f"workspace://{refs[0]['file_id']}" if refs else None


async def _owned(tx: Any, user_id: str, ids: set[str]) -> dict[str, dict[str, Any]]:
    if not ids:
        return {}
    workspace = await UserWorkspace.prisma(tx).find_unique(where={"userId": user_id})
    if workspace is None:
        return {}
    found = await UserWorkspaceFile.prisma(tx).find_many(
        where={"id": {"in": list(ids)}, "workspaceId": workspace.id, "isDeleted": False}
    )
    return {
        f.id: {"file_id": f.id, "name": f.name, "mime": f.mimeType, "size": f.sizeBytes}
        for f in found
    }


def _refs(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [
        v for v in value if isinstance(v, dict) and isinstance(v.get("file_id"), str)
    ]
