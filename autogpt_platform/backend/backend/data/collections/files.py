"""File cells: references to files in the owner's workspace, which holds the
bytes, the quota, the virus scan and the download rules. A cell is checked
against the owner's files when written, and says which files have since been
deleted when read. Clearing a cell leaves the file in the owner's files. A file
uploaded to a collection is filed in Collections/<collection> in those files."""

from typing import Any

from prisma.models import (
    Collection,
    UserWorkspace,
    UserWorkspaceFile,
    UserWorkspaceFolder,
)

from backend.api.features.library.exceptions import (
    FolderAlreadyExistsError,
    FolderValidationError,
)
from backend.data.db import execute_raw_with_schema
from backend.data.workspace import get_or_create_workspace
from backend.data.workspace_folder import (
    bulk_move_files_to_folder,
    create_folder,
    delete_folder,
)
from backend.data.workspace_scope import EXPERT_FILE_ACCESS_DENIED, WorkspaceScope
from backend.util.exceptions import NotFoundError

from .fields import FieldSet
from .model import CollectionError, CollectionRowRecord, FieldType

COLLECTIONS_FOLDER = "Collections"
# Numbered names a collection's folder tries when its own is taken there.
_FOLDER_NAME_TRIES = 20


async def resolve(
    tx: Any,
    user_id: str,
    fields: FieldSet,
    values: dict[str, Any],
    current: dict[str, Any] | None = None,
    scope: WorkspaceScope | None = None,
) -> dict[str, Any]:
    """*values* with each new file reference checked against the owner's files,
    and against *scope* for an expert, and filled in; a file the cell already
    held stays, deleted or not."""
    names = [
        f.name for f in fields.fields if f.type is FieldType.FILE and values.get(f.name)
    ]
    if not names:
        return values
    held = {
        (name, ref["file_id"]): ref
        for name in names
        for ref in _refs((current or {}).get(name))
    }
    wanted = {
        r["file_id"] for n in names for r in values[n] if (n, r["file_id"]) not in held
    }
    found = await _owned(tx, user_id, wanted)
    missing = sorted(wanted - found.keys())
    if missing:
        named = {r["file_id"]: r.get("name") for n in names for r in values[n]}
        shown = named.get(missing[0]) or missing[0]
        raise CollectionError(f"There's no file '{shown}' in your files")
    if scope is not None:
        await _refuse_outside(tx, scope, found)
    return {
        **values,
        **{
            n: [held.get((n, r["file_id"])) or found[r["file_id"]] for r in values[n]]
            for n in names
        },
    }


async def mark_removed(
    user_id: str, records: list[CollectionRowRecord], fields: FieldSet
) -> None:
    """Each file a cell names but the owner has since deleted, marked removed."""
    names = [f.name for f in fields.fields if f.type is FieldType.FILE]
    for record in records:
        # A file's name and details come from Files, not from what the owner typed.
        record.typed_fields = [n for n in record.typed_fields if n not in names]
    ids = {
        ref["file_id"]
        for record in records
        for name in names
        for ref in _refs(record.values.get(name))
    }
    if not ids:
        return
    # A live file reads as it is now, so a rename in Files shows; a deleted one
    # keeps what was stored.
    live = await _owned(None, user_id, ids)
    for record in records:
        for name in names:
            refs = _refs(record.values.get(name))
            if refs:
                record.values[name] = [
                    {
                        **ref,
                        **live.get(ref["file_id"], {}),
                        "removed": ref["file_id"] not in live,
                    }
                    for ref in refs
                ]


def first_reference(value: Any) -> str | None:
    """A file cell as a workflow input reads it: its first file's reference."""
    refs = _refs(value)
    return f"workspace://{refs[0]['file_id']}" if refs else None


def holds_files(value: Any) -> bool:
    return bool(_refs(value))


async def upload_folder(
    user_id: str, collection_id: str
) -> tuple[UserWorkspaceFolder | None, str | None]:
    """The folder an upload to the collection goes in, made on first use; when
    none can be made, no folder and why, and the upload stays at the top of the
    owner's files."""
    workspace = await get_or_create_workspace(user_id)
    try:
        folder_id = await _collection_folder(workspace.id, user_id, collection_id)
    except (FolderValidationError, NotFoundError) as e:
        return None, _unfiled(e)
    return await UserWorkspaceFolder.prisma().find_unique(where={"id": folder_id}), None


async def file_upload(folder: UserWorkspaceFolder, file_id: str) -> str | None:
    """Puts an uploaded file in its collection's folder; why not, when it can't."""
    try:
        await bulk_move_files_to_folder(folder.workspaceId, [file_id], folder.id)
    except (FolderValidationError, NotFoundError) as e:
        return _unfiled(e)
    return None


def _unfiled(error: Exception) -> str:
    return (
        "Saved at the top of your files, as its collection's folder couldn't "
        f"be made: {error}"
    )


async def _collection_folder(
    workspace_id: str, user_id: str, collection_id: str
) -> str:
    collection = await Collection.prisma().find_first(
        where={"id": collection_id, "userId": user_id}, include={"FilesFolder": True}
    )
    if collection is None:
        raise NotFoundError(f"Collection #{collection_id} not found")
    linked = collection.FilesFolder
    if linked is not None and not linked.isDeleted:
        return linked.id
    made = await _new_folder(
        workspace_id, collection.name, await _collections_parent(workspace_id)
    )
    # Two first uploads at once each make a folder: the one linked first is kept.
    won = await execute_raw_with_schema(
        'UPDATE {schema_prefix}"Collection" SET "filesFolderId" = $1 '
        'WHERE "id" = $2 AND "filesFolderId" IS NOT DISTINCT FROM $3',
        made,
        collection_id,
        collection.filesFolderId,
    )
    if won:
        return made
    await delete_folder(made, workspace_id)
    kept = await Collection.prisma().find_unique(where={"id": collection_id})
    if kept is None or kept.filesFolderId is None:
        raise NotFoundError(f"Collection #{collection_id} has no folder")
    return kept.filesFolderId


async def _collections_parent(workspace_id: str) -> str:
    """The root folder named Collections, made through the same path as the
    owner's own folders; one they made themselves is used as is."""
    where: dict = {
        "workspaceId": workspace_id,
        "parentId": None,
        "name": COLLECTIONS_FOLDER,
        "isDeleted": False,
    }
    found = await UserWorkspaceFolder.prisma().find_first(where=where)
    if found is not None:
        return found.id
    try:
        return (await create_folder(workspace_id, COLLECTIONS_FOLDER)).id
    except FolderAlreadyExistsError:
        # Another upload made it in between.
        found = await UserWorkspaceFolder.prisma().find_first(where=where)
        if found is None:
            raise
        return found.id


async def _new_folder(workspace_id: str, name: str, parent_id: str) -> str:
    """A folder for one collection, numbered past any sibling holding its name:
    another collection that once had it, or one of the owner's own."""
    for n in range(1, _FOLDER_NAME_TRIES + 1):
        try:
            title = name if n == 1 else f"{name} ({n})"
            return (await create_folder(workspace_id, title, parent_id=parent_id)).id
        except FolderAlreadyExistsError:
            continue
    raise FolderAlreadyExistsError(
        f"'{name}' and its numbered names are all taken in {COLLECTIONS_FOLDER}"
    )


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


async def _refuse_outside(
    tx: Any, scope: WorkspaceScope, found: dict[str, dict[str, Any]]
) -> None:
    # Read access, as for an attachment: a cell only names the file.
    stored = await UserWorkspaceFile.prisma(tx).find_many(
        where={"id": {"in": list(found)}}
    )
    denied = sorted(f.name for f in stored if not scope.allows_path(f.path))
    if denied:
        named = ", ".join(f"'{name}'" for name in denied)
        raise CollectionError(f"{named}: {EXPERT_FILE_ACCESS_DENIED}")


def _refs(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [
        v for v in value if isinstance(v, dict) and isinstance(v.get("file_id"), str)
    ]
