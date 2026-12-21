"""
Database CRUD operations for User Workspace Folders.

Folders are a purely DB-level organizational layer on top of workspace files —
storage paths are unaffected. A file's membership is tracked by its ``folderId``
(null = root) and a folder's by its ``parentId`` (null = root), so folders nest.
Mirrors the Library folder implementation.
"""

import logging
from datetime import datetime
from typing import Optional

import pydantic
from prisma import Prisma
from prisma.errors import UniqueViolationError
from prisma.models import UserWorkspaceFile, UserWorkspaceFolder
from prisma.types import UserWorkspaceFileWhereInput

from backend.api.features.library.exceptions import (
    FolderAlreadyExistsError,
    FolderValidationError,
)
from backend.data.db import transaction
from backend.data.workspace import (
    WorkspaceFile,
    get_or_create_workspace,
    workspace_scope_key,
)
from backend.data.workspace_scope import resolve_expert_workspace_scope
from backend.util.exceptions import NotFoundError
from backend.util.text_limits import MAX_NAME_LENGTH

logger = logging.getLogger(__name__)

MAX_FOLDER_DEPTH = 32
MAX_FOLDERS_PER_WORKSPACE = 1_000
FOLDER_LIMIT_HIT = "Workspace folder limit reached"


class _Unchanged:
    """Nullable field absent from a PATCH: leave the stored value as it is."""


UNCHANGED = _Unchanged()
ParentChange = Optional[str] | _Unchanged
IconChange = Optional[str] | _Unchanged


def _validate_folder_name(name: str) -> str:
    trimmed = name.strip()
    if not trimmed:
        raise FolderValidationError("Folder name cannot be blank")
    if len(trimmed) > MAX_NAME_LENGTH:
        raise FolderValidationError(
            f"Folder name cannot exceed {MAX_NAME_LENGTH} characters"
        )
    return trimmed


def _validate_folder_icon(icon: Optional[str]) -> None:
    if icon is not None and len(icon) > MAX_NAME_LENGTH:
        raise FolderValidationError(
            f"Folder icon cannot exceed {MAX_NAME_LENGTH} characters"
        )


def _log_limit_hit(workspace_id: str, limit: str, measured: int, cap: int) -> None:
    """Report a workspace folder limit hit using a fixed message for Sentry grouping."""
    logger.error(
        FOLDER_LIMIT_HIT,
        extra={
            "workspace_id": workspace_id,
            "limit": limit,
            "measured": measured,
            "cap": cap,
        },
    )


class WorkspaceFolder(pydantic.BaseModel):
    """Pydantic model for UserWorkspaceFolder, safe for RPC transport."""

    id: str
    workspace_id: str
    name: str
    icon: Optional[str] = None
    parent_id: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    # Files directly in this folder; a subfolder's files are counted on it.
    file_count: int = 0
    organization_id: str | None = None
    team_id: str | None = None

    @staticmethod
    def from_db(
        folder: "UserWorkspaceFolder", file_count: int = 0
    ) -> "WorkspaceFolder":
        return WorkspaceFolder(
            id=folder.id,
            workspace_id=folder.workspaceId,
            name=folder.name,
            icon=folder.icon,
            parent_id=folder.parentId,
            created_at=folder.createdAt,
            updated_at=folder.updatedAt,
            file_count=file_count,
            organization_id=folder.organizationId,
            team_id=folder.teamId,
        )


def _scope_where(organization_id: str | None, team_id: str | None) -> dict:
    return {"organizationId": organization_id, "teamId": team_id, "scopeResolved": True}


async def _file_count(
    workspace_id: str,
    folder_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> int:
    """Live (non-deleted) file count for a single folder."""
    return await UserWorkspaceFile.prisma().count(
        where={
            "folderId": folder_id,
            "workspaceId": workspace_id,
            "isDeleted": False,
            **_scope_where(organization_id, team_id),
        },
    )


async def _file_counts(
    workspace_id: str,
    folder_ids: list[str],
    organization_id: str | None = None,
    team_id: str | None = None,
    include_internal: bool = True,
) -> dict[str, int]:
    """Live file counts per folder in a single batched query.

    Counts in SQL instead of hydrating every file row just to ``len()`` it, so
    listing folders stays cheap regardless of how many files a workspace holds.
    """
    if not folder_ids:
        return {}
    where: UserWorkspaceFileWhereInput = {
        "workspaceId": workspace_id,
        "folderId": {"in": folder_ids},
        "isDeleted": False,
        **_scope_where(organization_id, team_id),
    }
    if not include_internal:
        where["isInternal"] = False
    rows = await UserWorkspaceFile.prisma().group_by(
        by=["folderId"],
        where=where,
        count=True,
    )
    return {
        row["folderId"]: int((row.get("_count") or {}).get("_all") or 0)
        for row in rows
        if row.get("folderId")
    }


async def _get_folder_record(
    folder_id: str,
    workspace_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    *,
    client: Prisma | None,
) -> "UserWorkspaceFolder":
    """Fetch a workspace-scoped folder record or raise NotFoundError.

    Inside a transaction, pass the transaction as *client*."""
    folder = await UserWorkspaceFolder.prisma(client).find_first(
        where={
            "id": folder_id,
            "workspaceId": workspace_id,
            "isDeleted": False,
            **_scope_where(organization_id, team_id),
        },
    )
    if not folder:
        raise NotFoundError(f"Folder #{folder_id} not found")
    return folder


async def list_workspace_folders(
    workspace_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    include_internal: bool = True,
) -> list[WorkspaceFolder]:
    """Every non-deleted folder in a workspace, flat.

    Named for the workspace because the RPC surface the copilot tools reach is
    one flat namespace that already carries the Library's ``list_folders``.
    The tree is not materialised here: a caller builds it from ``parent_id``,
    which costs one query however deep the nesting goes. A caller whose file
    list leaves out Otto's working files passes ``include_internal=False``,
    so each ``file_count`` matches what that list shows.
    """
    folders = await UserWorkspaceFolder.prisma().find_many(
        where={
            "workspaceId": workspace_id,
            "isDeleted": False,
            **_scope_where(organization_id, team_id),
        },
        order={"name": "asc"},
    )
    counts = await _file_counts(
        workspace_id,
        [f.id for f in folders],
        organization_id=organization_id,
        team_id=team_id,
        include_internal=include_internal,
    )
    return [WorkspaceFolder.from_db(f, file_count=counts.get(f.id, 0)) for f in folders]


async def get_folder(
    folder_id: str,
    workspace_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> WorkspaceFolder:
    """Get a single folder by ID, scoped to the workspace."""
    folder = await _get_folder_record(
        folder_id,
        workspace_id,
        organization_id=organization_id,
        team_id=team_id,
        client=None,
    )
    count = await _file_count(
        workspace_id, folder_id, organization_id=organization_id, team_id=team_id
    )
    return WorkspaceFolder.from_db(folder, file_count=count)


async def create_folder(
    workspace_id: str,
    name: str,
    icon: Optional[str] = None,
    parent_id: Optional[str] = None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> WorkspaceFolder:
    """Create a folder, under *parent_id* or at the workspace root.

    A parent outside this workspace, or already deleted, is a
    :class:`NotFoundError` rather than a foreign-key error: ``parentId`` is
    written directly and the FK only checks that the row exists.

    Takes the workspace's hierarchy lock so the folder count limit, parent
    depth limit, and parent liveness check serialize with sibling creates,
    moves, and subtree deletes.
    """
    validated_name = _validate_folder_name(name)
    _validate_folder_icon(icon)

    create_data: dict = {
        "name": validated_name,
        "Workspace": {"connect": {"id": workspace_id}},
        **_scope_where(organization_id, team_id),
        "scopeKey": workspace_scope_key(organization_id, team_id),
    }
    if icon is not None:
        create_data["icon"] = icon
    if parent_id is not None:
        create_data["Parent"] = {"connect": {"id": parent_id}}

    async with transaction() as tx:
        await _lock_workspace_hierarchy(tx, workspace_id)
        if parent_id is not None:
            await _get_folder_record(
                parent_id,
                workspace_id,
                organization_id=organization_id,
                team_id=team_id,
                client=tx,
            )
            parent_depth = len(
                await _ancestor_ids(
                    tx,
                    workspace_id,
                    parent_id,
                    organization_id=organization_id,
                    team_id=team_id,
                )
            )
            if parent_depth >= MAX_FOLDER_DEPTH:
                _log_limit_hit(
                    workspace_id,
                    "folder_depth",
                    parent_depth + 1,
                    MAX_FOLDER_DEPTH,
                )
                raise FolderValidationError(
                    f"Folders cannot be nested more than {MAX_FOLDER_DEPTH} levels deep"
                )

        live_folders = await UserWorkspaceFolder.prisma(tx).count(
            where={
                "workspaceId": workspace_id,
                "isDeleted": False,
            }
        )
        if live_folders >= MAX_FOLDERS_PER_WORKSPACE:
            _log_limit_hit(
                workspace_id,
                "folder_count",
                live_folders,
                MAX_FOLDERS_PER_WORKSPACE,
            )
            raise FolderValidationError(
                f"You can have at most {MAX_FOLDERS_PER_WORKSPACE:,} folders. "
                "Delete the ones you no longer need to make room."
            )

        if await _name_taken(
            tx,
            workspace_id,
            validated_name,
            parent_id,
            organization_id=organization_id,
            team_id=team_id,
        ):
            raise FolderAlreadyExistsError("A folder with this name already exists")

        try:
            folder = await UserWorkspaceFolder.prisma(tx).create(data=create_data)
        except UniqueViolationError:
            raise FolderAlreadyExistsError("A folder with this name already exists")

    logger.info(f"Created workspace folder {folder.id} in workspace {workspace_id}")
    return WorkspaceFolder.from_db(folder)


async def _name_taken(
    tx: Prisma,
    workspace_id: str,
    name: str,
    parent_id: Optional[str],
    exclude_folder_id: Optional[str] = None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> bool:
    """Whether a live sibling under *parent_id* already carries this name.

    The database enforces the same rule through two partial unique indexes —
    one per level, because Postgres treats every NULL ``parentId`` as distinct
    — so this check exists to answer 409 rather than a unique violation, and
    the indexes are the race-safe backstop.
    """
    where: dict = {
        "workspaceId": workspace_id,
        "name": name,
        "parentId": parent_id,
        "isDeleted": False,
        **_scope_where(organization_id, team_id),
    }
    if exclude_folder_id is not None:
        where["id"] = {"not": exclude_folder_id}
    return await UserWorkspaceFolder.prisma(tx).find_first(where=where) is not None


async def update_folder(
    folder_id: str,
    workspace_id: str,
    name: Optional[str] = None,
    icon: IconChange = UNCHANGED,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> WorkspaceFolder:
    """Rename a folder and/or change its icon, leaving it where it is."""
    return await apply_folder_update(
        folder_id,
        workspace_id,
        name=name,
        icon=icon,
        organization_id=organization_id,
        team_id=team_id,
    )


async def move_folder(
    folder_id: str,
    workspace_id: str,
    parent_id: Optional[str],
    organization_id: str | None = None,
    team_id: str | None = None,
) -> WorkspaceFolder:
    """Move a folder under *parent_id*, or to the workspace root when None."""
    return await apply_folder_update(
        folder_id,
        workspace_id,
        parent_id=parent_id,
        organization_id=organization_id,
        team_id=team_id,
    )


async def apply_folder_update(
    folder_id: str,
    workspace_id: str,
    parent_id: ParentChange = UNCHANGED,
    name: Optional[str] = None,
    icon: IconChange = UNCHANGED,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> WorkspaceFolder:
    """Move and/or rename a folder as a single write.

    One PATCH may do both, and half of it must not survive a refusal of the
    other, so the destination check, the name check and the write share one
    transaction and one statement. The name is checked against the folder's
    destination rather than where it came from, since that is where it has to
    be unique.

    A folder cannot move into its own subtree, which would detach it from the
    root, or push any folder in its subtree deeper than ``MAX_FOLDER_DEPTH``.
    A workspace's moves are serialized, because two of them checking at once
    would each pass and then make the other's folder its parent.

    *parent_id* and *icon* left at ``UNCHANGED`` keep their stored values;
    ``None`` moves the folder to the workspace root or clears the icon.
    """
    validated_name = _validate_folder_name(name) if name is not None else None
    moving = not isinstance(parent_id, _Unchanged)
    updating_icon = not isinstance(icon, _Unchanged)
    if updating_icon:
        _validate_folder_icon(None if isinstance(icon, _Unchanged) else icon)

    async with transaction() as tx:
        if moving or validated_name is not None:
            await _lock_workspace_hierarchy(tx, workspace_id)

        folder = await _get_folder_record(
            folder_id,
            workspace_id,
            organization_id=organization_id,
            team_id=team_id,
            client=tx,
        )
        destination = parent_id if moving else folder.parentId

        if moving and destination is not None:
            await _get_folder_record(
                destination,
                workspace_id,
                organization_id=organization_id,
                team_id=team_id,
                client=tx,
            )
            ancestors = await _ancestor_ids(
                tx,
                workspace_id,
                destination,
                organization_id=organization_id,
                team_id=team_id,
            )
            if folder_id in ancestors:
                raise FolderValidationError(
                    "A folder cannot be moved into itself or one of its subfolders"
                )
            subtree_height = await _subtree_height(
                tx,
                workspace_id,
                folder_id,
                organization_id=organization_id,
                team_id=team_id,
            )
            if len(ancestors) + subtree_height > MAX_FOLDER_DEPTH:
                _log_limit_hit(
                    workspace_id,
                    "folder_depth",
                    len(ancestors) + subtree_height,
                    MAX_FOLDER_DEPTH,
                )
                raise FolderValidationError(
                    f"Folders cannot be nested more than {MAX_FOLDER_DEPTH} levels deep"
                )

        if (moving or validated_name is not None) and await _name_taken(
            tx,
            workspace_id,
            folder.name if validated_name is None else validated_name,
            destination,
            folder_id,
            organization_id=organization_id,
            team_id=team_id,
        ):
            raise FolderAlreadyExistsError("A folder with this name already exists")

        data: dict = {}
        if moving:
            data["parentId"] = destination
        if validated_name is not None:
            data["name"] = validated_name
        if updating_icon:
            data["icon"] = icon

        if data:
            # update_many (not update) so the write itself is guarded by
            # isDeleted: a folder soft-deleted concurrently after the ownership
            # check must not be updated and reported as a 200.
            try:
                updated_count = await UserWorkspaceFolder.prisma(tx).update_many(
                    where={
                        "id": folder_id,
                        "workspaceId": workspace_id,
                        "isDeleted": False,
                        **_scope_where(organization_id, team_id),
                    },
                    data=data,
                )
            except UniqueViolationError:
                raise FolderAlreadyExistsError("A folder with this name already exists")
            if updated_count == 0:
                raise NotFoundError(f"Folder #{folder_id} not found")

    if data:
        logger.info(f"Updated workspace folder {folder_id}: {sorted(data)}")
    return await get_folder(
        folder_id, workspace_id, organization_id=organization_id, team_id=team_id
    )


async def _lock_workspace_hierarchy(tx: Prisma, workspace_id: str) -> None:
    """Hold the workspace's folder-hierarchy lock until the transaction ends.

    Moves, parented creates and subtree deletes all check the tree and then
    write it, so they serialize against each other or one can act on a shape
    another has already changed.

    execute_raw, not query_raw: pg_advisory_xact_lock returns void, which
    Prisma cannot deserialize as a result column.
    """
    await tx.execute_raw(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))", workspace_id
    )


async def _ancestor_ids(
    tx: Prisma,
    workspace_id: str,
    folder_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> list[str]:
    """*folder_id* and every live folder above it, nearest first.

    Stops on a repeat so a cycle already in the data cannot hang the walk.
    """
    by_id = {
        f.id: f
        for f in await UserWorkspaceFolder.prisma(tx).find_many(
            where={
                "workspaceId": workspace_id,
                "isDeleted": False,
                **_scope_where(organization_id, team_id),
            },
        )
    }
    chain: list[str] = []
    seen: set[str] = set()
    current: Optional[str] = folder_id
    while current is not None and current in by_id and current not in seen:
        seen.add(current)
        chain.append(current)
        current = by_id[current].parentId
    return chain


async def _subtree_height(
    tx: Prisma,
    workspace_id: str,
    folder_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> int:
    """Depth of the subtree rooted at *folder_id*, itself included.

    Walked level by level on *tx* with a cycle guard so corrupted loops cannot
    hang.
    """
    children_map: dict[str, list[str]] = {}
    for folder in await UserWorkspaceFolder.prisma(tx).find_many(
        where={
            "workspaceId": workspace_id,
            "isDeleted": False,
            **_scope_where(organization_id, team_id),
        },
    ):
        if folder.parentId:
            children_map.setdefault(folder.parentId, []).append(folder.id)

    height = 0
    level = [folder_id]
    seen = {folder_id}
    while level:
        height += 1
        level = [
            child
            for parent in level
            for child in children_map.get(parent, [])
            if child not in seen
        ]
        seen.update(level)
    return height


async def delete_folder(
    folder_id: str,
    workspace_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> None:
    """
    Soft-delete a folder and its subfolders, returning every file to root.

    Files are reparented to root (``folderId = null``) rather than deleted —
    the semantics the single-folder delete already had — so nothing is
    orphaned behind a hidden folder, however deep it sat.

    The subtree is resolved under the workspace's hierarchy lock, so a move or
    a create cannot add a folder to it after the snapshot and leave that folder
    live under a deleted parent, reachable from no root-anchored listing.
    """
    async with transaction() as tx:
        await _lock_workspace_hierarchy(tx, workspace_id)
        await _get_folder_record(
            folder_id,
            workspace_id,
            organization_id=organization_id,
            team_id=team_id,
            client=tx,
        )
        doomed = await _subtree_ids(
            tx,
            workspace_id,
            folder_id,
            organization_id=organization_id,
            team_id=team_id,
        )

        await UserWorkspaceFile.prisma(tx).update_many(
            where={
                "folderId": {"in": doomed},
                "workspaceId": workspace_id,
                **_scope_where(organization_id, team_id),
            },
            data={"folderId": None},
        )
        # update_many with an isDeleted guard so a concurrent delete that slips
        # past the ownership check above is a no-op rather than re-deleting a
        # logically-deleted row (TOCTOU-safe, idempotent).
        await UserWorkspaceFolder.prisma(tx).update_many(
            where={
                "id": {"in": doomed},
                "workspaceId": workspace_id,
                "isDeleted": False,
                **_scope_where(organization_id, team_id),
            },
            data={"isDeleted": True},
        )

    logger.info(
        f"Soft-deleted workspace folder {folder_id} and {len(doomed) - 1} "
        "subfolder(s); files moved to root"
    )


async def _subtree_ids(
    tx: Prisma,
    workspace_id: str,
    folder_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> list[str]:
    """*folder_id* and every live folder beneath it.

    One query plus a walk in Python: a user's folder list is small, and a
    recursive CTE would mean raw SQL for no measurable gain. Uncapped, unlike
    the model-facing ``workspace_files._folder_subtree``, because a delete has
    to reach the whole subtree.
    """
    children: dict[Optional[str], list[str]] = {}
    for f in await UserWorkspaceFolder.prisma(tx).find_many(
        where={
            "workspaceId": workspace_id,
            "isDeleted": False,
            **_scope_where(organization_id, team_id),
        },
    ):
        children.setdefault(f.parentId, []).append(f.id)

    subtree: list[str] = []
    queue = [folder_id]
    seen = {folder_id}
    while queue:
        current = queue.pop()
        subtree.append(current)
        for child in children.get(current, []):
            if child not in seen:
                seen.add(child)
                queue.append(child)
    return subtree


async def resolve_attachable_workspace_folders(
    user_id: str,
    folder_ids: list[str],
    *,
    expert_id: str | None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> list[WorkspaceFolder]:
    """Return the caller's own live folders among *folder_ids*.

    Folders are user-level, so an expert session attaches one only if its
    scope reads the owner's files; what it may read inside is still decided
    per file. Unknown and cross-user IDs are silently dropped, as
    ``resolve_workspace_files`` does.
    """
    if not folder_ids:
        return []
    if expert_id is not None:
        scope = await resolve_expert_workspace_scope(user_id, expert_id)
        if not scope.reads_user_files:
            return []
    workspace = await get_or_create_workspace(user_id)
    folders = await UserWorkspaceFolder.prisma().find_many(
        where={
            "id": {"in": folder_ids},
            "workspaceId": workspace.id,
            "isDeleted": False,
            **_scope_where(organization_id, team_id),
        },
    )
    counts = await _file_counts(
        workspace.id,
        [f.id for f in folders],
        organization_id=organization_id,
        team_id=team_id,
    )
    return [WorkspaceFolder.from_db(f, file_count=counts.get(f.id, 0)) for f in folders]


async def bulk_move_files_to_folder(
    workspace_id: str,
    file_ids: list[str],
    folder_id: Optional[str],
    organization_id: str | None = None,
    team_id: str | None = None,
) -> list[WorkspaceFile]:
    """
    Move multiple files into a folder (or to root when ``folder_id`` is None).

    Only files belonging to this workspace are updated; the target folder must
    belong to the workspace too. Cross-workspace IDs are silently dropped.
    """
    # folderId is set directly; the FK only checks existence, not ownership.
    if folder_id:
        await _get_folder_record(
            folder_id,
            workspace_id,
            organization_id=organization_id,
            team_id=team_id,
            client=None,
        )

    if not file_ids:
        return []

    # Move and read back in one transaction so the returned list reflects
    # exactly what this call moved, even under concurrent writes.
    scope: dict = {
        "id": {"in": file_ids},
        "workspaceId": workspace_id,
        "isDeleted": False,
        **_scope_where(organization_id, team_id),
    }
    async with transaction() as tx:
        await UserWorkspaceFile.prisma(tx).update_many(
            where=scope,
            data={"folderId": folder_id},
        )
        files = await UserWorkspaceFile.prisma(tx).find_many(where=scope)
    return [WorkspaceFile.from_db(f) for f in files]
