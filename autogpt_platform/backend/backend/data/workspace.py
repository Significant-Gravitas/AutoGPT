"""
Database CRUD operations for User Workspace.

This module provides functions for managing user workspaces and workspace files.
"""

import logging
import posixpath
import re
from collections.abc import Collection
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Optional

import pydantic
from prisma import Prisma
from prisma.errors import UniqueViolationError
from prisma.models import UserWorkspace, UserWorkspaceFile
from prisma.types import UserWorkspaceFileWhereInput

from backend.data.db import transaction
from backend.data.db_endpoints import db_endpoint
from backend.data.keyed_writes import answering_a_resend, created_once
from backend.data.skill_capacity import skill_owner_folder
from backend.data.workspace_scope import (
    SHARED_ROOTS,
    WorkspaceAccessDeniedError,
    resolve_expert_workspace_scope,
)
from backend.util.json import SafeJson
from backend.util.platform_payment import is_platform_payment_enabled
from backend.util.sql import escape_like
from backend.util.text_limits import (
    MAX_FILE_NAME_LENGTH,
    MAX_FILE_PATH_LENGTH,
    MAX_MIME_TYPE_LENGTH,
)

if TYPE_CHECKING:
    # Imported for typing only: workspace_folder imports this module.
    from backend.data.workspace_folder import WorkspaceFolder

_UUID_RE = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I
)

logger = logging.getLogger(__name__)


class Workspace(pydantic.BaseModel):
    """Pydantic model for UserWorkspace, safe for RPC transport."""

    id: str
    user_id: str
    created_at: datetime
    updated_at: datetime

    @staticmethod
    def from_db(workspace: "UserWorkspace") -> "Workspace":
        return Workspace(
            id=workspace.id,
            user_id=workspace.userId,
            created_at=workspace.createdAt,
            updated_at=workspace.updatedAt,
        )


class WorkspaceFile(pydantic.BaseModel):
    """Pydantic model for UserWorkspaceFile, safe for RPC transport."""

    id: str
    workspace_id: str
    created_at: datetime
    updated_at: datetime
    name: str
    path: str
    storage_path: str
    mime_type: str
    size_bytes: int
    checksum: Optional[str] = None
    is_deleted: bool = False
    deleted_at: Optional[datetime] = None
    folder_id: Optional[str] = None
    metadata: dict = pydantic.Field(default_factory=dict)
    organization_id: Optional[str] = None
    team_id: Optional[str] = None
    session_id: Optional[str] = None
    execution_id: Optional[str] = None
    scope_resolved: bool = True
    is_user_global_config: bool = False
    is_internal: bool = False
    # Not a column: on what WorkspaceManager.write_file returns, the live file
    # this write replaced. Kept off every serialized form of the file.
    replaced_file_id: Optional[str] = pydantic.Field(default=None, exclude=True)

    @staticmethod
    def from_db(file: "UserWorkspaceFile") -> "WorkspaceFile":
        return WorkspaceFile(
            id=file.id,
            workspace_id=file.workspaceId,
            created_at=file.createdAt,
            updated_at=file.updatedAt,
            name=file.name,
            path=file.path,
            storage_path=file.storagePath,
            mime_type=file.mimeType,
            size_bytes=file.sizeBytes,
            checksum=file.checksum,
            is_deleted=file.isDeleted,
            deleted_at=file.deletedAt,
            folder_id=file.folderId,
            metadata=file.metadata if isinstance(file.metadata, dict) else {},
            organization_id=file.organizationId,
            team_id=file.teamId,
            session_id=file.sessionId,
            execution_id=file.executionId,
            scope_resolved=file.scopeResolved,
            is_user_global_config=file.isUserGlobalConfig,
            is_internal=file.isInternal,
        )


def workspace_scope_key(
    organization_id: str | None,
    team_id: str | None,
    *,
    user_global_config: bool = False,
) -> str:
    """The key a workspace file or folder is stored under for its scope, as
    the workspace guards set it (migration 20261222120202_tenancy_guards). A
    row this code writes always carries one."""
    if user_global_config:
        return "__user_global__"
    return f"{organization_id or '__personal__'}:{team_id or '__org__'}"


def _workspace_scope_where(
    organization_id: str | None,
    team_id: str | None,
    *,
    user_global_config: bool = False,
) -> UserWorkspaceFileWhereInput:
    return {
        "organizationId": None if user_global_config else organization_id,
        "teamId": None if user_global_config else team_id,
        "scopeResolved": True,
        "isUserGlobalConfig": user_global_config,
    }


def _member_scopes_where(
    organization_id: str | None, team_ids: list[str], *, root_only: bool
) -> UserWorkspaceFileWhereInput:
    """The organization's home together with the teams *team_ids*. A team's
    folders aren't listed beside the home's, so *root_only* leaves out only
    what the home's own folders hold."""
    home: UserWorkspaceFileWhereInput = {"teamId": None}
    if root_only:
        home["folderId"] = None
    return {
        "organizationId": organization_id,
        "scopeResolved": True,
        "isUserGlobalConfig": False,
        "OR": [home, {"teamId": {"in": team_ids}}],
    }


@db_endpoint
async def get_or_create_workspace(user_id: str) -> Workspace:
    """
    Get user's workspace, creating one if it doesn't exist.

    Reads first, because the workspace nearly always exists: an upsert with
    nothing to update cost ~0.2 s a call in prod, against ~0.12 s for a
    read. Two first calls racing to create it are settled by the unique
    ``userId``: the one that loses reads the winner's row.

    Args:
        user_id: The user's ID

    Returns:
        Workspace instance
    """
    workspace = await UserWorkspace.prisma().find_unique(where={"userId": user_id})
    if workspace is None:
        try:
            workspace = await UserWorkspace.prisma().create(data={"userId": user_id})
        except UniqueViolationError:
            workspace = await UserWorkspace.prisma().find_unique(
                where={"userId": user_id}
            )
            if workspace is None:
                raise

    return Workspace.from_db(workspace)


async def get_workspace(user_id: str) -> Optional[Workspace]:
    """
    Get user's workspace if it exists.

    Args:
        user_id: The user's ID

    Returns:
        Workspace instance or None
    """
    workspace = await UserWorkspace.prisma().find_unique(where={"userId": user_id})
    return Workspace.from_db(workspace) if workspace else None


@db_endpoint
async def create_workspace_file(
    workspace_id: str,
    file_id: str,
    name: str,
    path: str,
    storage_path: str,
    mime_type: str,
    size_bytes: int,
    checksum: Optional[str] = None,
    metadata: Optional[dict] = None,
    organization_id: str | None = None,
    team_id: str | None = None,
    session_id: str | None = None,
    execution_id: str | None = None,
    user_global_config: bool = False,
    is_internal: bool = False,
    storage_limit_bytes: int = 0,
    replacing_file_id: Optional[str] = None,
) -> WorkspaceFile:
    """
    Create a new workspace file record.

    Raises ``UniqueViolationError`` if a record with the same
    ``(workspaceId, path)`` already exists.  The caller
    (``WorkspaceManager._persist_db_record``) relies on this to trigger
    its delete-old-file-then-retry flow, which cleans up the old storage
    blob before re-creating the DB record.  Using ``upsert`` here would
    silently overwrite ``storagePath`` and orphan the old blob in storage.

    Args:
        workspace_id: The workspace ID
        file_id: The file ID (same as used in storage path for consistency)
        name: User-visible filename
        path: Virtual path (e.g., "/documents/report.pdf")
        storage_path: Actual storage path (GCS or local)
        mime_type: MIME type of the file
        size_bytes: File size in bytes
        checksum: Optional SHA256 checksum
        metadata: Optional additional metadata
        is_internal: Otto's own working file, left out of the user's lists
        storage_limit_bytes: The owner's storage quota (0 for none); a row
            that would not fit is refused with ``storage_limit_exceeded``
        replacing_file_id: The live file at ``path`` this one replaces; it is
            soft-deleted in the same transaction, so a refused write keeps it,
            and only while it is still at ``path``

    ``file_id``, minted by the caller once per file it writes, is the row's
    id: a resend of this call, made when its answer was lost, finds the row
    its first send wrote, in the same workspace at the same path and storage
    path, and answers with it (`created_once`). That is looked up before the
    quota and the file it replaces, which the first send already counted and
    retired, could refuse the resend.

    Returns:
        Created WorkspaceFile instance
    """
    # Normalize path to start with /
    if not path.startswith("/"):
        path = f"/{path}"

    async def written() -> WorkspaceFile | None:
        # By key, path and storage path only, with no scope and deleted rows
        # included: the key is a UUID4 the server mints for each file, so a
        # row under it is this write's. A file id a caller chose would need
        # the scope and ``isDeleted`` filters here.
        row = await UserWorkspaceFile.prisma().find_first(
            where={
                "id": file_id,
                "workspaceId": workspace_id,
                "path": path,
                "storagePath": storage_path,
            }
        )
        return WorkspaceFile.from_db(row) if row else None

    async def write() -> WorkspaceFile:
        # Only rows in the scope the file lands in hold its path, so only they
        # are replaced; every other live file still counts toward the quota.
        scope = _workspace_scope_where(
            organization_id, team_id, user_global_config=user_global_config
        )
        async with transaction() as tx:
            await tx.execute_raw("SET TRANSACTION ISOLATION LEVEL READ COMMITTED")
            await require_storage_room(
                tx,
                workspace_id,
                size_bytes,
                storage_limit_bytes,
                replacing=[path],
                replacing_scope=scope,
            )
            if replacing_file_id is not None:
                retired = await tx.userworkspacefile.update_many(
                    where={
                        "id": replacing_file_id,
                        "workspaceId": workspace_id,
                        "path": path,
                        "isDeleted": False,
                        **scope,
                    },
                    data={"isDeleted": True, "deletedAt": datetime.now(timezone.utc)},
                )
                if not retired:
                    # It left the path after the count: count again as the
                    # path is now.
                    await require_storage_room(
                        tx,
                        workspace_id,
                        size_bytes,
                        storage_limit_bytes,
                        replacing=[path],
                        replacing_scope=scope,
                    )
            file = await tx.userworkspacefile.create(
                data={
                    "id": file_id,
                    "workspaceId": workspace_id,
                    "name": name,
                    "path": path,
                    "storagePath": storage_path,
                    "mimeType": mime_type,
                    "sizeBytes": size_bytes,
                    "checksum": checksum,
                    "metadata": SafeJson(metadata or {}),
                    "organizationId": organization_id,
                    "teamId": team_id,
                    "sessionId": session_id,
                    "executionId": execution_id,
                    "scopeKey": workspace_scope_key(
                        organization_id,
                        team_id,
                        user_global_config=user_global_config,
                    ),
                    "scopeResolved": True,
                    "isUserGlobalConfig": user_global_config,
                    "isInternal": is_internal,
                }
            )

        logger.info(
            f"Created workspace file {file.id} at path {path} "
            f"in workspace {workspace_id}"
        )
        return WorkspaceFile.from_db(file)

    return await created_once(file_id, written, write)


async def require_storage_room(
    tx: Prisma,
    workspace_id: str,
    added_bytes: int,
    limit_bytes: int,
    replacing: Collection[str] = (),
    *,
    replacing_scope: UserWorkspaceFileWhereInput,
) -> None:
    """Refuse a write of ``added_bytes`` that would take the workspace past
    ``limit_bytes`` (0 for none), counting the live files at ``replacing`` in
    ``replacing_scope`` (the scope the write lands in) as gone. The quota is
    the owner's, so the files of every other scope in the workspace count.
    Holds the workspace's storage lock until ``tx`` ends, so writes racing for
    the last free space are decided one at a time.

    ``tx`` must be READ COMMITTED, so the count sees what the previous lock
    holder committed, and must take no other advisory lock after this one.
    """
    if limit_bytes <= 0:
        return
    await tx.execute_raw(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        f"workspace-storage:{workspace_id}",
    )
    used = await _live_size(tx, workspace_id, replacing, replacing_scope)
    if used + added_bytes > limit_bytes:
        raise storage_limit_exceeded(used, limit_bytes)


async def _live_size(
    tx: Prisma,
    workspace_id: str,
    replacing: Collection[str],
    replacing_scope: UserWorkspaceFileWhereInput,
) -> int:
    rows = await tx.query_raw(
        'SELECT COALESCE(SUM("sizeBytes"), 0)::bigint AS used '
        'FROM "UserWorkspaceFile" WHERE "workspaceId" = $1 AND NOT "isDeleted"',
        workspace_id,
    )
    replaced = (
        await tx.userworkspacefile.find_many(
            where={
                "workspaceId": workspace_id,
                "isDeleted": False,
                "path": {"in": list(replacing)},
                **replacing_scope,
            }
        )
        if replacing
        else []
    )
    return max(0, int(rows[0]["used"]) - sum(f.sizeBytes for f in replaced))


class FileAttributeTooLongError(ValueError):
    """A workspace file's name, path or MIME type is longer than a row keeps."""


def require_storable_file_attributes(
    name: str, path: str, mime_type: str | None
) -> None:
    """Refuse a file whose name, virtual path or MIME type is over its limit,
    before anything is stored."""
    for label, value, limit in (
        ("File name", name, MAX_FILE_NAME_LENGTH),
        ("File path", path, MAX_FILE_PATH_LENGTH),
        ("MIME type", mime_type or "", MAX_MIME_TYPE_LENGTH),
    ):
        if len(value) > limit:
            raise FileAttributeTooLongError(
                f"{label} is too long: {len(value)} characters, "
                f"the limit is {limit}"
            )


def storage_limit_exceeded(used_bytes: int, limit_bytes: int) -> ValueError:
    """The refusal every quota check raises; callers map its prefix. The
    upload toast shows it, so it offers a plan only where there are plans."""
    advice = (
        "Delete some files or upgrade your plan for more storage."
        if is_platform_payment_enabled()
        else "Delete some files to free up space."
    )
    return ValueError(
        "Storage limit exceeded. "
        f"You've used {format_bytes(used_bytes)} of your "
        f"{format_bytes(limit_bytes)} quota. {advice}"
    )


def format_bytes(n: int) -> str:
    """Format bytes as a human-readable string (e.g. 250 MB, 1.0 GB)."""
    KB, MB, GB = 1024, 1024**2, 1024**3
    if n < KB:
        return f"{n} B"
    if n < MB:
        kb = round(n / KB)
        return f"{n / MB:.1f} MB" if kb >= 1024 else f"{kb} KB"
    if n < GB:
        mb = round(n / MB)
        return f"{n / GB:.1f} GB" if mb >= 1024 else f"{mb} MB"
    return f"{n / GB:.1f} GB"


@db_endpoint
async def get_workspace_file(
    file_id: str,
    workspace_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    *,
    user_global_config: bool = False,
) -> Optional[WorkspaceFile]:
    """
    Get a workspace file by ID.

    Args:
        file_id: The file ID
        workspace_id: Workspace ID for scoping (required)

    Returns:
        WorkspaceFile instance or None
    """
    where_clause: UserWorkspaceFileWhereInput = {
        "id": file_id,
        "isDeleted": False,
        "workspaceId": workspace_id,
        **_workspace_scope_where(
            organization_id,
            team_id,
            user_global_config=user_global_config,
        ),
    }

    file = await UserWorkspaceFile.prisma().find_first(where=where_clause)
    return WorkspaceFile.from_db(file) if file else None


async def get_workspace_file_scopes(
    user_id: str, file_ids: list[str]
) -> dict[str, tuple[str | None, str | None]]:
    """The organization and team of each of the user's live files among these
    ids.

    Deleted files and ids that aren't in the user's workspace are left out.
    """
    if not file_ids:
        return {}
    files = await UserWorkspaceFile.prisma().find_many(
        where={
            "id": {"in": file_ids},
            "isDeleted": False,
            "Workspace": {"is": {"userId": user_id}},
        }
    )
    return {file.id: (file.organizationId, file.teamId) for file in files}


@db_endpoint
async def get_workspace_file_by_path(
    workspace_id: str,
    path: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    *,
    user_global_config: bool = False,
) -> Optional[WorkspaceFile]:
    """
    Get a workspace file by its virtual path.

    Args:
        workspace_id: The workspace ID
        path: Virtual path

    Returns:
        WorkspaceFile instance or None
    """
    # Normalize path
    if not path.startswith("/"):
        path = f"/{path}"

    file = await UserWorkspaceFile.prisma().find_first(
        where={
            "workspaceId": workspace_id,
            "path": path,
            "isDeleted": False,
            **_workspace_scope_where(
                organization_id,
                team_id,
                user_global_config=user_global_config,
            ),
        }
    )
    return WorkspaceFile.from_db(file) if file else None


async def list_hidden_file_ids(user_id: str, file_ids: list[str]) -> set[str]:
    """Which of these files, in the user's own workspace, the user's file lists
    leave out: deleted ones, and Otto's working files (``isInternal``)."""
    if not file_ids:
        return set()
    rows = await UserWorkspaceFile.prisma().find_many(
        where={
            "id": {"in": file_ids},
            "Workspace": {"is": {"userId": user_id}},
            "OR": [{"isDeleted": True}, {"isInternal": True}],
        }
    )
    return {row.id for row in rows}


@db_endpoint
async def list_workspace_files(
    workspace_id: str,
    path_prefix: Optional[str] = None,
    path_not_starts_with: Optional[str] = None,
    include_deleted: bool = False,
    limit: Optional[int] = None,
    offset: int = 0,
    name_contains: Optional[str] = None,
    metadata_equals: Optional[dict] = None,
    metadata_not_equals: Optional[dict] = None,
    folder_id: Optional[str] = None,
    folder_ids: Optional[list[str]] = None,
    root_only: bool = False,
    organization_id: str | None = None,
    team_id: str | None = None,
    user_global_config: bool = False,
    allowed_path_prefixes: Optional[list[str]] = None,
    include_user_files: bool = False,
    include_internal: bool = True,
    created_after: Optional[datetime] = None,
    created_before: Optional[datetime] = None,
    with_team_ids: Optional[list[str]] = None,
    file_ids: Optional[list[str]] = None,
) -> list[WorkspaceFile]:
    """
    List files in a workspace.

    Args:
        workspace_id: The workspace ID
        path_prefix: Optional path prefix to filter (e.g., "/documents/")
        path_not_starts_with: Optional path prefix to *exclude* from results.
            Generic path filter; the Artifacts origin filter is handled
            separately via ``metadata_equals``/``metadata_not_equals``.
        include_deleted: Whether to include soft-deleted files
        limit: Maximum number of files to return
        offset: Number of files to skip
        name_contains: Case-insensitive substring filter applied to
            ``name``. Used by /search/global so files are findable by
            literal name match without waiting on async embedding.
        metadata_equals: Match files whose ``metadata`` JSON equals this
            object exactly. Used by the Artifacts page "Uploaded" filter
            (``{"origin": "user-upload"}``).
        metadata_not_equals: Match files whose ``metadata`` JSON does *not*
            equal this object. Used by the "Generated" filter. ``metadata``
            is never SQL NULL (column default ``{}``), so whole-object
            inequality is null-safe and covers untagged/legacy files.
        folder_id: If set, only return files in this folder.
        folder_ids: If set, only return files in any of these folders — a
            folder and its descendants, for a recursive listing. An empty
            list matches nothing. Ignored when ``folder_id`` is set.
        root_only: If True, only return root-level files (folderId IS NULL).
            Ignored when either folder filter is set.
        allowed_path_prefixes: When set, only files whose path starts with
            one of these prefixes are returned (ANDed with ``path_prefix``).
            An empty list matches nothing. Used to apply an expert session's
            resolved scope inside the query so pagination stays correct.
        include_user_files: Widen ``allowed_path_prefixes`` with the owner's
            own files (see :func:`_scope_branches`). Ignored when the caller
            passes no prefixes, which already reaches the whole workspace.
        include_internal: Whether to return Otto's own working files
            (``isInternal``). Otto's tools read them, so it defaults to
            ``True``; every list a person sees must pass ``False``.
        created_after: Only files written at or after this instant.
        created_before: Only files written before this instant. Both apply
            in the query, ahead of ``limit``, so newer files cannot crowd
            out the ones a window asks for.
        with_team_ids: At an organization's home (``team_id`` None), also
            list the files in these of its teams. The caller names only
            teams the workspace's owner is an active member of.
        file_ids: Only these files, ahead of ``limit``. An empty list matches
            nothing.

    Returns:
        List of WorkspaceFile instances
    """
    where = _files_where(
        workspace_id,
        path_prefix=path_prefix,
        path_not_starts_with=path_not_starts_with,
        include_deleted=include_deleted,
        name_contains=name_contains,
        metadata_equals=metadata_equals,
        metadata_not_equals=metadata_not_equals,
        folder_id=folder_id,
        folder_ids=folder_ids,
        root_only=root_only,
        organization_id=organization_id,
        team_id=team_id,
        user_global_config=user_global_config,
        allowed_path_prefixes=allowed_path_prefixes,
        include_user_files=include_user_files,
        include_internal=include_internal,
        created_after=created_after,
        created_before=created_before,
        with_team_ids=with_team_ids,
        file_ids=file_ids,
    )
    if where is None:
        return []
    files = await UserWorkspaceFile.prisma().find_many(
        where=where,
        order={"createdAt": "desc"},
        take=limit,
        skip=offset,
    )
    return [WorkspaceFile.from_db(f) for f in files]


def _scope_branches(
    allowed_path_prefixes: Optional[list[str]],
    include_user_files: bool,
) -> Optional[list[UserWorkspaceFileWhereInput]]:
    """The OR-branches a scoped listing may match, or None when unscoped.

    Nested under ``AND`` by the callers so the scope filter can never replace
    another ``OR`` branch added later; scope prefixes are always rooted. An
    empty list means the scope reaches nothing, which callers answer with an
    empty result rather than an unfiltered query.
    """
    if allowed_path_prefixes is None:
        return None
    branches: list[UserWorkspaceFileWhereInput] = [
        {"path": {"startswith": escape_like(prefix)}}
        for prefix in allowed_path_prefixes
    ]
    if include_user_files:
        # The owner's own uploads: every path outside the managed roots, which
        # is the SQL form of ``workspace_scope.is_user_file_path``.
        branches.append(
            {
                "NOT": [
                    {"path": {"startswith": escape_like(root)}} for root in SHARED_ROOTS
                ]
            }
        )
    return branches


@db_endpoint
async def count_workspace_files(
    workspace_id: str,
    path_prefix: Optional[str] = None,
    include_deleted: bool = False,
    organization_id: str | None = None,
    team_id: str | None = None,
    *,
    user_global_config: bool = False,
    all_scopes: bool = False,
    folder_id: Optional[str] = None,
    folder_ids: Optional[list[str]] = None,
    root_only: bool = False,
    allowed_path_prefixes: Optional[list[str]] = None,
    include_user_files: bool = False,
    include_internal: bool = True,
    with_team_ids: Optional[list[str]] = None,
) -> int:
    """
    Count files in a workspace.

    Args:
        workspace_id: The workspace ID
        path_prefix: Optional path prefix to filter (e.g., "/sessions/abc123/")
        include_deleted: Whether to include soft-deleted files
        folder_id: See :func:`list_workspace_files`.
        folder_ids: See :func:`list_workspace_files`.
        root_only: See :func:`list_workspace_files`.
        allowed_path_prefixes: See :func:`list_workspace_files`.
        include_user_files: See :func:`list_workspace_files`.
        include_internal: See :func:`list_workspace_files`.
        with_team_ids: See :func:`list_workspace_files`.

    Returns:
        Number of files
    """
    where = _files_where(
        workspace_id,
        path_prefix=path_prefix,
        include_deleted=include_deleted,
        folder_id=folder_id,
        folder_ids=folder_ids,
        root_only=root_only,
        organization_id=organization_id,
        team_id=team_id,
        user_global_config=user_global_config,
        all_scopes=all_scopes,
        allowed_path_prefixes=allowed_path_prefixes,
        include_user_files=include_user_files,
        include_internal=include_internal,
        with_team_ids=with_team_ids,
    )
    if where is None:
        return 0
    return await UserWorkspaceFile.prisma().count(where=where)


def _files_where(
    workspace_id: str,
    *,
    path_prefix: Optional[str] = None,
    path_not_starts_with: Optional[str] = None,
    include_deleted: bool = False,
    name_contains: Optional[str] = None,
    metadata_equals: Optional[dict] = None,
    metadata_not_equals: Optional[dict] = None,
    folder_id: Optional[str] = None,
    folder_ids: Optional[list[str]] = None,
    root_only: bool = False,
    organization_id: str | None = None,
    team_id: str | None = None,
    user_global_config: bool = False,
    all_scopes: bool = False,
    allowed_path_prefixes: Optional[list[str]] = None,
    include_user_files: bool = False,
    include_internal: bool = True,
    created_after: Optional[datetime] = None,
    created_before: Optional[datetime] = None,
    with_team_ids: Optional[list[str]] = None,
    file_ids: Optional[list[str]] = None,
) -> Optional[UserWorkspaceFileWhereInput]:
    """The filter :func:`list_workspace_files` documents, or ``None`` when it
    can match nothing; built once so a count always totals the listing. The
    organization and team scope it, unless *all_scopes* (a count across them)."""
    scope_branches = _scope_branches(allowed_path_prefixes, include_user_files)
    if scope_branches is not None and not scope_branches:
        return None
    where_clause: UserWorkspaceFileWhereInput = {"workspaceId": workspace_id}
    spans_teams = bool(with_team_ids) and team_id is None and not all_scopes
    if spans_teams:
        where_clause.update(
            _member_scopes_where(
                organization_id, with_team_ids or [], root_only=root_only
            )
        )
    elif not all_scopes:
        where_clause.update(
            _workspace_scope_where(
                organization_id,
                team_id,
                user_global_config=user_global_config,
            )
        )
    if not include_deleted:
        where_clause["isDeleted"] = False

    if file_ids is not None:
        where_clause["id"] = {"in": file_ids}

    if not include_internal:
        where_clause["isInternal"] = False

    if folder_id:
        where_clause["folderId"] = folder_id
    elif folder_ids is not None:
        if not folder_ids:
            return None
        where_clause["folderId"] = {"in": folder_ids}
    elif root_only and not spans_teams:
        where_clause["folderId"] = None

    if path_prefix:
        # Normalize prefix
        if not path_prefix.startswith("/"):
            path_prefix = f"/{path_prefix}"
        where_clause["path"] = {"startswith": escape_like(path_prefix)}

    not_clause: list[UserWorkspaceFileWhereInput] = []
    if path_not_starts_with:
        if not path_not_starts_with.startswith("/"):
            path_not_starts_with = f"/{path_not_starts_with}"
        not_clause.append({"path": {"startswith": escape_like(path_not_starts_with)}})

    if metadata_equals is not None:
        where_clause["metadata"] = {"equals": SafeJson(metadata_equals)}

    if metadata_not_equals is not None:
        not_clause.append({"metadata": {"equals": SafeJson(metadata_not_equals)}})

    if not_clause:
        where_clause["NOT"] = not_clause

    if name_contains:
        where_clause["name"] = {
            "contains": escape_like(name_contains),
            "mode": "insensitive",
        }

    if created_after is not None and created_before is not None:
        where_clause["createdAt"] = {"gte": created_after, "lt": created_before}
    elif created_after is not None:
        where_clause["createdAt"] = {"gte": created_after}
    elif created_before is not None:
        where_clause["createdAt"] = {"lt": created_before}

    if scope_branches:
        where_clause["AND"] = [{"OR": scope_branches}]

    return where_clause


async def rename_workspace_file(
    file_id: str,
    workspace_id: str,
    name: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> Optional[WorkspaceFile]:
    """Rename a file in place: its virtual path keeps its folder and gets the
    new name; the storage blob is untouched.

    Raises ``UniqueViolationError`` when another file already lives at the
    resulting path, so the caller can answer with a conflict.

    Returns the updated file, or None when it does not exist in the workspace.
    """
    file = await get_workspace_file(file_id, workspace_id, organization_id, team_id)
    if file is None:
        return None
    require_storable_file_attributes(
        name, posixpath.join(posixpath.dirname(file.path), name), None
    )
    folder = skill_owner_folder(
        posixpath.join(posixpath.dirname(file.path), "SKILL.md")
    )
    if folder is not None:
        from backend.data.workspace_skill import rename_workspace_skill_file

        return await rename_workspace_skill_file(
            file_id, workspace_id, name, folder, organization_id, team_id
        )
    new_path = posixpath.join(posixpath.dirname(file.path), name)
    updated = await UserWorkspaceFile.prisma().update(
        where={"id": file_id},
        data={"name": name, "path": new_path},
    )
    if updated is None:
        return None
    logger.info(f"Renamed workspace file {file_id} to {new_path}")
    return WorkspaceFile.from_db(updated)


@db_endpoint
async def soft_delete_workspace_file(
    file_id: str,
    workspace_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    *,
    user_global_config: bool = False,
) -> Optional[WorkspaceFile]:
    """
    Soft-delete a workspace file.

    The row keeps the path it was deleted at: the unique index over
    ``(workspaceId, path)`` covers live rows only, so the path is free for the
    next write and the record still says where the file was.

    Args:
        file_id: The file ID
        workspace_id: Workspace ID for scoping (required)

    A resend of this call (`answering_a_resend`), made by its client when the
    answer was lost, finds the file already deleted, by its first send: it
    answers with the deleted row as that send did, so its caller still
    deletes the blob. A first send that finds the file gone answers None.

    Returns:
        Updated WorkspaceFile instance or None if not found
    """
    # First verify the file exists and belongs to workspace
    file = await get_workspace_file(
        file_id,
        workspace_id,
        organization_id,
        team_id,
        user_global_config=user_global_config,
    )
    if file is None:
        if not answering_a_resend():
            return None
        deleted = await UserWorkspaceFile.prisma().find_first(
            where={
                "id": file_id,
                "isDeleted": True,
                "workspaceId": workspace_id,
                **_workspace_scope_where(
                    organization_id,
                    team_id,
                    user_global_config=user_global_config,
                ),
            }
        )
        return WorkspaceFile.from_db(deleted) if deleted else None

    updated = await UserWorkspaceFile.prisma().update(
        where={"id": file_id},
        data={
            "isDeleted": True,
            "deletedAt": datetime.now(timezone.utc),
        },
    )

    logger.info(f"Soft-deleted workspace file {file_id}")
    return WorkspaceFile.from_db(updated) if updated else None


async def resolve_workspace_files(
    user_id: str,
    file_ids: list[str],
    organization_id: str | None = None,
    team_id: str | None = None,
    session_id: str | None = None,
) -> list[UserWorkspaceFile]:
    """Return workspace-scoped file records for the given IDs.

    Filters out non-UUID entries, then queries only IDs that belong to the
    caller's workspace and are not soft-deleted.  Safe to call with
    untrusted input — invalid IDs and cross-user IDs are silently dropped.
    """
    valid_ids = [fid for fid in file_ids if _UUID_RE.fullmatch(fid)]
    if not valid_ids:
        return []
    workspace = await get_or_create_workspace(user_id)
    return await UserWorkspaceFile.prisma().find_many(
        where={
            "id": {"in": valid_ids},
            "workspaceId": workspace.id,
            "isDeleted": False,
            "organizationId": organization_id,
            "teamId": team_id,
            "scopeResolved": True,
            "isUserGlobalConfig": False,
            **({"sessionId": session_id} if session_id is not None else {}),
        }
    )


async def resolve_attachable_workspace_files(
    user_id: str,
    file_ids: list[str],
    *,
    session_id: str,
    expert_id: str | None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> list[UserWorkspaceFile]:
    """Resolve attachment IDs for a message sent in ``session_id``.

    Personal Otto sessions may attach any file in the owner's workspace.
    Expert sessions are confined to the expert's resolved scope — their own
    conversations plus the owner's own files — so only another expert's
    conversation file is refused, with a ``WorkspaceAccessDeniedError`` naming
    the files so the caller can surface a clear error instead of leaking the
    file's metadata into the turn.

    Runs in the API server with direct DB access, so the resolver is called
    in-process; code in the executor must go through ``workspace_db()``.
    """
    files = await resolve_workspace_files(user_id, file_ids, organization_id, team_id)
    if expert_id is None or not files:
        return files
    scope = await resolve_expert_workspace_scope(user_id, expert_id)
    scope = scope.with_session(session_id)
    denied = [f.name for f in files if not scope.allows_path(f.path)]
    if denied:
        raise WorkspaceAccessDeniedError(
            "These files belong to another expert's conversations and cannot "
            f"be attached here: {', '.join(denied)}."
        )
    return files


def build_files_block(
    files: list[UserWorkspaceFile],
    folders: Optional[list["WorkspaceFolder"]] = None,
) -> str:
    """Return a formatted ``[Attached files]`` block for injection into a message.

    An attached folder is named rather than expanded: the model opens it with
    ``list_workspace_files``, so attaching one costs a line whatever it holds.

    Returns an empty string when nothing is attached so callers can do a simple
    ``message += build_files_block(files)`` without an extra ``if`` check.
    """
    if not files and not folders:
        return ""
    lines = [
        f"- {f.name} ({f.mimeType}, {round(f.sizeBytes / 1024, 1)} KB), file_id={f.id}"
        for f in files
    ]
    lines += [
        f"- {d.name} (folder, {d.file_count} file(s) directly inside), folder_id={d.id}"
        for d in folders or []
    ]
    hints = []
    if files:
        hints.append(
            "Use read_workspace_file with the file_id to access file contents."
        )
    if folders:
        hints.append(
            "Use list_workspace_files with the folder_id to see what is in a folder."
        )
    return "\n\n[Attached files]\n" + "\n".join(lines) + "\n" + "\n".join(hints)


@db_endpoint
async def get_workspace_total_size(
    workspace_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    *,
    all_scopes: bool = False,
) -> int:
    total, _ = await get_workspace_size_breakdown(
        workspace_id, organization_id, team_id, all_scopes=all_scopes
    )
    return total


async def get_workspace_size_breakdown(
    workspace_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
    *,
    all_scopes: bool = False,
) -> tuple[int, int]:
    """The workspace's total size and the part of it held by files the user's
    lists leave out (``isInternal``: skill packages and Otto's working
    files), summed by the database. Internal files use the quota like any other."""
    where: UserWorkspaceFileWhereInput = {
        "workspaceId": workspace_id,
        "isDeleted": False,
    }
    if not all_scopes:
        where.update(_workspace_scope_where(organization_id, team_id))
    rows = await UserWorkspaceFile.prisma().group_by(
        by=["isInternal"],
        where=where,
        sum={"sizeBytes": True},
    )
    sizes = {
        bool(row["isInternal"]): int((row.get("_sum") or {}).get("sizeBytes") or 0)
        for row in rows
    }
    internal = sizes.get(True, 0)
    return sizes.get(False, 0) + internal, internal
