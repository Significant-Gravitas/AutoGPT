"""
WorkspaceManager for managing user workspace file operations.

This module provides a high-level interface for workspace file operations,
combining the storage backend and database layer.
"""

import asyncio
import inspect
import logging
import mimetypes
import posixpath
import re
import uuid
from collections.abc import AsyncIterator, Callable, Collection, Sequence
from contextlib import asynccontextmanager
from datetime import datetime
from typing import TYPE_CHECKING, Awaitable, Optional, TypeVar

from prisma.errors import DataError, UniqueViolationError
from pydantic import BaseModel

from backend.data import workspace as workspace_rows
from backend.data import workspace_skill as workspace_skill_rows
from backend.data.acting_for import access_to_act_for, acting_for
from backend.data.db_accessors import (
    LiveResourceAccessGuard,
    LiveResourceAccessRevoked,
    credit_db,
    require_exact_chat_session_scope,
    workspace_db,
    workspace_folder_db,
    workspace_skill_db,
)
from backend.data.db_errors import sqlstate
from backend.data.entitlement_limits import get_workspace_storage_limit_bytes
from backend.data.scoped_writes import checked_writes
from backend.data.skill_capacity import skill_owner_folder
from backend.data.tenancy import ResourceAccess
from backend.data.workspace import (
    WorkspaceFile,
    require_storable_file_attributes,
    storage_limit_exceeded,
)
from backend.data.workspace_internal import is_internal_workspace_file
from backend.data.workspace_scope import (
    EXPERT_FILE_ACCESS_DENIED,
    SHARED_ROOTS,
    WorkspaceAccessDeniedError,
    WorkspaceScope,
)
from backend.data.workspace_skill import (
    WorkspaceSkillFile,
    WorkspaceSkillPublication,
    WorkspaceSkillWrite,
    publication_refusal,
)
from backend.util.exceptions import NotAuthorizedError
from backend.util.settings import Config
from backend.util.virus_scanner import scan_content_safe
from backend.util.workspace_storage import (
    WorkspaceStorageBackend,
    compute_file_checksum,
    get_workspace_storage,
)

if TYPE_CHECKING:
    from backend.data.workspace_folder import WorkspaceFolder


logger = logging.getLogger(__name__)
T = TypeVar("T")

# What `workspace_db` and `workspace_skill_db` hand out in a process with its
# own database connection: a write made through one takes its own barrier
# (`WorkspaceManager._checked_where_it_writes`).
_WRITTEN_HERE = (workspace_rows, workspace_skill_rows)

# How the file row's own trigger (`enforce_workspace_artifact_scope`) refuses
# a row whose owner has lost the organization or team: a check violation, in
# these words, copied from the trigger's definition in migration
# `20261222120202_tenancy_guards`. A migration that rewords them must change
# them here too, or these refusals go back to being raw `DataError`s.
_CHECK_VIOLATION = "23514"
_LOST_ACCESS_REFUSALS = (
    "workspace artifact owner lacks live organization access",
    "workspace artifact owner lacks live workspace access",
)


def _refused_for_lost_access(error: DataError) -> bool:
    """Whether *error* is the file row's trigger refusing a row whose owner
    has lost the organization or team."""
    return sqlstate(error) == _CHECK_VIOLATION and any(
        refusal in str(error) for refusal in _LOST_ACCESS_REFUSALS
    )


class WorkspaceFileExistsError(ValueError):
    """The path holds a file this write may not replace."""


class SkillPackageFile(BaseModel):
    """One file of a skill package written by :meth:`WorkspaceManager.write_skill_package`."""

    path: str
    content: bytes
    mime_type: str | None = None
    metadata: dict | None = None


class WorkspaceManager:
    """
    Manages workspace file operations.

    Combines storage backend operations with database record management.
    Supports session-scoped file segmentation where files are stored in
    session-specific virtual paths: /sessions/{session_id}/{filename}
    """

    def __init__(
        self,
        user_id: str,
        workspace_id: str,
        session_id: Optional[str] = None,
        *,
        organization_id: str | None = None,
        team_id: str | None = None,
        execution_id: str | None = None,
        access: ResourceAccess = "execute",
        user_global_config: bool = False,
        scope: Optional[WorkspaceScope] = None,
    ):
        """
        Initialize WorkspaceManager.

        Args:
            user_id: The user's ID
            workspace_id: The workspace ID
            session_id: Optional session ID for session-scoped file access
            scope: Resolved grants for an expert session. ``None`` means the
                account owner is acting and every file in the workspace is
                reachable. When set, every operation — by path or by file ID,
                including listings and counts — is confined to the scope.
        """
        self.user_id = user_id
        self.workspace_id = workspace_id
        self.session_id = session_id
        self.scope = scope
        self.organization_id = organization_id
        self.team_id = team_id
        self.execution_id = execution_id
        self.access: ResourceAccess = access
        self.user_global_config = user_global_config
        if user_global_config and any(
            (organization_id, team_id, session_id, execution_id)
        ):
            raise ValueError("User-global workspace files cannot carry tenant scope")
        # Session path prefix for file isolation
        self.session_path = f"/sessions/{session_id}" if session_id else ""

    def _scope_kwargs(self) -> dict:
        return {
            "organization_id": self.organization_id,
            "team_id": self.team_id,
            "user_global_config": self.user_global_config,
        }

    async def _run_scoped(
        self, action: Awaitable[T], *, writes: ResourceAccess | None = None
    ) -> T:
        """*action*, under an access guard for this manager's scope at
        ``self.access``: checked before it starts, once a second while it
        runs, and after it ends, and stopped once access is gone. It holds no
        lock, so a membership change never waits for it. The check after it
        ends can refuse an action whose write landed: the answer is then
        `LiveResourceAccessRevoked`, though the write stands, so a caller
        must not take that answer as "nothing written" and write again.

        What it writes is checked in the call that writes it. Through the
        database manager, the call acts for the user there (`acting_for`),
        at the strictest of what the writes need (*writes*), ``self.access``
        and what its caller already acts for in this same scope
        (`access_to_act_for`), so a manager made to view writes nothing a
        viewer couldn't, and a caller's stricter scope is never loosened. In
        a process with its own database connection, such as the API's,
        nothing reads ``acting_for``: there each write takes the scope's
        barrier itself (`_checked_where_it_writes`). The file row's own
        trigger (``enforce_workspace_artifact_scope``) refuses such a row too,
        which is answered as the guard's refusal is
        (`LiveResourceAccessRevoked`)."""
        if self.user_global_config or self.organization_id is None:
            return await action
        scope = (self.user_id, self.organization_id, self.team_id)
        guard = LiveResourceAccessGuard(credit_db(), *scope, self.access)
        needs = (writes,) if writes is not None else ()
        handed_off = False
        try:
            await guard.validate()
            if self.session_id is not None:
                # A person's own files, scoped to a chat they are in, which
                # may be someone else's multiplayer chat.
                await require_exact_chat_session_scope(
                    self.session_id, *scope, participants=True
                )
            handed_off = True
            with acting_for(*scope, access_to_act_for(*scope, *needs, self.access)):
                try:
                    return await guard.run(action, validated=True)
                except DataError as error:
                    if not _refused_for_lost_access(error):
                        raise
                    raise LiveResourceAccessRevoked(
                        "workspace_access_revoked"
                    ) from error
        finally:
            # A refused action never starts; close it rather than leave it
            # unawaited. Once handed off, guard.run owns it.
            if not handed_off and inspect.iscoroutine(action):
                action.close()

    @asynccontextmanager
    async def _checked_where_it_writes(self, writer: object) -> AsyncIterator[None]:
        """Around one of this workspace's row writes, made through *writer*:
        what `workspace_db` or `workspace_skill_db` handed out. Through the
        database manager's client, the call is checked where it writes
        (`checked_in_call`). Through this process's own module, as in the
        API's, no wrapper sees the call (`backend.data.acting_for`), so the
        write takes the scope's barrier itself (`checked_writes`): a removal
        waits for the write under way, and one that came first refuses it,
        answered as the guard's refusal is (`LiveResourceAccessRevoked`).
        The upload before it holds no lock."""
        if (
            self.user_global_config
            or self.organization_id is None
            or not any(writer is module for module in _WRITTEN_HERE)
        ):
            yield
            return
        scope = (self.user_id, self.organization_id, self.team_id)
        refused = True
        try:
            async with checked_writes(*scope, access_to_act_for(*scope, self.access)):
                refused = False
                yield
        except NotAuthorizedError as refusal:
            if not refused:
                raise
            raise LiveResourceAccessRevoked("workspace_access_revoked") from refusal

    def _authorize_path(self, path: str, *, write: bool = False) -> None:
        if self.scope is not None and not self.scope.allows_path(path, write=write):
            logger.warning(
                "Workspace access denied for expert %s (write=%s): %s",
                self.scope.expert_id,
                write,
                path,
            )
            raise WorkspaceAccessDeniedError(EXPERT_FILE_ACCESS_DENIED)

    def _authorize_file(self, file: WorkspaceFile, *, write: bool = False) -> None:
        self._authorize_path(file.path, write=write)

    def _allowed_prefixes(
        self, requested: Optional[list[str]] = None
    ) -> Optional[list[str]]:
        """Prefixes a listing may span: the scope's, narrowed to ``requested``.

        A requested prefix survives only if it lies inside a scope prefix, so
        this argument can narrow an expert's reach but never widen it.
        """
        if self.scope is None:
            return requested
        allowed = self.scope.read_prefixes
        if requested is None:
            return allowed
        return [p for p in requested if any(p.startswith(a) for a in allowed)]

    def _include_user_files(self, requested: bool) -> bool:
        """Whether a listing also spans the owner's own files.

        A scoped manager answers from its own grant: the scope is resolved
        from persisted attribution, so it decides both directions and a
        caller's argument is only consulted when there is no scope to ask.
        """
        return self.scope.reads_user_files if self.scope is not None else requested

    def _resolve_path(self, path: str) -> str:
        """
        Resolve a path, defaulting to session folder if session_id is set.

        An absolute path into a shared root (:data:`SHARED_ROOTS`) is taken
        as written: another session's folder, or a skill package, which every
        session of the account shares. :meth:`_authorize_path` still applies,
        so an expert reaches only the roots its scope grants.

        Args:
            path: Virtual path (e.g., "/file.txt" or "/sessions/abc123/file.txt")

        Returns:
            Resolved path with session prefix if applicable
        """
        if path.startswith(SHARED_ROOTS):
            return path

        # If we have a session context, prepend session path
        if self.session_path:
            # Normalize the path
            if not path.startswith("/"):
                path = f"/{path}"
            return f"{self.session_path}{path}"

        # No session context, use path as-is
        return path if path.startswith("/") else f"/{path}"

    def _get_effective_path(
        self, path: Optional[str], include_all_sessions: bool
    ) -> Optional[str]:
        """
        Get effective path for list/count operations based on session context.

        Args:
            path: Optional path prefix to filter
            include_all_sessions: If True, don't apply session scoping

        Returns:
            Effective path prefix for database query
        """
        if include_all_sessions:
            # Normalize path to ensure leading slash (stored paths are normalized)
            if path is not None and not path.startswith("/"):
                return f"/{path}"
            return path
        elif path is not None:
            # Resolve the provided path with session scoping
            return self._resolve_path(path)
        elif self.session_path:
            # Default to session folder with trailing slash to prevent prefix collisions
            # e.g., "/sessions/abc" should not match "/sessions/abc123"
            return self.session_path.rstrip("/") + "/"
        else:
            # No session context, use path as-is
            return path

    async def read_file(self, path: str) -> bytes:
        """
        Read file from workspace by virtual path.

        When session_id is set, paths are resolved relative to the session folder
        unless they explicitly reference /sessions/...

        Args:
            path: Virtual path (e.g., "/documents/report.pdf")

        Returns:
            File content as bytes

        Raises:
            FileNotFoundError: If file doesn't exist
        """
        return await self._run_scoped(self._read_file(path))

    async def _read_file(self, path: str) -> bytes:
        db = workspace_db()
        resolved_path = self._resolve_path(path)
        self._authorize_path(resolved_path)
        file = await db.get_workspace_file_by_path(
            self.workspace_id,
            resolved_path,
            **self._scope_kwargs(),
        )
        if file is None:
            raise FileNotFoundError(f"File not found at path: {resolved_path}")

        storage = await get_workspace_storage()
        return await storage.retrieve(file.storage_path)

    async def read_file_by_id(self, file_id: str) -> bytes:
        """
        Read file from workspace by file ID.

        Args:
            file_id: The file's ID

        Returns:
            File content as bytes

        Raises:
            FileNotFoundError: If file doesn't exist
        """
        return await self._run_scoped(self._read_file_by_id(file_id))

    async def _read_file_by_id(self, file_id: str) -> bytes:
        db = workspace_db()
        file = await db.get_workspace_file(
            file_id,
            self.workspace_id,
            **self._scope_kwargs(),
        )
        if file is None:
            raise FileNotFoundError(f"File not found: {file_id}")
        self._authorize_file(file)

        storage = await get_workspace_storage()
        return await storage.retrieve(file.storage_path)

    async def read_file_head_by_id(self, file_id: str, max_bytes: int) -> bytes:
        """Read at most ``max_bytes`` from the start of a file, by file ID.

        For a preview or a slice near the start, so a large file is not
        loaded whole. Authorized exactly as ``read_file_by_id``.
        """
        return await self._run_scoped(self._read_file_head_by_id(file_id, max_bytes))

    async def _read_file_head_by_id(self, file_id: str, max_bytes: int) -> bytes:
        db = workspace_db()
        file = await db.get_workspace_file(
            file_id,
            self.workspace_id,
            **self._scope_kwargs(),
        )
        if file is None:
            raise FileNotFoundError(f"File not found: {file_id}")
        self._authorize_file(file)

        storage = await get_workspace_storage()
        return await storage.retrieve_partial(file.storage_path, max_bytes)

    async def write_file(
        self,
        content: bytes,
        filename: str,
        path: Optional[str] = None,
        mime_type: Optional[str] = None,
        overwrite: bool = False,
        metadata: Optional[dict] = None,
        scanned_checksums: Collection[str] = (),
        rename_on_conflict: bool = False,
        replace_internal_only: bool = False,
    ) -> WorkspaceFile:
        return await self._run_scoped(
            self._write_file(
                content,
                filename,
                path=path,
                mime_type=mime_type,
                overwrite=overwrite,
                metadata=metadata,
                scanned_checksums=scanned_checksums,
                rename_on_conflict=rename_on_conflict,
                replace_internal_only=replace_internal_only,
            ),
            writes="create",
        )

    async def _write_file(
        self,
        content: bytes,
        filename: str,
        path: Optional[str] = None,
        mime_type: Optional[str] = None,
        overwrite: bool = False,
        metadata: Optional[dict] = None,
        scanned_checksums: Collection[str] = (),
        rename_on_conflict: bool = False,
        replace_internal_only: bool = False,
    ) -> WorkspaceFile:
        """
        Write file to workspace.

        When session_id is set, files are written to /sessions/{session_id}/...
        by default. Use explicit /sessions/... paths for cross-session access.

        Args:
            content: File content as bytes
            filename: Filename for the file
            path: Virtual path (defaults to "/{filename}", session-scoped if session_id set)
            mime_type: MIME type (auto-detected if not provided)
            overwrite: Whether to overwrite existing file at path
            metadata: Optional metadata dict (e.g., origin tracking). A
                ``purpose`` of ``tool-output`` or ``working-file`` marks the
                file as Otto's own; see ``is_internal_workspace_file``.
            scanned_checksums: SHA-256s of bytes the server has already
                scanned clean; content hashing to one of them is not scanned
                again. Never pass hashes a client supplied.
            rename_on_conflict: When the path is taken, store beside it as
                ``name (n).ext`` instead of failing or replacing the file.
            replace_internal_only: With ``overwrite``, replace only one of
                Otto's own working files. A file of the user's at the path,
                including one saved there while this write runs, is refused
                with :class:`WorkspaceFileExistsError`.

        Returns:
            Created WorkspaceFile instance

        Raises:
            ValueError: If file exceeds size limit, exceeds the user's
                tier-based storage quota, or path already exists.
            VirusDetectedError: If the virus scanner flagged the content as
                malicious. Callers that want a generic failure should still
                catch ``Exception``, but a specific handler lets you log this
                as a security event rather than a generic write failure.
            VirusScanError: If the virus scanner is unreachable or otherwise
                fails. Distinct from ``VirusDetectedError`` — typically maps
                to a 5xx response (infrastructure issue, retry-able).
        """
        # Enforce file size limit
        max_file_size = Config().max_file_size_mb * 1024 * 1024
        if len(content) > max_file_size:
            raise ValueError(
                f"File too large: {len(content)} bytes exceeds "
                f"{Config().max_file_size_mb}MB limit"
            )

        # Determine path with session scoping (needed before quota check for overwrites)
        if path is None:
            path = f"/{filename}"
        elif not path.startswith("/"):
            path = f"/{path}"

        # Resolve path with session prefix
        path = self._resolve_path(path)
        self._authorize_path(path, write=True)
        requested_path = path
        if rename_on_conflict:
            path = await self._free_path(requested_path)
            if path != requested_path:
                filename = posixpath.basename(path)
        require_storable_file_attributes(filename, path, mime_type)
        is_internal = is_internal_workspace_file(
            name=filename, path=path, metadata=metadata
        )

        # Both refusals come before virus scanning, so a cheap check isn't
        # blocked by a potentially slow or unavailable scanner. The quota one
        # is early only: the row's own transaction holds it against concurrent
        # writes. An overwrite does not count the file it replaces. The file
        # at the path is read beside the quota; a failed read is raised in the
        # order the reads ran when the path was read after the quota.
        db = workspace_db()
        storage_limit, current_usage, existing = await asyncio.gather(
            get_workspace_storage_limit_bytes(self.user_id, self.organization_id),
            db.get_workspace_total_size(self.workspace_id, all_scopes=True),
            # A renamed write replaces nothing, even a file that took its free
            # name since.
            (
                _no_file()
                if rename_on_conflict
                else db.get_workspace_file_by_path(
                    self.workspace_id, path, **self._scope_kwargs()
                )
            ),
            return_exceptions=True,
        )
        if isinstance(storage_limit, BaseException):
            raise storage_limit
        if isinstance(current_usage, BaseException):
            raise current_usage
        if isinstance(existing, BaseException):
            raise existing
        if existing is not None and not overwrite:
            raise ValueError(f"File already exists at path: {path}")
        if existing is not None and replace_internal_only and not existing.is_internal:
            raise WorkspaceFileExistsError(f"File already exists at path: {path}")
        if existing is not None:
            current_usage = max(0, current_usage - existing.size_bytes)

        projected_usage = current_usage + len(content)
        if storage_limit > 0 and projected_usage > storage_limit:
            raise storage_limit_exceeded(current_usage, storage_limit)

        # Scan here — callers must NOT duplicate this scan.
        # WorkspaceManager owns virus scanning for all persisted files.
        checksum = compute_file_checksum(content)
        if checksum not in scanned_checksums:
            await scan_content_safe(content, filename=filename)

        # Auto-detect MIME type if not provided
        if mime_type is None:
            mime_type, _ = mimetypes.guess_type(filename)
            mime_type = mime_type or "application/octet-stream"

        # Generate unique file ID for storage
        file_id = str(uuid.uuid4())

        # Store file in storage backend
        storage = await get_workspace_storage()
        storage_path = await storage.store(
            workspace_id=self.workspace_id,
            file_id=file_id,
            filename=filename,
            content=content,
        )

        # Whether a record call of this write is in flight: sent, and not yet
        # answered. A cancel then can't know whether the record lands.
        record_in_flight = False

        # Create database record - handle race condition where another request
        # created a file at the same path between our check and create
        async def _persist_db_record(
            path: str,
            name: str,
            replacing: WorkspaceFile | None,
            retries: int = 2 if overwrite or rename_on_conflict else 0,
        ) -> tuple[WorkspaceFile, WorkspaceFile | None]:
            """Create DB record at ``path`` in place of ``replacing``. On
            conflict, retry at the next free name when renaming, else against
            the file then at the path if overwrite=True. Returns the record
            and the file it replaced."""
            nonlocal record_in_flight
            try:
                async with self._checked_where_it_writes(db):
                    record_in_flight = True
                    file = await db.create_workspace_file(
                        workspace_id=self.workspace_id,
                        file_id=file_id,
                        name=name,
                        path=path,
                        storage_path=storage_path,
                        mime_type=mime_type,
                        size_bytes=len(content),
                        checksum=checksum,
                        metadata=metadata,
                        organization_id=self.organization_id,
                        team_id=self.team_id,
                        session_id=self.session_id,
                        execution_id=self.execution_id,
                        user_global_config=self.user_global_config,
                        is_internal=is_internal,
                        storage_limit_bytes=storage_limit,
                        replacing_file_id=replacing.id if replacing else None,
                    )
            except UniqueViolationError:
                # Answered: this row was not written.
                record_in_flight = False
                if retries > 0 and rename_on_conflict:
                    # Another write took the free name after we looked.
                    free = await self._free_path(requested_path)
                    require_storable_file_attributes(
                        posixpath.basename(free), free, mime_type
                    )
                    return await _persist_db_record(
                        free, posixpath.basename(free), None, retries - 1
                    )
                if retries > 0:
                    current = await db.get_workspace_file_by_path(
                        self.workspace_id, path, **self._scope_kwargs()
                    )
                    # The insert retires only the file it is handed, so a file
                    # saved here since the first look is checked like that one.
                    if (
                        replace_internal_only
                        and current is not None
                        and not current.is_internal
                    ):
                        raise WorkspaceFileExistsError(
                            f"File already exists at path: {path}"
                        ) from None
                    return await _persist_db_record(path, name, current, retries - 1)
                if overwrite:
                    raise ValueError(
                        f"Unable to overwrite file at path: {path} "
                        f"(concurrent write conflict)"
                    ) from None
                raise ValueError(f"File already exists at path: {path}")
            return file, replacing

        replaced_storage_path: str | None = None
        replaced_file_id: str | None = None
        replaced: WorkspaceFile | None = None
        try:
            if skill_owner_folder(path) is not None:
                write = WorkspaceSkillWrite(
                    workspace_id=self.workspace_id,
                    **self._scope_kwargs(),
                    session_id=self.session_id,
                    execution_id=self.execution_id,
                    file_id=file_id,
                    name=filename,
                    path=path,
                    storage_path=storage_path,
                    mime_type=mime_type,
                    size_bytes=len(content),
                    overwrite=overwrite,
                    checksum=checksum,
                    metadata=metadata,
                    storage_limit_bytes=storage_limit,
                )
                skill_rows = workspace_skill_db()
                async with self._checked_where_it_writes(skill_rows):
                    record_in_flight = True
                    publication = await skill_rows.publish_workspace_skill_file(write)
                refusal = publication_refusal(publication, write)
                if refusal is not None:
                    raise refusal
                assert publication.file is not None
                file = publication.file
                replaced_storage_path = publication.replaced_storage_path
                replaced_file_id = publication.replaced_file_id
            else:
                file, replaced = await _persist_db_record(path, filename, existing)
                if replaced is not None:
                    replaced_storage_path = replaced.storage_path
                    replaced_file_id = replaced.id
        except asyncio.CancelledError:
            if not record_in_flight:
                # No record call of this write can still land: delete the blob,
                # shielded from a second cancel.
                await asyncio.shield(
                    self._discard_unwritten(storage, file_id, [storage_path])
                )
                raise
            # Stopped while its record was on its way, as when its guard stops
            # it: the database manager may still commit the record after this,
            # so the blob stays rather than be deleted under a row that names
            # it. At worst it is left with no row.
            logger.warning(
                "Workspace write %s stopped while its record may still land; "
                "keeping its blob",
                file_id,
            )
            raise
        except Exception:
            # A failure the record's call answered: delete the blob unless the
            # record landed anyway (`_discard_unwritten`). Shielded so a
            # cancel can't interrupt the cleanup itself.
            await asyncio.shield(
                self._discard_unwritten(storage, file_id, [storage_path])
            )
            raise

        if replaced is not None and not await self._was_retired(replaced.id):
            replaced_storage_path = replaced_file_id = None

        if replaced_storage_path and replaced_storage_path != storage_path:
            try:
                await storage.delete(replaced_storage_path)
            except Exception:
                logger.warning("Failed to clean up replaced blob", exc_info=True)

        if replaced_file_id and replaced_file_id != file.id:
            file = file.model_copy(update={"replaced_file_id": replaced_file_id})
            try:
                from backend.api.features.workspace.embeddings import (
                    delete_workspace_file_embedding,
                )

                await delete_workspace_file_embedding(
                    file_id=replaced_file_id, user_id=self.user_id
                )
            except Exception:
                logger.warning("Failed to clean up replaced embedding", exc_info=True)

        logger.info(
            f"Wrote file {file.id} ({file.name}) to workspace {self.workspace_id} "
            f"at path {file.path}, size={len(content)} bytes"
        )

        return file

    async def _free_path(self, path: str) -> str:
        """``path`` if no live file holds it, else the next ``name (n).ext``
        beside it."""
        db = workspace_db()
        if (
            await db.get_workspace_file_by_path(
                self.workspace_id, path, **self._scope_kwargs()
            )
            is None
        ):
            return path
        stem, ext = posixpath.splitext(path)
        prefix = f"{stem} ("
        numbered = re.compile(re.escape(prefix) + r"(\d+)\)" + re.escape(ext))
        taken = [
            int(match.group(1))
            for file in await db.list_workspace_files(
                self.workspace_id, path_prefix=prefix, **self._scope_kwargs()
            )
            if (match := numbered.fullmatch(file.path))
        ]
        return f"{prefix}{max(taken, default=0) + 1}){ext}"

    async def _was_retired(self, file_id: str) -> bool:
        """Whether the replaced file is gone: one renamed away before the
        insert is still live, and keeps its blob. Unknown counts as live."""
        try:
            live = await workspace_db().get_workspace_file(
                file_id, self.workspace_id, **self._scope_kwargs()
            )
        except Exception:
            logger.warning("Failed to check the replaced file", exc_info=True)
            return False
        return live is None

    async def write_skill_package(
        self,
        root: SkillPackageFile,
        files: Sequence[SkillPackageFile],
        removed_paths: Collection[str],
        scanned_checksums: Collection[str] = (),
        *,
        config: Config | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> WorkspaceFile:
        return await self._run_scoped(
            self._write_skill_package(
                root,
                files,
                removed_paths,
                scanned_checksums,
                config=config,
                on_change=on_change,
            ),
            writes="create",
        )

    async def _write_skill_package(
        self,
        root: SkillPackageFile,
        files: Sequence[SkillPackageFile],
        removed_paths: Collection[str],
        scanned_checksums: Collection[str] = (),
        *,
        config: Config | None = None,
        on_change: Callable[[], None] | None = None,
    ) -> WorkspaceFile:
        """Write a skill package as one change: ``root`` is its SKILL.md,
        ``files`` the other files that changed, and ``removed_paths`` the
        files it no longer has.

        Every blob is checked, scanned and stored before one transaction
        swaps the rows, so a failure anywhere leaves the previous package
        exactly as it was, rather than new files beside an old SKILL.md.

        ``on_change`` marks a confirmed or uncertain publication, including a
        lost reply. Staging failures and explicit refusals leave live rows alone.
        """
        package = [
            item.model_copy(update={"path": self._resolve_path(item.path)})
            for item in [root, *files]
        ]
        removed = [self._resolve_path(path) for path in removed_paths]
        for path in [*(item.path for item in package), *removed]:
            self._authorize_path(path, write=True)
        for item in package:
            require_storable_file_attributes(
                posixpath.basename(item.path), item.path, item.mime_type
            )
        config = config if config is not None else Config()
        storage_limit = await self._require_package_room(
            package, removed, config.max_file_size_mb
        )
        for item in package:
            if compute_file_checksum(item.content) not in scanned_checksums:
                await scan_content_safe(
                    item.content, filename=posixpath.basename(item.path)
                )
        storage = await get_workspace_storage(config=config)
        stored: list[WorkspaceSkillFile] = []
        try:
            for item in package:
                stored.append(await self._store_package_blob(storage, item))
            write = WorkspaceSkillWrite(
                workspace_id=self.workspace_id,
                **self._scope_kwargs(),
                session_id=self.session_id,
                execution_id=self.execution_id,
                overwrite=True,
                files=stored[1:],
                removed_paths=removed,
                storage_limit_bytes=storage_limit,
                **stored[0].model_dump(),
            )
            publication: WorkspaceSkillPublication | None = None
            try:
                skill_rows = workspace_skill_db()
                async with self._checked_where_it_writes(skill_rows):
                    publication = await skill_rows.publish_workspace_skill_file(write)
            finally:
                if on_change is not None and (
                    publication is None or publication.status == "stored"
                ):
                    on_change()
        except BaseException:
            # Cancellation included: a save stopped part-way must not leave
            # blobs no row points at. Shielded so a second cancel cannot
            # interrupt the cleanup itself.
            await asyncio.shield(self._discard_unpublished(storage, stored))
            raise
        assert publication is not None
        refusal = publication_refusal(publication, write)
        if refusal is not None:
            await asyncio.shield(self._discard_unpublished(storage, stored))
            raise refusal
        assert publication.file is not None
        await self._retire_replaced(storage, publication)
        logger.info(
            f"Wrote skill package {publication.file.path} ({len(stored)} files, "
            f"{len(removed)} removed) to workspace {self.workspace_id}"
        )
        # Package files are the skills registry's, not the user's to find.
        for blob in stored:
            if not is_internal_workspace_file(
                name=blob.name, path=blob.path, metadata=blob.metadata
            ):
                self._schedule_embedding(blob.file_id, blob.name, blob.path)
        return publication.file

    async def _discard_unpublished(
        self, storage: WorkspaceStorageBackend, stored: list[WorkspaceSkillFile]
    ) -> None:
        """Delete blobs a failed package write staged (`_discard_unwritten`),
        keyed by its root row."""
        if stored:
            await self._discard_unwritten(
                storage, stored[0].file_id, [blob.storage_path for blob in stored]
            )

    async def _discard_unwritten(
        self,
        storage: WorkspaceStorageBackend,
        file_id: str,
        storage_paths: Sequence[str],
    ) -> None:
        """Delete the blobs a failed write stored for row *file_id*. A write
        whose reply was lost may have committed anyway: its row then exists
        and every blob it names must stay. (A write cancelled while its
        record was on its way never comes here: it keeps its blob.)"""
        try:
            if await workspace_db().get_workspace_file(
                file_id, self.workspace_id, **self._scope_kwargs()
            ):
                return
        except Exception:
            logger.warning(
                "Could not tell whether a workspace write was stored; "
                "keeping its blobs",
                exc_info=True,
            )
            return
        for storage_path in storage_paths:
            try:
                await storage.delete(storage_path)
            except Exception:
                logger.warning("Failed to clean up an unwritten workspace blob")

    async def _require_package_room(
        self, package: list[SkillPackageFile], removed: list[str], max_file_size_mb: int
    ) -> int:
        """Refuse a package that cannot fit before its blobs are scanned and
        stored, and return the quota its publication enforces."""
        max_file_size = max_file_size_mb * 1024 * 1024
        for item in package:
            if len(item.content) > max_file_size:
                raise ValueError(
                    f"File too large: {len(item.content)} bytes exceeds "
                    f"{max_file_size_mb}MB limit"
                )
        db = workspace_db()
        storage_limit, current_usage = await asyncio.gather(
            get_workspace_storage_limit_bytes(self.user_id, self.organization_id),
            db.get_workspace_total_size(self.workspace_id, all_scopes=True),
        )
        for path in {item.path for item in package} | set(removed):
            existing = await db.get_workspace_file_by_path(
                self.workspace_id, path, **self._scope_kwargs()
            )
            if existing is not None:
                current_usage -= existing.size_bytes
        current_usage = max(0, current_usage)
        projected = current_usage + sum(len(item.content) for item in package)
        if storage_limit > 0 and projected > storage_limit:
            raise storage_limit_exceeded(current_usage, storage_limit)
        return storage_limit

    async def _store_package_blob(
        self, storage: WorkspaceStorageBackend, item: SkillPackageFile
    ) -> WorkspaceSkillFile:
        file_id = str(uuid.uuid4())
        name = posixpath.basename(item.path)
        mime_type = item.mime_type or (
            mimetypes.guess_type(name)[0] or "application/octet-stream"
        )
        storage_path = await storage.store(
            workspace_id=self.workspace_id,
            file_id=file_id,
            filename=name,
            content=item.content,
        )
        return WorkspaceSkillFile(
            file_id=file_id,
            name=name,
            path=item.path,
            storage_path=storage_path,
            mime_type=mime_type,
            size_bytes=len(item.content),
            checksum=compute_file_checksum(item.content),
            metadata=item.metadata,
        )

    async def _retire_replaced(
        self, storage: WorkspaceStorageBackend, publication: WorkspaceSkillPublication
    ) -> None:
        """Best-effort cleanup once the new package is live: the blobs and
        search entries of every row it replaced."""
        retired = [(f.file_id, f.storage_path) for f in publication.retired_files]
        if publication.replaced_file_id and publication.replaced_storage_path:
            retired.append(
                (publication.replaced_file_id, publication.replaced_storage_path)
            )
        for file_id, storage_path in retired:
            try:
                await storage.delete(storage_path)
            except Exception:
                logger.warning("Failed to clean up replaced skill blob", exc_info=True)
            try:
                from backend.api.features.workspace.embeddings import (
                    delete_workspace_file_embedding,
                )

                await delete_workspace_file_embedding(
                    file_id=file_id, user_id=self.user_id
                )
            except Exception:
                logger.warning(
                    "Failed to clean up replaced skill embedding", exc_info=True
                )

    def _schedule_embedding(self, file_id: str, name: str, path: str) -> None:
        """Workspace indexing stays disabled until the index carries tenant scope."""

    async def list_folders(
        self, include_internal: bool = True
    ) -> list["WorkspaceFolder"]:
        """The folder tree; empty for a scope without the owner's files, whose
        folders these are. ``include_internal`` decides whether each folder's
        ``file_count`` counts Otto's working files; see :meth:`list_files`."""
        if self.scope is not None and not self.scope.reads_user_files:
            return []
        return await self._run_scoped(
            workspace_folder_db().list_workspace_folders(
                self.workspace_id,
                organization_id=self.organization_id,
                team_id=self.team_id,
                include_internal=include_internal,
            )
        )

    async def list_files(
        self,
        path: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
        include_all_sessions: bool = False,
        name_contains: Optional[str] = None,
        path_not_starts_with: Optional[str] = None,
        metadata_equals: Optional[dict] = None,
        metadata_not_equals: Optional[dict] = None,
        folder_id: Optional[str] = None,
        folder_ids: Optional[list[str]] = None,
        root_only: bool = False,
        allowed_path_prefixes: Optional[list[str]] = None,
        include_user_files: bool = False,
        include_internal: bool = True,
        created_after: Optional[datetime] = None,
        created_before: Optional[datetime] = None,
        with_team_ids: Optional[list[str]] = None,
        file_ids: Optional[list[str]] = None,
    ) -> list[WorkspaceFile]:
        """
        List files in workspace.

        When session_id is set and include_all_sessions is False (default),
        only files in the current session's folder are listed.

        Args:
            path: Optional path prefix to filter (e.g., "/documents/")
            limit: Maximum number of files to return
            offset: Number of files to skip
            include_all_sessions: If True, list files from all sessions.
                                  If False (default), only list current session's files.
            name_contains: Case-insensitive substring filter on the file name.
            path_not_starts_with: Optional path prefix to exclude from results.
                Generic path filter; origin-based filtering for the Artifacts
                page is handled separately via ``metadata_equals`` /
                ``metadata_not_equals``.
            metadata_equals: Match files whose ``metadata`` equals this object
                exactly (Artifacts "Uploaded" filter).
            metadata_not_equals: Match files whose ``metadata`` does not equal
                this object (Artifacts "Generated" filter).
            folder_id: If set, only return files in this folder.
            folder_ids: If set, only return files in any of these folders.
            root_only: If True, only return root-level files (folderId IS NULL).
                Every folder filter is a workspace-wide axis, so any of them
                lifts the current-session default the way
                ``include_all_sessions`` does; an expert's scope still confines
                the result.
            allowed_path_prefixes: Only list files under these prefixes. When
                the manager carries a scope the prefixes are intersected with
                it (see :meth:`_allowed_prefixes`).
            include_user_files: Also list the owner's own files. A scoped
                manager takes this from its scope instead
                (see :meth:`_include_user_files`).
            include_internal: Whether to list Otto's own working files. Lists
                the user sees pass ``False``.
            created_after: Only files written at or after this instant.
            created_before: Only files written before this instant. Both
                apply in the query, ahead of ``limit``.
            with_team_ids: At an organization's home, also list the user's
                files in these teams, which the caller has checked they are
                active in.
            file_ids: Only these files, ahead of ``limit``.

        Returns:
            List of WorkspaceFile instances
        """
        return await self._run_scoped(
            self._list_files(
                path=path,
                limit=limit,
                offset=offset,
                include_all_sessions=include_all_sessions,
                folder_ids=folder_ids,
                allowed_path_prefixes=allowed_path_prefixes,
                include_user_files=include_user_files,
                name_contains=name_contains,
                path_not_starts_with=path_not_starts_with,
                metadata_equals=metadata_equals,
                metadata_not_equals=metadata_not_equals,
                folder_id=folder_id,
                root_only=root_only,
                include_internal=include_internal,
                created_after=created_after,
                created_before=created_before,
                with_team_ids=with_team_ids,
                file_ids=file_ids,
            )
        )

    async def _list_files(
        self,
        path: Optional[str] = None,
        limit: Optional[int] = None,
        offset: int = 0,
        include_all_sessions: bool = False,
        folder_ids: Optional[list[str]] = None,
        allowed_path_prefixes: Optional[list[str]] = None,
        include_user_files: bool = False,
        name_contains: Optional[str] = None,
        path_not_starts_with: Optional[str] = None,
        metadata_equals: Optional[dict] = None,
        metadata_not_equals: Optional[dict] = None,
        folder_id: Optional[str] = None,
        root_only: bool = False,
        include_internal: bool = True,
        created_after: Optional[datetime] = None,
        created_before: Optional[datetime] = None,
        with_team_ids: Optional[list[str]] = None,
        file_ids: Optional[list[str]] = None,
    ) -> list[WorkspaceFile]:
        effective_path = self._get_effective_path(
            path,
            include_all_sessions
            or folder_id is not None
            or folder_ids is not None
            or root_only,
        )
        db = workspace_db()

        return await db.list_workspace_files(
            workspace_id=self.workspace_id,
            path_prefix=effective_path,
            path_not_starts_with=path_not_starts_with,
            limit=limit,
            offset=offset,
            name_contains=name_contains,
            metadata_equals=metadata_equals,
            metadata_not_equals=metadata_not_equals,
            folder_id=folder_id,
            folder_ids=folder_ids,
            root_only=root_only,
            **self._scope_kwargs(),
            allowed_path_prefixes=self._allowed_prefixes(allowed_path_prefixes),
            include_user_files=self._include_user_files(include_user_files),
            include_internal=include_internal,
            created_after=created_after,
            created_before=created_before,
            with_team_ids=with_team_ids,
            file_ids=file_ids,
        )

    async def delete_file(self, file_id: str) -> bool:
        """
        Delete a file (soft-delete).

        Args:
            file_id: The file's ID

        Returns:
            True if deleted, False if not found
        """
        return await self._run_scoped(self._delete_file(file_id), writes="create")

    async def _delete_file(self, file_id: str) -> bool:
        db = workspace_db()
        file = await db.get_workspace_file(
            file_id,
            self.workspace_id,
            **self._scope_kwargs(),
        )
        if file is None:
            return False
        self._authorize_file(file, write=True)

        # The record first, checked where it writes: a refused delete leaves
        # the file whole, never a row whose blob is gone. The blob goes after
        # it, best effort.
        async with self._checked_where_it_writes(db):
            result = await db.soft_delete_workspace_file(
                file_id,
                self.workspace_id,
                **self._scope_kwargs(),
            )
        if result is not None:
            storage = await get_workspace_storage()
            try:
                await storage.delete(file.storage_path)
            except Exception as e:
                logger.warning(f"Failed to delete file from storage: {e}")

        # Best-effort cleanup of the search index so deleted files don't
        # keep showing up in /search/global hits.
        if result is not None:
            try:
                from backend.api.features.workspace.embeddings import (
                    delete_workspace_file_embedding,
                )

                await delete_workspace_file_embedding(
                    file_id=file_id, user_id=self.user_id
                )
            except Exception as e:
                logger.warning(f"Failed to delete file embedding for {file_id}: {e}")

        return result is not None

    async def get_download_url(self, file_id: str, expires_in: int = 3600) -> str:
        """
        Get download URL for a file.

        Args:
            file_id: The file's ID
            expires_in: URL expiration in seconds (default 1 hour)

        Returns:
            Download URL (signed URL for GCS, API endpoint for local)

        Raises:
            FileNotFoundError: If file doesn't exist
        """
        return await self._run_scoped(
            self._get_download_url(file_id, expires_in=expires_in)
        )

    async def _get_download_url(self, file_id: str, expires_in: int = 3600) -> str:
        db = workspace_db()
        file = await db.get_workspace_file(
            file_id,
            self.workspace_id,
            **self._scope_kwargs(),
        )
        if file is None:
            raise FileNotFoundError(f"File not found: {file_id}")
        self._authorize_file(file)

        storage = await get_workspace_storage()
        return await storage.get_download_url(file.storage_path, expires_in)

    async def get_file_info(self, file_id: str) -> Optional[WorkspaceFile]:
        """
        Get file metadata.

        Args:
            file_id: The file's ID

        Returns:
            WorkspaceFile instance, or None when no such file exists.

        Raises:
            WorkspaceAccessDeniedError: the file exists but lies outside this
                manager's scope. Deliberately not folded into ``None`` so an
                expert sees "access denied" rather than "not found" for a
                file it cannot reach; every caller either surfaces it as such
                or treats it like any other failure to read the file.
        """
        return await self._run_scoped(self._get_file_info(file_id))

    async def _get_file_info(self, file_id: str) -> Optional[WorkspaceFile]:
        db = workspace_db()
        file = await db.get_workspace_file(
            file_id,
            self.workspace_id,
            **self._scope_kwargs(),
        )
        if file is None:
            return None
        self._authorize_file(file)
        return file

    async def get_file_info_by_path(self, path: str) -> Optional[WorkspaceFile]:
        """
        Get file metadata by path.

        When session_id is set, paths are resolved relative to the session folder
        unless they explicitly reference /sessions/...

        Args:
            path: Virtual path

        Returns:
            WorkspaceFile instance or None
        """
        return await self._run_scoped(self._get_file_info_by_path(path))

    async def _get_file_info_by_path(self, path: str) -> Optional[WorkspaceFile]:
        db = workspace_db()
        resolved_path = self._resolve_path(path)
        self._authorize_path(resolved_path)
        return await db.get_workspace_file_by_path(
            self.workspace_id,
            resolved_path,
            **self._scope_kwargs(),
        )

    async def get_file_count(
        self,
        path: Optional[str] = None,
        include_all_sessions: bool = False,
        folder_id: Optional[str] = None,
        folder_ids: Optional[list[str]] = None,
        root_only: bool = False,
        allowed_path_prefixes: Optional[list[str]] = None,
        include_user_files: bool = False,
        include_internal: bool = True,
    ) -> int:
        """
        Get number of files in workspace.

        When session_id is set and include_all_sessions is False (default),
        only counts files in the current session's folder.

        Args:
            path: Optional path prefix to filter (e.g., "/documents/")
            include_all_sessions: If True, count all files in workspace.
                                  If False (default), only count current session's files.
            folder_id: See :meth:`list_files`.
            folder_ids: See :meth:`list_files`.
            root_only: See :meth:`list_files`.
            include_internal: See :meth:`list_files`.

        Returns:
            Number of files
        """
        return await self._run_scoped(
            self._get_file_count(
                path=path,
                include_all_sessions=include_all_sessions,
                folder_id=folder_id,
                root_only=root_only,
                folder_ids=folder_ids,
                allowed_path_prefixes=allowed_path_prefixes,
                include_user_files=include_user_files,
                include_internal=include_internal,
            )
        )

    async def _get_file_count(
        self,
        path: Optional[str] = None,
        include_all_sessions: bool = False,
        folder_id: Optional[str] = None,
        root_only: bool = False,
        folder_ids: Optional[list[str]] = None,
        allowed_path_prefixes: Optional[list[str]] = None,
        include_user_files: bool = False,
        include_internal: bool = True,
    ) -> int:
        effective_path = self._get_effective_path(
            path,
            include_all_sessions
            or folder_id is not None
            or folder_ids is not None
            or root_only,
        )
        db = workspace_db()

        return await db.count_workspace_files(
            self.workspace_id,
            path_prefix=effective_path,
            **self._scope_kwargs(),
            folder_id=folder_id,
            folder_ids=folder_ids,
            root_only=root_only,
            allowed_path_prefixes=self._allowed_prefixes(allowed_path_prefixes),
            include_user_files=self._include_user_files(include_user_files),
            include_internal=include_internal,
        )


async def _no_file() -> WorkspaceFile | None:
    return None
