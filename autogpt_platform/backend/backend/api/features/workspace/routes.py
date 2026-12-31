"""
Workspace API routes for managing user file storage.
"""

import asyncio
import logging
import re
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal
from urllib.parse import quote

import aiohttp
import fastapi
from autogpt_libs.auth.dependencies import get_request_context, requires_user
from autogpt_libs.auth.models import RequestContext
from fastapi import Depends, Query, UploadFile
from fastapi.responses import Response, StreamingResponse
from prisma.errors import UniqueViolationError
from pydantic import BaseModel, Field, field_validator

from backend.api.features.workspace.preview import build_preview_response
from backend.api.features.workspace.service import store_workspace_upload
from backend.api.org_rollout import require_personal_scope_without_collaboration
from backend.api.utils.address_text import AddressText
from backend.copilot.db import ChatSessionSource, get_chat_session_sources
from backend.copilot.tools.skills import (
    invalidate_skills_index_for_path,
    is_shared_file_path,
)
from backend.data import workspace as workspace_db
from backend.data.db_accessors import LiveResourceAccessRevoked, credit_db
from backend.data.entitlement import (
    enforce_payment_paywall,
    enforce_payment_paywall_to_read,
)
from backend.data.entitlement_limits import get_workspace_storage_limit_bytes
from backend.data.scoped_writes import checked_writes
from backend.data.skill_capacity import SkillLimitError
from backend.data.tenancy import get_user_team_ids
from backend.data.workspace import (
    WorkspaceFile,
    count_workspace_files,
    get_or_create_workspace,
    get_workspace,
    get_workspace_file_scopes,
    rename_workspace_file,
)
from backend.data.workspace_scope import (
    resolve_expert_workspace_scope,
    session_path_prefix,
)
from backend.util.exceptions import NotAuthorizedError
from backend.util.text_limits import UNSAVEABLE_CHARACTER
from backend.util.workspace import WorkspaceManager
from backend.util.workspace_storage import (
    WorkspaceStorageBackend,
    get_workspace_storage,
)


def _sanitize_filename_for_header(
    filename: str, disposition: str = "attachment"
) -> str:
    """
    Sanitize filename for Content-Disposition header to prevent header injection.

    Removes/replaces characters that could break the header or inject new headers.
    Uses RFC5987 encoding for non-ASCII characters.
    """
    # Remove CR, LF, and null bytes (header injection prevention)
    cleaned = re.sub(r"[\r\n\x00]", "", filename)
    # For non-ASCII, use RFC5987 filename* parameter
    # Check if filename has non-ASCII characters
    try:
        cleaned.encode("ascii")
    except UnicodeEncodeError:
        # Use RFC5987 encoding for UTF-8 filenames. Encode the raw name, not
        # the quoted-string escaped one, so `"` arrives as %22 (not %5C%22).
        encoded = quote(cleaned, safe="")
        return f"{disposition}; filename*=UTF-8''{encoded}"
    # Quoted-string: escape backslash before quote. Otherwise `\"` in the
    # name becomes `\\"`, the quote closes the string, and the rest of the
    # name is parsed as extra parameters (e.g. an injected filename*).
    escaped = cleaned.replace("\\", "\\\\").replace('"', '\\"')
    return f'{disposition}; filename="{escaped}"'


logger = logging.getLogger(__name__)

# The shared library is changed only through ``/api/skills/_shared``: that is
# where a file a skill still lists is refused, so a skill never loses it.
_SHARED_FILE_DETAIL = (
    "This is a shared skill file; change it through /api/skills/_shared/{path}"
)

router = fastapi.APIRouter(
    dependencies=[fastapi.Security(requires_user)],
)


def _create_streaming_response(
    content: AsyncIterator[bytes], file: WorkspaceFile, *, inline: bool = False
) -> StreamingResponse:
    """Create a streaming response for file content.

    Sent chunked, without Content-Length: the size on the file record is not
    measured from the stored bytes, and a wrong one would break the download.
    """
    disposition = _sanitize_filename_for_header(
        file.name, disposition="inline" if inline else "attachment"
    )
    headers = {
        "Content-Disposition": disposition,
        "Content-Security-Policy": "sandbox",
        "X-Content-Type-Options": "nosniff",
    }
    if file.mime_type:
        # Set Content-Type explicitly so Starlette does not append
        # `; charset=utf-8` to text/* downloads whose encoding is unknown.
        headers["Content-Type"] = file.mime_type
    return StreamingResponse(
        content=content,
        media_type=file.mime_type,
        headers=headers,
    )


_STORAGE_READ_ATTEMPTS = 2


async def _stream_file_content(
    storage: WorkspaceStorageBackend, file: WorkspaceFile
) -> AsyncIterator[bytes]:
    """Stream a file's bytes, retrying the first read once on a transient error.

    The first chunk is read here, while the status can still change. Content
    missing from storage is a 404, not a server error. A first read that keeps
    failing (a timeout, a 5xx from the bucket) is a 502, logged with its
    traceback so it reaches Sentry; a failure after it ends the response early.
    """
    attempt = 1
    while True:
        chunks = storage.retrieve_stream(file.storage_path)
        try:
            first_chunk = await anext(chunks, b"")
            return _prepend(first_chunk, chunks)
        except FileNotFoundError:
            logger.warning(
                f"File {file.id} has a record but no content in storage "
                f"(storagePath={file.storage_path})"
            )
            raise fastapi.HTTPException(status_code=404, detail="File not found")
        except (aiohttp.ClientError, OSError) as e:
            if attempt < _STORAGE_READ_ATTEMPTS:
                logger.warning(
                    f"Retrying read of file {file.id} after {type(e).__name__}"
                )
                attempt += 1
                continue
            logger.error(
                f"Failed to read file {file.id} from storage after {attempt} "
                f"attempts (storagePath={file.storage_path}): {type(e).__name__}",
                exc_info=True,
            )
            raise fastapi.HTTPException(
                status_code=502,
                detail="File storage is temporarily unavailable, please retry",
            ) from e


async def create_file_download_response(
    file: WorkspaceFile, *, inline: bool = False
) -> Response:
    """
    Create a download response for a workspace file.

    GCS files redirect to a signed URL when the credentials can sign one;
    otherwise (local storage, or GCS without a signing key) the content is
    streamed through the API.
    """
    storage = await get_workspace_storage()

    if not file.storage_path.startswith("local://"):
        try:
            url = await storage.get_download_url(file.storage_path, expires_in=300)
        except Exception as e:
            logger.warning(
                f"Could not sign a download URL for file {file.id}, "
                f"streaming it instead: {e!r}"
            )
            url = None
        # An /api/ path means the backend cannot sign URLs, so stream instead.
        if url and not url.startswith("/api/"):
            return fastapi.responses.RedirectResponse(url=url, status_code=302)

    content = await _stream_file_content(storage, file)
    return _create_streaming_response(content, file, inline=inline)


async def _prepend(first: bytes, rest: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    yield first
    async for chunk in rest:
        yield chunk


class WorkspaceFileUploadResponse(BaseModel):
    file_id: str
    name: str
    path: str
    mime_type: str
    size_bytes: int


class DeleteFileResponse(BaseModel):
    deleted: bool


class StorageUsageResponse(BaseModel):
    used_bytes: int
    limit_bytes: int
    used_percent: float
    file_count: int
    # The part of used_bytes held by files the user's lists leave out: the
    # skill packages hired experts read, and Otto's working files.
    internal_bytes: int = 0


class WorkspaceFileItem(BaseModel):
    id: str
    name: str
    path: str
    mime_type: str
    size_bytes: int
    folder_id: str | None = None
    metadata: dict = Field(default_factory=dict)
    origin: Literal["uploaded", "generated"]
    created_at: str
    organization_id: str | None = None
    team_id: str | None = None
    # Hired expert whose conversation the file lives in; None for personal
    # Otto chats, Builder output and uploads outside a chat.
    expert_id: str | None = None
    # The chat the file was made in, with its title, so identical-looking rows
    # can be told apart and linked back to their conversation. None for files
    # outside a chat (uploads, Builder output), and for a chat the chat page
    # would not open here: deleted, archived, someone else's, in another
    # organization, or any chat when the organization could not be resolved.
    session_id: str | None = None
    session_title: str | None = None
    # A skill package file or one of Otto's working files; only listed when
    # the caller asks for them with ``include_internal``.
    is_internal: bool = False


class ListFilesResponse(BaseModel):
    files: list[WorkspaceFileItem]
    offset: int = 0
    has_more: bool = False


class RenameFileRequest(BaseModel):
    name: str = Field(min_length=1, max_length=255)

    @field_validator("name")
    @classmethod
    def _plain_file_name(cls, value: str) -> str:
        name = value.strip()
        if "\x00" in name:
            raise ValueError(f"File name {UNSAVEABLE_CHARACTER}")
        if not name or name in {".", ".."} or "/" in name or "\\" in name:
            raise ValueError("File name must be a plain name without slashes")
        return name


# Exact metadata stamped on user uploads by ``upload_file``. Used to split
# "Uploaded" vs "Generated" on the Artifacts page.
_UPLOADED_METADATA = {"origin": "user-upload"}


def _manager(
    ctx: RequestContext,
    workspace_id: str,
    *,
    session_id: str | None = None,
    access: Literal["view", "create", "execute", "delete"],
) -> WorkspaceManager:
    return WorkspaceManager(
        ctx.user_id,
        workspace_id,
        session_id,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
        access=access,
    )


async def _require_live_workspace(
    ctx: RequestContext, access: Literal["view", "create"]
) -> None:
    """Raise unless the caller may still take *access* in the request's
    workspace, read live against the membership tables."""
    if not await credit_db().has_live_resource_access(
        ctx.user_id, ctx.org_id, ctx.team_id, access
    ):
        raise LiveResourceAccessRevoked("workspace_access_revoked")


def _derive_origin(metadata: dict | None) -> Literal["uploaded", "generated"]:
    """Classify a file as user-uploaded vs agent/block-generated."""
    if (metadata or {}).get("origin") == "user-upload":
        return "uploaded"
    return "generated"


@router.get(
    "/files/{file_id}/download",
    summary="Download file by ID",
    operation_id="getWorkspaceDownloadFileById",
)
async def download_file(
    ctx: Annotated[RequestContext, fastapi.Security(get_request_context)],
    file_id: AddressText,
) -> Response:
    """
    Download a file by its ID.

    Returns the file content directly or redirects to a signed URL for GCS.
    A file of the caller's that isn't in the request's workspace is served from
    the one it's in, if they can use that one now: a workflow's output can link
    a file from another, and the link carries only the file's ID.
    """
    workspace = await get_workspace(ctx.user_id)
    if workspace is None:
        raise fastapi.HTTPException(status_code=404, detail="Workspace not found")

    manager = _manager(ctx, workspace.id, access="view")
    try:
        await _require_live_workspace(ctx, "view")
        file = await manager.get_file_info(file_id)
        if file is None:
            file = await _own_file_elsewhere(ctx, workspace.id, file_id)
        if file is None:
            raise fastapi.HTTPException(status_code=404, detail="File not found")
        return await create_file_download_response(file)
    except LiveResourceAccessRevoked as exc:
        raise fastapi.HTTPException(status_code=404, detail="File not found") from exc


async def _own_file_elsewhere(
    ctx: RequestContext, workspace_id: str, file_id: str
) -> WorkspaceFile | None:
    """The caller's own file *file_id* from another organization or team, as a
    request naming that one would get it: the account may use the
    organization, and is active in it and in the team."""
    scopes = await get_workspace_file_scopes(ctx.user_id, [file_id])
    organization_id, team_id = scopes.get(file_id, (None, None))
    if organization_id is None:
        return None
    try:
        await require_personal_scope_without_collaboration(
            ctx.user_id, organization_id, team_id
        )
    except fastapi.HTTPException:
        return None
    # Refuses unless they are active in it, and in the team, as it reads.
    return await WorkspaceManager(
        ctx.user_id,
        workspace_id,
        organization_id=organization_id,
        team_id=team_id,
        access="view",
    ).get_file_info(file_id)


@router.get(
    "/files/{file_id}/preview",
    dependencies=[Depends(enforce_payment_paywall_to_read)],
    summary="Preview file by ID",
    operation_id="getWorkspaceFilePreview",
)
async def preview_file(
    ctx: Annotated[RequestContext, fastapi.Security(get_request_context)],
    file_id: AddressText,
    w: int = Query(default=400, ge=16, le=1024),
    bytes_: int = Query(default=4096, ge=256, le=131072, alias="bytes"),
) -> Response:
    """
    Return a cheap preview of a file.

    Images/PDFs/Office docs are returned as a small WebP thumbnail; text-like
    files return only their first ``bytes`` bytes. Used by the Artifacts page so
    a grid of files no longer downloads every file in full.
    """
    workspace = await get_workspace(ctx.user_id)
    if workspace is None:
        raise fastapi.HTTPException(status_code=404, detail="Workspace not found")

    manager = _manager(ctx, workspace.id, access="view")
    try:
        await _require_live_workspace(ctx, "view")
        file = await manager.get_file_info(file_id)
        if file is None:
            raise fastapi.HTTPException(status_code=404, detail="File not found")
        return await build_preview_response(file, width=w, max_bytes=bytes_)
    except LiveResourceAccessRevoked as exc:
        raise fastapi.HTTPException(status_code=404, detail="File not found") from exc


@router.delete(
    "/files/{file_id}",
    summary="Delete a workspace file",
    operation_id="deleteWorkspaceFile",
)
async def delete_workspace_file(
    ctx: Annotated[RequestContext, fastapi.Security(get_request_context)],
    file_id: AddressText,
) -> DeleteFileResponse:
    """
    Soft-delete a workspace file and attempt to remove it from storage.

    Used when a user clears a file input in the builder.
    """
    workspace = await get_workspace(ctx.user_id)
    if workspace is None:
        raise fastapi.HTTPException(status_code=404, detail="Workspace not found")

    manager = _manager(ctx, workspace.id, access="create")
    file = await manager.get_file_info(file_id)
    if file is None:
        raise fastapi.HTTPException(status_code=404, detail="File not found")
    if is_shared_file_path(file.path):
        raise fastapi.HTTPException(status_code=409, detail=_SHARED_FILE_DETAIL)
    try:
        if not await manager.delete_file(file_id):
            raise fastapi.HTTPException(status_code=404, detail="File not found")
    except LiveResourceAccessRevoked as exc:
        raise fastapi.HTTPException(status_code=404, detail="File not found") from exc
    finally:
        await invalidate_skills_index_for_path(
            ctx.user_id, file.path, organization_id=ctx.org_id
        )

    return DeleteFileResponse(deleted=True)


@router.patch(
    "/files/{file_id}",
    summary="Rename a workspace file",
    operation_id="renameWorkspaceFile",
    responses={
        404: {"description": "File not found"},
        409: {"description": "File name conflict or skill capacity reached"},
    },
)
async def rename_workspace_file_route(
    ctx: Annotated[RequestContext, fastapi.Security(get_request_context)],
    file_id: AddressText,
    payload: RenameFileRequest,
) -> WorkspaceFileItem:
    """Rename a file; it stays in its folder and conversation."""
    workspace = await get_workspace(ctx.user_id)
    if workspace is None:
        raise fastapi.HTTPException(status_code=404, detail="Workspace not found")
    manager = _manager(ctx, workspace.id, access="view")
    file = await manager.get_file_info(file_id)
    if file is None:
        raise fastapi.HTTPException(status_code=404, detail="File not found")
    if is_shared_file_path(file.path):
        raise fastapi.HTTPException(status_code=409, detail=_SHARED_FILE_DETAIL)
    try:
        await _require_live_workspace(ctx, "create")
        # The rename itself under the scope's barrier, which checks again: a
        # removal waits for the rename under way, and one that came after the
        # check above refuses it.
        async with checked_writes(ctx.user_id, ctx.org_id, ctx.team_id, "create"):
            renamed = await rename_workspace_file(
                file_id,
                workspace.id,
                payload.name,
                organization_id=ctx.org_id,
                team_id=ctx.team_id,
            )
    except (LiveResourceAccessRevoked, NotAuthorizedError) as exc:
        raise fastapi.HTTPException(status_code=404, detail="File not found") from exc
    except UniqueViolationError:
        raise fastapi.HTTPException(
            status_code=409, detail="A file with this name already exists here"
        )
    except SkillLimitError as exc:
        raise fastapi.HTTPException(status_code=409, detail=str(exc))
    finally:
        # A rename stays in its folder, including after a lost acknowledgement.
        await invalidate_skills_index_for_path(
            ctx.user_id, file.path, organization_id=ctx.org_id
        )
    if renamed is None:
        raise fastapi.HTTPException(status_code=404, detail="File not found")
    source_by_session = await _sources_by_session(ctx, [renamed])
    return _to_file_item(renamed, source_by_session)


@router.post(
    "/files/upload",
    dependencies=[Depends(enforce_payment_paywall)],
    summary="Upload file to workspace",
    operation_id="uploadWorkspaceFile",
)
async def upload_file(
    ctx: Annotated[RequestContext, fastapi.Security(get_request_context)],
    file: UploadFile,
    session_id: str | None = Query(default=None),
    overwrite: bool = Query(default=False),
) -> WorkspaceFileUploadResponse:
    """
    Upload a file to the user's workspace.

    Files are stored in session-scoped paths when session_id is provided,
    so the agent's session-scoped tools can discover them automatically.
    """
    # Empty-string session_id drops session scoping; normalize to None.
    workspace_file = await store_workspace_upload(
        ctx.user_id,
        file,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
        session_id=session_id or None,
        overwrite=overwrite,
    )

    return WorkspaceFileUploadResponse(
        file_id=workspace_file.id,
        name=workspace_file.name,
        path=workspace_file.path,
        mime_type=workspace_file.mime_type,
        size_bytes=workspace_file.size_bytes,
    )


@router.get(
    "/storage/usage",
    summary="Get workspace storage usage",
    operation_id="getWorkspaceStorageUsage",
)
async def get_storage_usage(
    ctx: Annotated[RequestContext, fastapi.Security(get_request_context)],
) -> StorageUsageResponse:
    """
    Get storage usage information for the user's workspace.
    """
    workspace = await get_or_create_workspace(ctx.user_id)

    try:
        await _require_live_workspace(ctx, "view")
    except LiveResourceAccessRevoked as exc:
        raise fastapi.HTTPException(
            status_code=404, detail="Workspace not found"
        ) from exc
    team_ids = await _member_team_ids(ctx)
    (used_bytes, internal_bytes), file_count, limit_bytes = await asyncio.gather(
        _scope_size_breakdown(ctx, workspace.id, team_ids),
        # Bytes count every file in the scope, since all of them use the
        # quota, and name the share the user cannot see in Files; the count
        # is of the files the user can see.
        count_workspace_files(
            workspace.id,
            organization_id=ctx.org_id,
            team_id=ctx.team_id,
            include_internal=False,
            with_team_ids=team_ids,
        ),
        get_workspace_storage_limit_bytes(ctx.user_id, ctx.org_id),
    )

    return StorageUsageResponse(
        used_bytes=used_bytes,
        limit_bytes=limit_bytes,
        used_percent=round((used_bytes / limit_bytes) * 100, 1) if limit_bytes else 0,
        file_count=file_count,
        internal_bytes=internal_bytes,
    )


async def _member_team_ids(ctx: RequestContext) -> list[str] | None:
    """The teams whose files a list at an organization's home takes in too:
    those the caller is active in now. None when the request names a team."""
    if ctx.team_id is not None:
        return None
    return await get_user_team_ids(ctx.user_id, ctx.org_id)


async def _scope_size_breakdown(
    ctx: RequestContext, workspace_id: str, team_ids: list[str] | None
) -> tuple[int, int]:
    """The size of the caller's files in their organization and team, those in
    *team_ids* included at the organization's home, and the
    part of it held by files the user's lists leave out (``isInternal``: skill
    packages and Otto's working files), from one scan."""
    files = await workspace_db.list_workspace_files(
        workspace_id,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
        with_team_ids=team_ids,
    )
    return (
        sum(f.size_bytes for f in files),
        sum(f.size_bytes for f in files if f.is_internal),
    )


_SESSION_PATH_RE = re.compile(r"^/sessions/([^/]+)/")


def _session_id_of(path: str) -> str | None:
    match = _SESSION_PATH_RE.match(path)
    return match.group(1) if match else None


async def _sources_by_session(
    ctx: RequestContext,
    files: list[WorkspaceFile],
    team_ids: list[str] | None = None,
) -> dict[str, ChatSessionSource]:
    """Attribute listed files to the chat (and expert) they live in, linking
    each to its chat only where the chat page would open it: in the
    request's organization and team, or *team_ids*, where the files were
    listed."""
    session_ids = sorted({sid for f in files if (sid := _session_id_of(f.path))})
    if not session_ids:
        return {}
    return await get_chat_session_sources(
        ctx.user_id,
        session_ids,
        organization_id=ctx.org_id,
        team_id=ctx.team_id,
        with_team_ids=team_ids,
    )


def _to_file_item(
    f: WorkspaceFile, source_by_session: dict[str, ChatSessionSource]
) -> WorkspaceFileItem:
    session_id_of_file = _session_id_of(f.path)
    source = source_by_session.get(session_id_of_file) if session_id_of_file else None
    # A chat the chat page would not open here (deleted, someone else's, in
    # another organization, archived by an expert reset, or any chat when the
    # organization could not be resolved) gets no link rather than a dead one.
    linked = source if source is not None and source.opens else None
    return WorkspaceFileItem(
        id=f.id,
        name=f.name,
        path=f.path,
        mime_type=f.mime_type,
        size_bytes=f.size_bytes,
        folder_id=f.folder_id,
        metadata=f.metadata or {},
        origin=_derive_origin(f.metadata),
        created_at=f.created_at.isoformat(),
        organization_id=f.organization_id,
        team_id=f.team_id,
        expert_id=source.expert_id if source else None,
        session_id=session_id_of_file if linked else None,
        session_title=linked.title if linked else None,
        is_internal=f.is_internal,
    )


@router.get(
    "/files",
    summary="List workspace files",
    operation_id="listWorkspaceFiles",
    responses={400: {"description": "Conflicting filters"}},
)
async def list_workspace_files(
    ctx: Annotated[RequestContext, fastapi.Security(get_request_context)],
    session_id: AddressText | None = Query(default=None),
    limit: int = Query(default=200, ge=1, le=1000),
    offset: int = Query(default=0, ge=0),
    q: str | None = Query(
        default=None,
        description=(
            "Case-insensitive substring search on file name. Applied "
            "in the database for fresh results without waiting on "
            "embedding generation."
        ),
    ),
    origin: Literal["uploaded", "generated"] | None = Query(
        default=None,
        description=(
            "Filter by file origin. ``uploaded`` matches files the user "
            "uploaded (``metadata.origin == 'user-upload'``, set by the "
            "upload endpoint for both Builder and CoPilot uploads); "
            "``generated`` matches everything else (agent/block output). "
            "Ignored when ``session_id`` is set."
        ),
    ),
    folder_id: AddressText | None = Query(
        default=None,
        min_length=1,
        description="Only return files in this folder.",
    ),
    root_only: bool = Query(
        default=False,
        description="Only return root-level files (not in any folder).",
    ),
    expert_id: AddressText | None = Query(
        default=None,
        min_length=1,
        description=(
            "Only return files from this hired expert's own conversations. "
            "Combines with folder_id, root_only and include_user_files; "
            "cannot be combined with session_id."
        ),
    ),
    include_user_files: bool = Query(
        default=False,
        description=(
            "With expert_id, also return the user's own files — everything "
            "outside /sessions/, /experts/ and /skills/ — which the expert "
            "may read but which are not its own. Requires expert_id."
        ),
    ),
    include_internal: Annotated[
        bool,
        Query(
            description=(
                "Also return the files the Files page leaves out: the skill "
                "packages hired experts read (under /skills/ and "
                "/experts/{id}/skills/) and Otto's own working files. Each "
                "such file is listed with is_internal set."
            ),
        ),
    ] = False,
    include_team_files: Annotated[
        bool,
        Query(
            description=(
                "At an organization's home, also list your files in every "
                "team you're in. No effect with session_id, or in a team."
            ),
        ),
    ] = False,
) -> ListFilesResponse:
    """
    List files in the user's workspace.

    When session_id is provided, only files for that session are returned.
    Otherwise, all files across sessions are listed. Results are paginated
    via `limit`/`offset`; `has_more` indicates whether additional pages exist.

    The Artifacts page uses ``q`` for name search and ``origin`` to filter
    between Uploaded (user-uploaded) and Generated (agent/block output) files.

    ``session_id`` (a per-session view) and the folder filters (``folder_id`` /
    ``root_only``) are distinct, mutually exclusive axes, and ``folder_id`` and
    ``root_only`` likewise conflict; passing conflicting filters returns a 400
    rather than silently yielding an empty list.

    ``expert_id`` narrows the listing to that hired expert's own
    conversations. It conflicts with ``session_id`` — both name which
    conversations to show — but composes with the folder filters, which select
    across the whole workspace. An expert the caller does not own (or no
    longer has) yields an empty list.

    ``include_user_files`` widens an ``expert_id`` listing with the user's own
    files, which an expert may read but which are nobody's conversation. It is
    opt-in so that a view already filtered to one expert keeps showing that
    expert's files and nothing else; the composer's picker sends it when its
    "only this expert" filter is switched off.

    The listing is of the user's files: skill packages and Otto's working
    files (``isInternal``, decided when each file is written) are left out in
    the query, so paging stays correct. ``include_internal`` lists them too,
    for a view that shows them apart.

    A file is listed where it lives: a chat's files are in the chat's team.
    ``include_team_files`` lists those beside the organization home's, as the
    chat list does, for a view of everything the caller has. It is opt-in
    because what a chat may attach is only what lives where the chat does.
    Files are private, so these are the caller's own in every team.
    """
    # Treat empty-string session_id the same as omitted — an empty value
    # would otherwise silently list files across every session instead of
    # scoping to one.
    session_id = session_id or None

    # Reject conflicting filters instead of silently combining them into an
    # (almost always) empty result. Validate before touching the DB so an
    # invalid GET can't create a workspace row for a first-time user.
    # session_id scopes to one chat session; folder_id/root_only organize
    # files across the whole workspace.
    if session_id is not None and (folder_id is not None or root_only):
        raise fastapi.HTTPException(
            status_code=400,
            detail="session_id cannot be combined with folder_id or root_only",
        )
    if folder_id is not None and root_only:
        raise fastapi.HTTPException(
            status_code=400,
            detail="folder_id and root_only are mutually exclusive",
        )
    if expert_id is not None and session_id is not None:
        raise fastapi.HTTPException(
            status_code=400,
            detail="expert_id cannot be combined with session_id",
        )
    if include_user_files and expert_id is None:
        # Without an expert there is no scope to widen: an unscoped listing
        # already spans the whole workspace, so this could only mislead.
        raise fastapi.HTTPException(
            status_code=400,
            detail="include_user_files requires expert_id",
        )

    workspace = await get_or_create_workspace(ctx.user_id)
    manager = _manager(
        ctx,
        workspace.id,
        session_id=session_id,
        access="view",
    )
    include_all = session_id is None

    # Origin → metadata filter. Uploads carry an exact ``{"origin":
    # "user-upload"}`` metadata; everything else (agent/block output, which
    # stores ``{}`` or other metadata) is "generated". ``metadata`` is never
    # SQL NULL (column default ``{}``), so whole-object (in)equality is
    # null-safe. Only applied when not session-scoped.
    metadata_equals: dict | None = None
    metadata_not_equals: dict | None = None
    if session_id is None and origin is not None:
        if origin == "uploaded":
            metadata_equals = _UPLOADED_METADATA
        else:  # "generated"
            metadata_not_equals = _UPLOADED_METADATA

    name_contains = (q or "").strip() or None

    # Fetch one extra to compute has_more without a separate count query.
    list_kwargs: dict[str, Any] = dict(
        limit=limit + 1,
        offset=offset,
        include_all_sessions=include_all,
        name_contains=name_contains,
        metadata_equals=metadata_equals,
        metadata_not_equals=metadata_not_equals,
        folder_id=folder_id,
        root_only=root_only,
        # Skill packages and Otto's own working files (parked tool outputs,
        # its build scratchpad) are not the user's; leaving them out here
        # keeps paging correct. Opt-in for a view that shows them apart.
        include_internal=include_internal,
    )
    if expert_id is not None:
        # Fails closed: an unowned or archived expert resolves to no sessions
        # and no user-file grant, so every branch of the filter matches nothing.
        scope = await resolve_expert_workspace_scope(ctx.user_id, expert_id)
        list_kwargs["allowed_path_prefixes"] = [
            session_path_prefix(sid) for sid in scope.session_ids
        ]
        list_kwargs["include_user_files"] = (
            include_user_files and scope.reads_user_files
        )
    team_ids = None
    if include_team_files and session_id is None:
        team_ids = await _member_team_ids(ctx)
        list_kwargs["with_team_ids"] = team_ids
    try:
        files = await manager.list_files(**list_kwargs)
    except LiveResourceAccessRevoked as exc:
        raise fastapi.HTTPException(
            status_code=404, detail="Workspace not found"
        ) from exc
    has_more = len(files) > limit
    page = files[:limit]
    source_by_session = await _sources_by_session(ctx, page, team_ids)

    return ListFilesResponse(
        files=[_to_file_item(f, source_by_session) for f in page],
        offset=offset,
        has_more=has_more,
    )
