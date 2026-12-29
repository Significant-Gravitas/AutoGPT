import base64
import mimetypes
import os
import re
import shutil
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Literal
from urllib.parse import unquote_to_bytes, urlparse

from pydantic import BaseModel

from backend.integrations.credential_scope import acting_team_expert
from backend.util.cloud_storage import get_cloud_storage_handler
from backend.util.filename import MAX_FILENAME_BYTES as MAX_FILENAME_BYTES
from backend.util.filename import MAX_FILENAME_LENGTH as MAX_FILENAME_LENGTH
from backend.util.filename import sanitize_filename as sanitize_filename
from backend.util.request import HTTPClientError, Requests, Response
from backend.util.settings import Config
from backend.util.type import MediaFileType
from backend.util.url_redaction import redact_url, redact_urls_in_text
from backend.util.virus_scanner import scan_content_safe

MAX_FILE_SIZE_BYTES = Config().max_file_size_mb * 1024 * 1024
MAX_TOTAL_FILE_SIZE_BYTES = Config().max_total_file_size_mb * 1024 * 1024

if TYPE_CHECKING:
    from backend.data.execution import ExecutionContext
    from backend.data.workspace_scope import WorkspaceScope


class WorkspaceUri(BaseModel):
    """Parsed workspace:// URI."""

    file_ref: str  # File ID or path (e.g. "abc123" or "/path/to/file.txt")
    mime_type: str | None = None  # MIME type from fragment (e.g. "video/mp4")
    is_path: bool = False  # True if file_ref is a path (starts with "/")


def parse_workspace_uri(uri: str) -> WorkspaceUri:
    """Parse a workspace:// URI into its components.

    Examples:
        "workspace://abc123"            → WorkspaceUri(file_ref="abc123", mime_type=None, is_path=False)
        "workspace://abc123#video/mp4"  → WorkspaceUri(file_ref="abc123", mime_type="video/mp4", is_path=False)
        "workspace:///path/to/file.txt" → WorkspaceUri(file_ref="/path/to/file.txt", mime_type=None, is_path=True)
    """
    raw = uri.removeprefix("workspace://")
    mime_type: str | None = None
    if "#" in raw:
        raw, fragment = raw.split("#", 1)
        mime_type = fragment or None
    return WorkspaceUri(
        file_ref=raw,
        mime_type=mime_type,
        is_path=raw.startswith("/"),
    )


# Return format options for store_media_file
# - "for_local_processing": Returns local file path - use with ffmpeg, MoviePy, PIL, etc.
# - "for_external_api": Returns data URI (base64) - use when sending content to external APIs
# - "for_block_output": Returns best format for output - workspace:// in CoPilot, data URI in graphs
MediaReturnFormat = Literal[
    "for_local_processing", "for_external_api", "for_block_output"
]

TEMP_DIR = Path(tempfile.gettempdir()).resolve()

# The subfolder of the execution's folder that holds the files of the run in
# progress; empty outside separate_exec_files.
_run_folder: ContextVar[str] = ContextVar("exec_file_run_folder", default="")

# The folders of the copies store_media_file made inside
# remove_staged_copies_on_exit, to remove when it ends; None outside it.
_staged_copy_folders: ContextVar[list[Path] | None] = ContextVar(
    "exec_file_staged_copy_folders", default=None
)


def get_exec_file_path(graph_exec_id: str, path: str) -> str:
    """
    Utility to build an absolute path in the {temp}/exec_file/{exec_id}/... folder,
    or in the run's own subfolder of it inside ``separate_exec_files``.

    *path* is interpreted relative to that folder, and the result has to stay
    inside it: an absolute path, a ``..`` segment or a symlink inside the folder
    that points out of it is rejected rather than silently escaping.
    """
    exec_file_root = (TEMP_DIR / "exec_file").resolve()
    base = exec_file_root / graph_exec_id / _run_folder.get()
    try:
        # Resolve before comparing so symlinked components are followed first.
        resolved_base = base.resolve()
        full_path = (base / path).resolve()
    except OSError as e:
        if "File name too long" in str(e):
            raise ValueError(
                f"File path too long: {len(path)} characters. Maximum path length exceeded."
            ) from e
        raise ValueError(f"Invalid file path: {e}") from e

    # is_relative_to() compares path components rather than string prefixes, so
    # a sibling folder whose name merely starts with the base name is excluded.
    if not resolved_base.is_relative_to(exec_file_root):
        raise ValueError("Invalid execution ID: resolves outside the exec_file folder")
    if not full_path.is_relative_to(resolved_base):
        raise ValueError("Invalid file path: resolves outside the execution folder")

    return str(full_path)


def clean_exec_files(graph_exec_id: str, file: str = "") -> None:
    """
    Utility to remove the {temp}/exec_file/{exec_id} folder and its contents.
    """
    exec_path = Path(get_exec_file_path(graph_exec_id, file))
    if exec_path.exists() and exec_path.is_dir():
        shutil.rmtree(exec_path)


@contextmanager
def separate_exec_files(graph_exec_id: str) -> Iterator[None]:
    """Keep the files a run stores under *graph_exec_id* in a subfolder of
    their own, and remove it when the run ends, however it ends.

    AutoPilot runs every block call of a chat under the chat's execution id,
    and calls from one message run at the same time, so a call can only clean
    up after itself if its files are kept apart from its siblings'.
    """
    token = _run_folder.set(uuid.uuid4().hex)
    run_dir: Path | None = None
    try:
        run_dir = Path(get_exec_file_path(graph_exec_id, ""))
        yield
    finally:
        _run_folder.reset(token)
        if run_dir is not None:
            shutil.rmtree(run_dir, ignore_errors=True)
            # The execution's folder as well, once no other run is using it.
            with suppress(OSError):
                run_dir.parent.rmdir()


@contextmanager
def remove_staged_copies_on_exit() -> Iterator[None]:
    """Remove the local copies ``store_media_file`` makes inside this block
    once it ends, however it ends.

    Each copy has a folder of its own, so that it never shares a path with
    another file of the same name. Left until the run ends, a node that runs
    once for each item of a list would keep a copy for every item, so the
    executor runs each node inside this block.
    """
    folders: list[Path] = []
    token = _staged_copy_folders.set(folders)
    try:
        yield
    finally:
        _staged_copy_folders.reset(token)
        for folder in folders:
            shutil.rmtree(folder, ignore_errors=True)


def _write_copy(path: Path, content: bytes) -> None:
    """Write a copy ``store_media_file`` makes into the new folder *path* is
    in, and leave the folder for ``remove_staged_copies_on_exit`` to remove."""
    path.parent.mkdir()
    if (folders := _staged_copy_folders.get()) is not None:
        folders.append(path.parent)
    path.write_bytes(content)


async def _expert_workspace_scope(
    execution_context: "ExecutionContext",
) -> "WorkspaceScope | None":
    """Confine blocks an expert runs from its chat to the expert's own files.

    Mirrors the copilot tools: a block run inside an expert's conversation can
    only resolve ``workspace://`` references inside that expert's
    conversations. Expert-attributed runs without a session (schedules,
    webhooks, presets) write their outputs at the workspace root, so they
    keep the owner's full workspace until they get a folder of their own.
    Runs without expert attribution keep it too.

    An expert a team owns gets the files of the one chat its work was started
    from, and none without one: the workspace is a member's.
    """
    from backend.data.workspace_scope import WorkspaceScope

    if acting_team_expert() is not None:
        chat = _files_session_id(execution_context)
        return WorkspaceScope(session_ids=[chat] if chat else [])
    if (
        not execution_context.expert_id
        or not execution_context.session_id
        or not execution_context.user_id
    ):
        return None
    # Import here to avoid circular import (see store_media_file)
    from backend.data.db_accessors import workspace_db

    scope = await workspace_db().resolve_expert_workspace_scope(
        execution_context.user_id, execution_context.expert_id
    )
    return scope.with_session(execution_context.session_id)


def _files_session_id(execution_context: "ExecutionContext") -> str | None:
    """The chat a step's files are in; None where they are the run's."""
    return execution_context.session_id or execution_context.files_session_id


async def store_media_file(
    file: MediaFileType,
    execution_context: "ExecutionContext",
    *,
    return_format: MediaReturnFormat,
    organization_id: str | None = None,
) -> MediaFileType:
    """
    Safely handle 'file' (a data URI, a URL, a workspace:// reference, or a local path
    relative to {temp}/exec_file/{exec_id}), placing or verifying it under:
        {tempdir}/exec_file/{exec_id}/...

    For each MediaFileType input:
    - Data URI: decode and store locally
    - URL: download and store locally
    - workspace:// reference: read from workspace, store locally
    - Local path: verify it exists in exec_file directory

    A file stored locally keeps its own name, in a new folder of its own, so
    it never shares a path with another file the run stores under that name.

    Return format options:
    - "for_local_processing": Returns local file path - use with ffmpeg, MoviePy, PIL, etc.
    - "for_external_api": Returns data URI (base64) - use when sending content to external APIs
    - "for_block_output": Returns best format for output - workspace:// in CoPilot, data URI in graphs

    :param file:               Data URI, URL, workspace://, or local (relative) path.
    :param execution_context:  ExecutionContext with user_id, graph_exec_id, workspace_id.
    :param return_format:      What to return: "for_local_processing", "for_external_api", or "for_block_output".
    :return:                   The requested result based on return_format.
    """
    # Extract values from execution_context
    graph_exec_id = execution_context.graph_exec_id
    user_id = execution_context.user_id

    if not graph_exec_id:
        raise ValueError("execution_context.graph_exec_id is required")
    if not user_id:
        raise ValueError("execution_context.user_id is required")

    # Create workspace_manager if we have workspace_id (with session scoping)
    # Import here to avoid circular import (file.py → workspace.py → data → blocks → file.py)
    from backend.util.workspace import WorkspaceManager

    workspace_manager: WorkspaceManager | None = None
    if execution_context.workspace_id:
        workspace_manager = WorkspaceManager(
            user_id,
            execution_context.workspace_id,
            _files_session_id(execution_context),
            organization_id=execution_context.organization_id,
            team_id=execution_context.team_id,
            execution_id=(
                None
                if _files_session_id(execution_context)
                else execution_context.graph_exec_id
            ),
            access="execute",
            scope=await _expert_workspace_scope(execution_context),
        )
    # Build base path
    base_path = Path(get_exec_file_path(graph_exec_id, ""))
    base_path.mkdir(parents=True, exist_ok=True)

    # Security fix: Add disk space limits to prevent DoS
    MAX_TOTAL_DISK_USAGE = 1024 * 1024 * 1024  # 1GB total per execution directory

    # Check total disk usage in base_path
    if base_path.exists():
        current_usage = get_dir_size(base_path)
        if current_usage > MAX_TOTAL_DISK_USAGE:
            raise ValueError(
                f"Disk usage limit exceeded: {current_usage} bytes > {MAX_TOTAL_DISK_USAGE} bytes"
            )

    # Helper functions
    def _extension_from_mime(mime: str) -> str:
        ext = mimetypes.guess_extension(mime, strict=False)
        return ext if ext else ".bin"

    def _file_to_data_uri(path: Path) -> str:
        mime_type = get_mime_type(str(path))
        b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
        return f"data:{mime_type};base64,{b64}"

    def _ensure_inside_base(path_candidate: Path, base: Path) -> Path:
        """
        Resolve symlinks via resolve() and ensure the result is still under base.
        """
        real_candidate = path_candidate.resolve()
        real_base = base.resolve()

        if not real_candidate.is_relative_to(real_base):
            raise ValueError(
                "Local file path is outside the temp_base directory. Access denied."
            )
        return real_candidate

    def _strip_base_prefix(absolute_path: Path, base: Path) -> str:
        """
        Strip base prefix and normalize path.
        """
        return str(absolute_path.relative_to(base))

    def _new_copy_path(filename: str) -> Path:
        """Where a new copy named *filename* goes: a new folder of the run's
        folder, which no other copy uses. The name must stay in that folder."""
        folder = base_path / uuid.uuid4().hex
        try:
            return _ensure_inside_base(folder / filename, folder)
        except OSError as e:
            raise ValueError(f"Invalid file path '{filename}': {e}") from e

    # Get cloud storage handler for checking cloud paths
    cloud_storage = await get_cloud_storage_handler()

    # Track if the input came from workspace (don't re-save it)
    is_from_workspace = file.startswith("workspace://")

    # Check if this is a workspace file reference
    if is_from_workspace:
        if workspace_manager is None:
            raise ValueError(
                "Workspace file reference requires workspace context. "
                "This file type is only available in CoPilot sessions."
            )

        # Parse workspace reference (strips #mimeType fragment from file ID)
        ws = parse_workspace_uri(file)

        if ws.is_path:
            # Path reference: workspace:///path/to/file.txt
            workspace_content = await workspace_manager.read_file(ws.file_ref)
            file_info = await workspace_manager.get_file_info_by_path(ws.file_ref)
            filename = sanitize_filename(
                file_info.name if file_info else f"{uuid.uuid4()}.bin"
            )
        else:
            # ID reference: workspace://abc123 or workspace://abc123#video/mp4
            workspace_content = await workspace_manager.read_file_by_id(ws.file_ref)
            file_info = await workspace_manager.get_file_info(ws.file_ref)
            filename = sanitize_filename(
                file_info.name if file_info else f"{uuid.uuid4()}.bin"
            )

        target_path = _new_copy_path(filename)

        # Check file size limit
        if len(workspace_content) > MAX_FILE_SIZE_BYTES:
            raise ValueError(
                f"File too large: {len(workspace_content)} bytes > {MAX_FILE_SIZE_BYTES} bytes"
            )

        # Virus scan the workspace content before writing locally
        await scan_content_safe(workspace_content, filename=filename)
        _write_copy(target_path, workspace_content)

    # Check if this is a cloud storage path
    elif cloud_storage.is_cloud_path(file):
        if acting_team_expert() is not None:
            raise ValueError(
                "A team's expert works with the files of its chat only. Attach the "
                "file to the chat instead."
            )
        # Download from cloud storage and store locally
        cloud_content = await cloud_storage.retrieve_file(
            file, user_id=user_id, graph_exec_id=graph_exec_id
        )

        # Generate filename from cloud path
        _, path_part = cloud_storage.parse_cloud_path(file)
        filename = sanitize_filename(Path(path_part).name or f"{uuid.uuid4()}.bin")
        target_path = _new_copy_path(filename)

        # Check file size limit
        if len(cloud_content) > MAX_FILE_SIZE_BYTES:
            raise ValueError(
                f"File too large: {len(cloud_content)} bytes > {MAX_FILE_SIZE_BYTES} bytes"
            )

        # Virus scan the cloud content before writing locally
        await scan_content_safe(cloud_content, filename=filename)
        _write_copy(target_path, cloud_content)

    # Process file
    elif file.startswith("data:"):
        # Data URI
        decoded = decode_data_uri(file, max_bytes=MAX_FILE_SIZE_BYTES)
        if decoded is None:
            raise ValueError(
                "Invalid data URI format. Expected data:<mime>[;base64],<data>"
            )
        mime_type, content = decoded

        # Generate filename
        extension = _extension_from_mime(mime_type)
        filename = f"{uuid.uuid4()}{extension}"
        target_path = _new_copy_path(filename)

        # Virus scan the base64 content before writing
        await scan_content_safe(content, filename=filename)
        _write_copy(target_path, content)

    elif file.startswith(("http://", "https://")):
        # URL - download first to get Content-Type header
        resp = await _download(file)

        # Check file size limit
        if len(resp.content) > MAX_FILE_SIZE_BYTES:
            raise ValueError(
                f"File too large: {len(resp.content)} bytes > {MAX_FILE_SIZE_BYTES} bytes"
            )

        # Extract filename from URL path
        parsed_url = urlparse(file)
        filename = sanitize_filename(Path(parsed_url.path).name or f"{uuid.uuid4()}")

        # If filename lacks extension, add one from Content-Type header
        if "." not in filename:
            content_type = resp.headers.get("Content-Type", "").split(";")[0].strip()
            if content_type:
                ext = _extension_from_mime(content_type)
                filename = f"{filename}{ext}"

        target_path = _new_copy_path(filename)

        # Virus scan the downloaded content before writing
        await scan_content_safe(resp.content, filename=filename)
        _write_copy(target_path, resp.content)

    else:
        # A local path relative to the run's folder, such as the
        # "<folder>/name.mp4" a staging returns. Its folders are kept and only
        # the file's name is sanitized, against long names; the containment
        # check keeps the resolved path inside the run's folder.
        local_path = PurePath(file)
        filename = sanitize_filename(local_path.name)
        relative_path = local_path.parent / filename
        try:
            target_path = _ensure_inside_base(base_path / relative_path, base_path)
        except OSError as e:
            raise ValueError(f"Invalid file path '{relative_path}': {e}") from e
        if not target_path.is_file():
            raise ValueError(f"Local file does not exist: {target_path}")

        # Virus scan the local file before any further processing
        local_content = target_path.read_bytes()
        if len(local_content) > MAX_FILE_SIZE_BYTES:
            raise ValueError(
                f"File too large: {len(local_content)} bytes > {MAX_FILE_SIZE_BYTES} bytes"
            )
        await scan_content_safe(local_content, filename=filename)

    # Return based on requested format
    if return_format == "for_local_processing":
        # Use when processing files locally with tools like ffmpeg, MoviePy, PIL
        # Returns: relative path in exec_file directory (e.g., "3f2a…/image.png"),
        # for get_exec_file_path; its name is the file's own
        return MediaFileType(_strip_base_prefix(target_path, base_path))

    elif return_format == "for_external_api":
        # Use when sending content to external APIs that need base64
        # Returns: data URI (e.g., "data:image/png;base64,iVBORw0...")
        return MediaFileType(_file_to_data_uri(target_path))

    elif return_format == "for_block_output":
        # Use when returning output from a block to user/next block
        # Returns: workspace:// ref (CoPilot) or data URI (graph execution)
        if workspace_manager is None:
            # No workspace available (graph execution without CoPilot)
            # Fallback to data URI so the content can still be used/displayed
            return MediaFileType(_file_to_data_uri(target_path))

        # Don't re-save if input was already from workspace
        if is_from_workspace:
            # Return original workspace reference, ensuring MIME type fragment
            ws = parse_workspace_uri(file)
            if not ws.mime_type:
                # Add MIME type fragment if missing (older refs without it)
                try:
                    if ws.is_path:
                        info = await workspace_manager.get_file_info_by_path(
                            ws.file_ref
                        )
                    else:
                        info = await workspace_manager.get_file_info(ws.file_ref)
                    if info:
                        return MediaFileType(f"{file}#{info.mime_type}")
                except Exception:
                    pass
            return MediaFileType(file)

        # Save new content to workspace
        content = target_path.read_bytes()
        filename = target_path.name

        # Another run's output of the same name keeps its file: its links point there.
        file_record = await workspace_manager.write_file(
            content=content,
            filename=filename,
            rename_on_conflict=True,
        )
        return MediaFileType(f"workspace://{file_record.id}#{file_record.mime_type}")

    else:
        raise ValueError(f"Invalid return_format: {return_format}")


async def _download(url: str) -> Response:
    """Fetch a media URL. One its site refuses (4xx) is a ``ValueError``, so a
    block reports it as a bad input and not as an unknown error of ours."""
    try:
        return await Requests().get(url)
    except HTTPClientError as e:
        # Without what can be a credential: the login, the query and the
        # fragment. The site's reason can repeat the query it was sent. Its body
        # is left out too, as it is often a whole web page.
        address = redact_url(url).partition("?")[0].partition("#")[0]
        refusal = redact_urls_in_text(str(e).partition(", Body:")[0])
        raise ValueError(
            f"Could not download the file from {address}: {refusal}"
        ) from e


def get_dir_size(path: Path) -> int:
    """Get total size of directory.

    Nodes of a run remove their copies' folders while other nodes still run,
    so a folder or a file can vanish while it is counted. ``os.walk`` skips a
    folder it can no longer list, and a file whose size can no longer be read
    is skipped too: the rest are still counted, and nothing is raised.
    (``Path.glob`` raises on Python 3.11 when a folder vanishes mid-walk.)
    """
    total = 0
    for folder, _, names in os.walk(path):
        for name in names:
            with suppress(OSError):
                total += os.path.getsize(os.path.join(folder, name))
    return total


def check_total_file_size(total_size: int) -> None:
    """Raise once the files a block loads together pass the total file limit."""
    if total_size > MAX_TOTAL_FILE_SIZE_BYTES:
        raise ValueError(
            f"Files too large: {total_size} bytes in total > "
            f"{MAX_TOTAL_FILE_SIZE_BYTES} bytes"
        )


async def resolve_media_content(
    content: MediaFileType,
    execution_context: "ExecutionContext",
    *,
    return_format: MediaReturnFormat,
) -> MediaFileType:
    """Resolve a ``MediaFileType`` value if it is a media reference, pass through otherwise.

    Convenience wrapper around :func:`is_media_file_ref` + :func:`store_media_file`.
    Plain text content (source code, filenames) is returned unchanged.  Media
    references (``data:``, ``workspace://``, ``http(s)://``) are resolved via
    :func:`store_media_file` using *return_format*.

    Use this when a block field is typed as ``MediaFileType`` but may contain
    either literal text or a media reference.
    """
    if not content or not is_media_file_ref(content):
        return content
    return await store_media_file(
        content, execution_context, return_format=return_format
    )


def is_media_file_ref(value: str) -> bool:
    """Return True if *value* looks like a ``MediaFileType`` reference.

    Detects data URIs, workspace:// references, and HTTP(S) URLs — the
    formats accepted by :func:`store_media_file`.  Plain text content
    (e.g. source code, filenames) returns False.

    Known limitation: HTTP(S) URL detection is heuristic.  Any string that
    starts with ``http://`` or ``https://`` is treated as a media URL, even
    if it appears as a URL inside source-code comments or documentation.
    Blocks that produce source code or Markdown as output may therefore
    trigger false positives.  Callers that need higher precision should
    inspect the string further (e.g. verify the URL is reachable or has a
    media-friendly extension).

    Note: this does *not* match local file paths, which are ambiguous
    (could be filenames or actual paths).  Blocks that need to resolve
    local paths should check for them separately.
    """
    return value.startswith(("data:", "workspace://", "http://", "https://"))


def parse_data_uri(value: str) -> tuple[str, str] | None:
    """Parse a ``data:<mime>;base64,<payload>`` URI.

    Returns ``(mime_type, base64_payload)`` if *value* is a valid data URI,
    or ``None`` if it is not.
    """
    match = re.match(r"^data:([^;]+);base64,(.*)$", value, re.DOTALL)
    if not match:
        return None
    return match.group(1).strip().lower(), match.group(2).strip()


_MEDIA_TYPE = re.compile(r"[\w!#$&^.+-]+/[\w!#$&^.+-]+")


def _split_data_uri(value: str) -> tuple[str, bool, str] | None:
    """The media type, whether the data is base64, and the data of a ``data:``
    URI, or ``None`` if *value* isn't one.

    Without ``;base64`` the header must name a media type or nothing: other
    text can start with ``data:`` and hold a comma, as a YAML file may."""
    if not value.startswith("data:"):
        return None
    header, sep, data = value.removeprefix("data:").partition(",")
    if not sep:
        return None
    mime_type, *parameters = header.lower().split(";")
    is_base64 = bool(parameters) and parameters[-1].strip() == "base64"
    # Unstripped: "data: a/b, c" is text, with a space where a URI has none.
    if not is_base64 and mime_type and not _MEDIA_TYPE.fullmatch(mime_type):
        return None
    return mime_type.strip() or "text/plain", is_base64, data


def is_data_uri(value: str) -> bool:
    """Whether *value* is itself the file it names, as `decode_data_uri` reads it."""
    return _split_data_uri(value) is not None


def decode_data_uri(
    value: str, max_bytes: int | None = None
) -> tuple[str, bytes] | None:
    """Decode an RFC 2397 ``data:`` URI into ``(mime_type, content_bytes)``, or
    ``None`` if *value* isn't one.

    The data is percent-encoded, and base64 under that when ``;base64`` ends
    the header; a URI that names no media type holds ``text/plain``.

    Raises ValueError when the data isn't the base64 the header says it is, and
    when it comes to more than *max_bytes*: before decoding, where its length
    alone says so.
    """
    parts = _split_data_uri(value)
    if parts is None:
        return None
    mime_type, is_base64, data = parts
    if max_bytes is not None and _least_decoded_size(data, is_base64) > max_bytes:
        raise ValueError(f"File too large: over {max_bytes} bytes")
    content = unquote_to_bytes(data)
    if is_base64:
        content = base64.b64decode(content)
    if max_bytes is not None and len(content) > max_bytes:
        raise ValueError(f"File too large: {len(content)} bytes > {max_bytes} bytes")
    return mime_type, content


# What base64 may be broken into lines with, as it is or percent-encoded.
_BASE64_BREAKS = ("\n", "\r", "\t", " ", "%0A", "%0a", "%0D", "%0d", "%09", "%20")


def _least_decoded_size(data: str, is_base64: bool) -> int:
    """The fewest bytes a ``data:`` URI's *data* can decode to, by counting its
    characters. Never more than it does decode to, for well-formed data."""
    # A "%" starts three characters for one byte, or stands for itself.
    encoded = len(data) - 2 * data.count("%")
    if not is_base64:
        return encoded
    encoded -= sum(data.count(each) for each in _BASE64_BREAKS)
    # Four characters hold three bytes, and up to two of the last are padding.
    return encoded // 4 * 3 - 2


def get_mime_type(file: str) -> str:
    """
    Get the MIME type of a file, whether it's a data URI, URL, or local path.
    """
    if file.startswith("data:"):
        parts = _split_data_uri(file)
        return parts[0] if parts else "application/octet-stream"

    elif file.startswith(("http://", "https://")):
        parsed_url = urlparse(file)
        mime_type, _ = mimetypes.guess_type(parsed_url.path)
        return mime_type or "application/octet-stream"

    else:
        mime_type, _ = mimetypes.guess_type(file)
        return mime_type or "application/octet-stream"
