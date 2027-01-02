"""
Tests for cloud storage integration in file utilities.
"""

import base64
import os
from collections.abc import AsyncIterator, Callable
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import quote

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer

from backend.blocks.basic import FileStoreBlock
from backend.data.execution import ExecutionContext
from backend.data.workspace_scope import WorkspaceAccessDeniedError, WorkspaceScope
from backend.util import file as file_module
from backend.util.exceptions import BlockExecutionError, BlockUnknownError
from backend.util.file import (
    decode_data_uri,
    get_exec_file_path,
    get_mime_type,
    is_media_file_ref,
    parse_data_uri,
    resolve_media_content,
    store_media_file,
)
from backend.util.request import Requests
from backend.util.type import MediaFileType


@pytest.fixture
def exec_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The exec_file folder, under ``tmp_path``."""
    monkeypatch.setattr(file_module, "TEMP_DIR", tmp_path.resolve())
    return tmp_path.resolve() / "exec_file"


def make_test_context(
    graph_exec_id: str = "test-exec-123",
    user_id: str = "test-user-123",
) -> ExecutionContext:
    """Helper to create test ExecutionContext."""
    return ExecutionContext(
        user_id=user_id,
        graph_exec_id=graph_exec_id,
    )


class TestFileCloudIntegration:
    """Test cases for cloud storage integration in file utilities."""

    @pytest.mark.asyncio
    async def test_store_media_file_cloud_path(self, exec_files: Path):
        """Test storing a file from cloud storage path."""
        graph_exec_id = "test-exec-123"
        cloud_path = "gcs://test-bucket/uploads/456/source.txt"
        cloud_content = b"cloud file content"

        with (
            patch("backend.util.file.get_cloud_storage_handler") as mock_handler_getter,
            patch("backend.util.file.scan_content_safe") as mock_scan,
        ):

            # Mock cloud storage handler
            mock_handler = MagicMock()
            mock_handler.is_cloud_path.return_value = True
            mock_handler.parse_cloud_path.return_value = (
                "gcs",
                "test-bucket/uploads/456/source.txt",
            )
            mock_handler.retrieve_file = AsyncMock(return_value=cloud_content)
            mock_handler_getter.return_value = mock_handler

            # Mock virus scanner
            mock_scan.return_value = None

            result = await store_media_file(
                file=MediaFileType(cloud_path),
                execution_context=make_test_context(graph_exec_id=graph_exec_id),
                return_format="for_local_processing",
            )

            # Verify cloud storage operations
            mock_handler.is_cloud_path.assert_called_once_with(cloud_path)
            mock_handler.parse_cloud_path.assert_called_once_with(cloud_path)
            mock_handler.retrieve_file.assert_called_once_with(
                cloud_path, user_id="test-user-123", graph_exec_id=graph_exec_id
            )

            # Verify virus scan
            mock_scan.assert_called_once_with(cloud_content, filename="source.txt")

        # The result is a path in the run's folder, to a copy under the file's name
        stored = Path(get_exec_file_path(graph_exec_id, result))
        assert stored.is_relative_to(exec_files / graph_exec_id)
        assert stored.name == "source.txt"
        assert stored.read_bytes() == cloud_content

    @pytest.mark.asyncio
    async def test_store_media_file_cloud_path_return_content(self):
        """Test storing a file from cloud storage and returning content."""
        graph_exec_id = "test-exec-123"
        cloud_path = "gcs://test-bucket/uploads/456/image.png"
        cloud_content = b"\\x89PNG\\r\\n\\x1a\\n\\x00\\x00\\x00\\rIHDR"  # PNG header

        with (
            patch("backend.util.file.get_cloud_storage_handler") as mock_handler_getter,
            patch("backend.util.file.scan_content_safe") as mock_scan,
            patch("backend.util.file.get_mime_type") as mock_mime,
            patch("backend.util.file.base64.b64encode") as mock_b64,
            patch("backend.util.file.Path") as mock_path_class,
        ):

            # Mock cloud storage handler
            mock_handler = MagicMock()
            mock_handler.is_cloud_path.return_value = True
            mock_handler.parse_cloud_path.return_value = (
                "gcs",
                "test-bucket/uploads/456/image.png",
            )
            mock_handler.retrieve_file = AsyncMock(return_value=cloud_content)
            mock_handler_getter.return_value = mock_handler

            # Mock other operations
            mock_scan.return_value = None
            mock_mime.return_value = "image/png"
            mock_b64.return_value.decode.return_value = "iVBORw0KGgoAAAANSUhEUgA="

            # Mock file system operations
            mock_base_path = MagicMock()
            mock_target_path = MagicMock()
            mock_resolved_path = MagicMock()

            mock_path_class.return_value = mock_base_path
            mock_base_path.mkdir = MagicMock()
            mock_base_path.__truediv__ = MagicMock(return_value=mock_target_path)
            mock_target_path.resolve.return_value = mock_resolved_path
            mock_resolved_path.is_relative_to.return_value = True
            mock_resolved_path.write_bytes = MagicMock()
            mock_resolved_path.read_bytes.return_value = cloud_content

            # Mock Path constructor for filename extraction
            mock_path_obj = MagicMock()
            mock_path_obj.name = "image.png"
            with patch("backend.util.file.Path", return_value=mock_path_obj):
                result = await store_media_file(
                    file=MediaFileType(cloud_path),
                    execution_context=make_test_context(graph_exec_id=graph_exec_id),
                    return_format="for_external_api",
                )

            # Verify result is a data URI
            assert str(result).startswith("data:image/png;base64,")

    @pytest.mark.asyncio
    async def test_store_media_file_non_cloud_path(self, exec_files: Path):
        """Test that non-cloud paths are handled normally."""
        graph_exec_id = "test-exec-123"
        data_uri = "data:text/plain;base64,SGVsbG8gd29ybGQ="

        with (
            patch("backend.util.file.get_cloud_storage_handler") as mock_handler_getter,
            patch("backend.util.file.scan_content_safe") as mock_scan,
        ):

            # Mock cloud storage handler
            mock_handler = MagicMock()
            mock_handler.is_cloud_path.return_value = False
            mock_handler.retrieve_file = (
                AsyncMock()
            )  # Add this even though it won't be called
            mock_handler_getter.return_value = mock_handler

            # Mock other operations
            mock_scan.return_value = None

            result = await store_media_file(
                file=MediaFileType(data_uri),
                execution_context=make_test_context(graph_exec_id=graph_exec_id),
                return_format="for_local_processing",
            )

            # Verify cloud handler was checked but not used for retrieval
            mock_handler.is_cloud_path.assert_called_once_with(data_uri)
            mock_handler.retrieve_file.assert_not_called()

        # Verify normal data URI processing occurred
        stored = Path(get_exec_file_path(graph_exec_id, result))
        assert stored.is_relative_to(exec_files / graph_exec_id)
        assert stored.suffix == ".txt"
        assert stored.read_bytes() == b"Hello world"

    @pytest.mark.asyncio
    async def test_store_media_file_cloud_retrieval_error(self):
        """Test error handling when cloud retrieval fails."""
        graph_exec_id = "test-exec-123"
        cloud_path = "gcs://test-bucket/nonexistent.txt"

        with patch(
            "backend.util.file.get_cloud_storage_handler"
        ) as mock_handler_getter:

            # Mock cloud storage handler to raise error
            mock_handler = AsyncMock()
            mock_handler.is_cloud_path.return_value = True
            mock_handler.retrieve_file.side_effect = FileNotFoundError(
                "File not found in cloud storage"
            )
            mock_handler_getter.return_value = mock_handler

            with pytest.raises(
                FileNotFoundError, match="File not found in cloud storage"
            ):
                await store_media_file(
                    file=MediaFileType(cloud_path),
                    execution_context=make_test_context(graph_exec_id=graph_exec_id),
                    return_format="for_local_processing",
                )

    @pytest.mark.asyncio
    async def test_store_media_file_local_path_scanned(self):
        """Test that local file paths are scanned for viruses."""
        graph_exec_id = "test-exec-123"
        local_file = "test_video.mp4"
        file_content = b"fake video content"

        with (
            patch("backend.util.file.get_cloud_storage_handler") as mock_handler_getter,
            patch("backend.util.file.scan_content_safe") as mock_scan,
            patch("backend.util.file.Path") as mock_path_class,
        ):

            # Mock cloud storage handler - not a cloud path
            mock_handler = MagicMock()
            mock_handler.is_cloud_path.return_value = False
            mock_handler_getter.return_value = mock_handler

            # Mock virus scanner
            mock_scan.return_value = None

            # Mock file system operations
            mock_base_path = MagicMock()
            mock_target_path = MagicMock()
            mock_resolved_path = MagicMock()

            mock_path_class.return_value = mock_base_path
            mock_base_path.mkdir = MagicMock()
            mock_base_path.__truediv__ = MagicMock(return_value=mock_target_path)
            mock_target_path.resolve.return_value = mock_resolved_path
            mock_resolved_path.is_relative_to.return_value = True
            mock_resolved_path.is_file.return_value = True
            mock_resolved_path.read_bytes.return_value = file_content
            mock_resolved_path.relative_to.return_value = Path(local_file)
            mock_resolved_path.name = local_file

            result = await store_media_file(
                file=MediaFileType(local_file),
                execution_context=make_test_context(graph_exec_id=graph_exec_id),
                return_format="for_local_processing",
            )

            # Verify virus scan was called for local file
            mock_scan.assert_called_once_with(file_content, filename=local_file)

            # Result should be the relative path
            assert str(result) == local_file

    @pytest.mark.asyncio
    async def test_store_media_file_local_path_virus_detected(self):
        """Test that infected local files raise VirusDetectedError."""
        from backend.api.features.store.exceptions import VirusDetectedError

        graph_exec_id = "test-exec-123"
        local_file = "infected.exe"
        file_content = b"malicious content"

        with (
            patch("backend.util.file.get_cloud_storage_handler") as mock_handler_getter,
            patch("backend.util.file.scan_content_safe") as mock_scan,
            patch("backend.util.file.Path") as mock_path_class,
        ):

            # Mock cloud storage handler - not a cloud path
            mock_handler = MagicMock()
            mock_handler.is_cloud_path.return_value = False
            mock_handler_getter.return_value = mock_handler

            # Mock virus scanner to detect virus
            mock_scan.side_effect = VirusDetectedError(
                "EICAR-Test-File", "File rejected due to virus detection"
            )

            # Mock file system operations
            mock_base_path = MagicMock()
            mock_target_path = MagicMock()
            mock_resolved_path = MagicMock()

            mock_path_class.return_value = mock_base_path
            mock_base_path.mkdir = MagicMock()
            mock_base_path.__truediv__ = MagicMock(return_value=mock_target_path)
            mock_target_path.resolve.return_value = mock_resolved_path
            mock_resolved_path.is_relative_to.return_value = True
            mock_resolved_path.is_file.return_value = True
            mock_resolved_path.read_bytes.return_value = file_content

            with pytest.raises(VirusDetectedError):
                await store_media_file(
                    file=MediaFileType(local_file),
                    execution_context=make_test_context(graph_exec_id=graph_exec_id),
                    return_format="for_local_processing",
                )


# ---------------------------------------------------------------------------
# is_media_file_ref
# ---------------------------------------------------------------------------


class TestIsMediaFileRef:
    def test_data_uri(self):
        assert is_media_file_ref("data:image/png;base64,iVBORw0KGg==") is True

    def test_workspace_uri(self):
        assert is_media_file_ref("workspace://abc123") is True

    def test_workspace_uri_with_mime(self):
        assert is_media_file_ref("workspace://abc123#image/png") is True

    def test_http_url(self):
        assert is_media_file_ref("http://example.com/image.png") is True

    def test_https_url(self):
        assert is_media_file_ref("https://example.com/image.png") is True

    def test_plain_text(self):
        assert is_media_file_ref("print('hello')") is False

    def test_local_path(self):
        assert is_media_file_ref("/tmp/file.txt") is False

    def test_empty_string(self):
        assert is_media_file_ref("") is False

    def test_filename(self):
        assert is_media_file_ref("image.png") is False


# ---------------------------------------------------------------------------
# parse_data_uri
# ---------------------------------------------------------------------------


class TestParseDataUri:
    def test_valid_png(self):
        result = parse_data_uri("data:image/png;base64,iVBORw0KGg==")
        assert result is not None
        mime, payload = result
        assert mime == "image/png"
        assert payload == "iVBORw0KGg=="

    def test_valid_text(self):
        result = parse_data_uri("data:text/plain;base64,SGVsbG8=")
        assert result is not None
        assert result[0] == "text/plain"
        assert result[1] == "SGVsbG8="

    def test_mime_case_normalized(self):
        result = parse_data_uri("data:IMAGE/PNG;base64,abc")
        assert result is not None
        assert result[0] == "image/png"

    def test_not_data_uri(self):
        assert parse_data_uri("workspace://abc123") is None

    def test_plain_text(self):
        assert parse_data_uri("hello world") is None

    def test_missing_base64(self):
        assert parse_data_uri("data:image/png;utf-8,abc") is None

    def test_empty_payload(self):
        result = parse_data_uri("data:image/png;base64,")
        assert result is not None
        assert result[1] == ""


def _decoded(_data: str) -> bytes:
    raise AssertionError("decoded")


# A file as a data URI, in each way its data may be written.
_DATA_FORMS: dict[str, Callable[[bytes], str]] = {
    "percent-encoded": lambda content: "data:," + quote(content),
    "every byte percent-encoded": lambda content: "data:,"
    + "".join(f"%{byte:02x}" for byte in content),
    "base64": lambda content: "data:;base64," + base64.b64encode(content).decode(),
    "base64 in lines": lambda content: "data:;base64,"
    + base64.encodebytes(content).decode().replace("\n", "\r\n"),
    "base64 in lines, percent-encoded": lambda content: "data:;base64,"
    + quote(base64.encodebytes(content), safe=""),
}


class TestDecodeDataUri:
    def test_plain_percent_encoded_and_default_mime(self):
        assert decode_data_uri("data:,Hello%20World%21") == (
            "text/plain",
            b"Hello World!",
        )
        assert decode_data_uri("data:text/csv,a%2Cb%0A1%2C2") == (
            "text/csv",
            b"a,b\n1,2",
        )

    def test_base64_with_parameters_and_missing_mime(self):
        assert decode_data_uri("data:text/plain;charset=utf-8;base64,SGVsbG8=") == (
            "text/plain",
            b"Hello",
        )
        assert decode_data_uri("data:;base64,SGVsbG8=") == ("text/plain", b"Hello")

    def test_invalid_returns_none(self):
        assert decode_data_uri("https://example.com") is None
        assert decode_data_uri("data:text/plain") is None

    @pytest.mark.parametrize("form", _DATA_FORMS)
    def test_a_file_at_the_size_limit_is_decoded_and_one_over_it_is_not(self, form):
        for size in (0, 1, 2, 3, 4, 100, 3_000):
            content = os.urandom(size)
            uri = _DATA_FORMS[form](content)

            assert decode_data_uri(uri, max_bytes=size) == ("text/plain", content)
            if size:
                with pytest.raises(ValueError, match="File too large"):
                    decode_data_uri(uri, max_bytes=size - 1)

    @pytest.mark.parametrize("form", _DATA_FORMS)
    def test_a_file_well_over_the_limit_is_refused_before_it_is_decoded(
        self, form, monkeypatch
    ):
        uri = _DATA_FORMS[form](b"x" * 3_000)
        monkeypatch.setattr("backend.util.file.unquote_to_bytes", _decoded)

        with pytest.raises(ValueError, match="File too large: over 2000 bytes"):
            decode_data_uri(uri, max_bytes=2_000)
        with pytest.raises(AssertionError, match="decoded"):
            decode_data_uri(uri)

    @pytest.mark.asyncio
    async def test_a_run_refuses_a_file_over_the_limit_before_decoding_it(
        self, exec_files: Path, monkeypatch
    ):
        monkeypatch.setattr("backend.util.file.MAX_FILE_SIZE_BYTES", 2_000)
        monkeypatch.setattr("backend.util.file.unquote_to_bytes", _decoded)

        with pytest.raises(ValueError, match="File too large"):
            await store_media_file(
                file=MediaFileType(_DATA_FORMS["base64"](b"x" * 3_000)),
                execution_context=ExecutionContext(
                    user_id="u1", graph_exec_id="exec-1"
                ),
                return_format="for_local_processing",
            )

    @pytest.mark.parametrize(
        "text", ["data:\n  names: a,b", "data: one, two", "data: a/b, c", "data:x;y,z"]
    )
    def test_other_text_that_starts_with_data_is_not_a_uri(self, text: str):
        assert decode_data_uri(text) is None
        assert get_mime_type(text) == "application/octet-stream"

    @pytest.mark.parametrize(
        "uri, mime_type",
        [
            ("data:Image/PNG;base64,AA==", "image/png"),
            ("data:text/csv,a", "text/csv"),
            ("data:,a", "text/plain"),
        ],
    )
    def test_the_media_type_is_read_without_the_data(self, uri: str, mime_type: str):
        assert get_mime_type(uri) == mime_type

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "uri, stored, extension",
        [
            ("data:text/csv,a%2Cb", b"a,b", ".csv"),
            ("data:text/plain;charset=utf-8;base64,SGVsbG8=", b"Hello", ".txt"),
            ("data:;base64,SGVsbG8=", b"Hello", ".txt"),
        ],
    )
    async def test_each_form_is_scanned_and_stored(
        self, exec_files: Path, uri: str, stored: bytes, extension: str
    ):
        handler = MagicMock(is_cloud_path=MagicMock(return_value=False))
        with (
            patch(
                "backend.util.file.get_cloud_storage_handler",
                AsyncMock(return_value=handler),
            ),
            patch("backend.util.file.scan_content_safe", AsyncMock()) as scan,
        ):
            result = await store_media_file(
                MediaFileType(uri),
                ExecutionContext(user_id="user-1", graph_exec_id="exec-1"),
                return_format="for_local_processing",
            )

        assert scan.await_args.args == (stored,)
        path = Path(get_exec_file_path("exec-1", result))
        assert (path.suffix, path.read_bytes()) == (extension, stored)


# ---------------------------------------------------------------------------
# resolve_media_content
# ---------------------------------------------------------------------------


@pytest.fixture
async def media_site(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[str]:
    """A site that answers ``/<status>`` with that status and an error page. Its
    reason repeats the address it was asked for."""

    async def answer(request: web.Request) -> web.Response:
        status = int(request.match_info["status"])
        return web.Response(
            status=status,
            reason=f"Use a listed size, not {request.url}",
            text="<!DOCTYPE html>",
        )

    app = web.Application()
    app.router.add_get("/{status}", answer)
    async with TestServer(app, host="127.0.0.1") as server:
        site = f"http://127.0.0.1:{server.port}"
        monkeypatch.setattr(
            file_module, "Requests", partial(Requests, trusted_origins=[site])
        )
        yield site


async def _run_with_media(url: str) -> None:
    """Run a real block on a media URL, as a workflow does."""
    block = FileStoreBlock()
    context = make_test_context()
    async for _ in block.execute(
        {"file_in": url}, execution_context=context, graph_exec_id="e", user_id="u"
    ):
        pass


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status, login, rest",
    [
        (400, "", "?sig=secret"),
        (403, "", "#token=secret"),
        (404, "", "?sig=secret#token=secret"),
        (429, "", ""),
        (401, "user:secret@", ""),
    ],
)
async def test_a_media_url_its_site_refuses_is_a_bad_input(
    media_site, status: int, login: str, rest: str
):
    address = f"{media_site}/{status}"
    with pytest.raises(BlockExecutionError) as failed:
        await _run_with_media(address.replace("://", f"://{login}") + rest)

    shown = address.replace("://", "://[REDACTED]@") if login else address
    assert (
        f"Could not download the file from {shown}: "
        f"HTTP {status} Error: Use a listed size, not {address}" in str(failed.value)
    )
    assert "DOCTYPE" not in str(failed.value)
    assert "secret" not in str(failed.value)


@pytest.mark.asyncio
async def test_a_site_that_is_down_stays_an_unknown_error(media_site):
    with pytest.raises(BlockUnknownError, match="HTTP 503"):
        await _run_with_media(f"{media_site}/503")


class TestResolveMediaContent:
    @pytest.mark.asyncio
    async def test_plain_text_passthrough(self):
        """Plain text content (not a media ref) passes through unchanged."""
        ctx = make_test_context()
        result = await resolve_media_content(
            MediaFileType("print('hello')"),
            ctx,
            return_format="for_external_api",
        )
        assert result == "print('hello')"

    @pytest.mark.asyncio
    async def test_empty_string_passthrough(self):
        """Empty string passes through unchanged."""
        ctx = make_test_context()
        result = await resolve_media_content(
            MediaFileType(""),
            ctx,
            return_format="for_external_api",
        )
        assert result == ""

    @pytest.mark.asyncio
    async def test_media_ref_delegates_to_store(self):
        """Media references are resolved via store_media_file."""
        ctx = make_test_context()
        with patch(
            "backend.util.file.store_media_file",
            new=AsyncMock(return_value=MediaFileType("data:image/png;base64,abc")),
        ) as mock_store:
            result = await resolve_media_content(
                MediaFileType("workspace://img123"),
                ctx,
                return_format="for_external_api",
            )
        assert result == "data:image/png;base64,abc"
        mock_store.assert_called_once_with(
            MediaFileType("workspace://img123"),
            ctx,
            return_format="for_external_api",
        )

    @pytest.mark.asyncio
    async def test_data_uri_delegates_to_store(self):
        """Data URIs are also resolved via store_media_file."""
        ctx = make_test_context()
        data_uri = "data:image/png;base64,iVBORw0KGg=="
        with patch(
            "backend.util.file.store_media_file",
            new=AsyncMock(return_value=MediaFileType(data_uri)),
        ) as mock_store:
            result = await resolve_media_content(
                MediaFileType(data_uri),
                ctx,
                return_format="for_external_api",
            )
        assert result == data_uri
        mock_store.assert_called_once()

    @pytest.mark.asyncio
    async def test_https_url_delegates_to_store(self):
        """HTTPS URLs are resolved via store_media_file."""
        ctx = make_test_context()
        with patch(
            "backend.util.file.store_media_file",
            new=AsyncMock(return_value=MediaFileType("data:image/png;base64,abc")),
        ) as mock_store:
            result = await resolve_media_content(
                MediaFileType("https://example.com/image.png"),
                ctx,
                return_format="for_local_processing",
            )
        assert result == "data:image/png;base64,abc"
        mock_store.assert_called_once_with(
            MediaFileType("https://example.com/image.png"),
            ctx,
            return_format="for_local_processing",
        )


# ---------------------------------------------------------------------------
# store_media_file: expert-attributed runs
# ---------------------------------------------------------------------------


class TestStoreMediaFileExpertScope:
    """Blocks an expert runs from its chat resolve ``workspace://`` refs inside
    the expert's own conversations only; session-less and owner runs keep the
    full workspace."""

    @pytest.mark.asyncio
    async def test_expert_run_confines_workspace_refs_to_the_expert(self):
        ctx = ExecutionContext(
            user_id="user-1",
            graph_exec_id="exec-1",
            workspace_id="ws-1",
            session_id="sess-1",
            expert_id="expert-a",
        )
        scope = WorkspaceScope(expert_id="expert-a", session_ids=["older"])
        db = MagicMock()
        db.resolve_expert_workspace_scope = AsyncMock(return_value=scope)
        manager = MagicMock()
        manager.read_file_by_id = AsyncMock(
            side_effect=WorkspaceAccessDeniedError("denied")
        )
        with (
            patch(
                "backend.util.file.get_cloud_storage_handler",
                new=AsyncMock(return_value=MagicMock()),
            ),
            patch("backend.data.db_accessors.workspace_db", return_value=db),
            patch(
                "backend.util.workspace.WorkspaceManager", return_value=manager
            ) as manager_cls,
            pytest.raises(WorkspaceAccessDeniedError),
        ):
            await store_media_file(
                MediaFileType("workspace://foreign-file"),
                ctx,
                return_format="for_local_processing",
            )

        db.resolve_expert_workspace_scope.assert_awaited_once_with("user-1", "expert-a")
        manager_cls.assert_called_once_with(
            "user-1",
            "ws-1",
            "sess-1",
            organization_id=None,
            team_id=None,
            execution_id=None,
            access="execute",
            scope=scope.with_session("sess-1"),
        )

    @pytest.mark.asyncio
    async def test_expert_run_without_a_session_keeps_the_full_workspace(self):
        """Scheduled, webhook and preset runs of an expert's workflow have no
        chat session and write at the workspace root, so they stay unscoped."""
        ctx = ExecutionContext(
            user_id="user-1",
            graph_exec_id="exec-1",
            workspace_id="ws-1",
            expert_id="expert-a",
        )
        manager = MagicMock()
        manager.read_file_by_id = AsyncMock(side_effect=RuntimeError("stop"))
        with (
            patch(
                "backend.util.file.get_cloud_storage_handler",
                new=AsyncMock(return_value=MagicMock()),
            ),
            patch("backend.data.db_accessors.workspace_db") as workspace_db,
            patch(
                "backend.util.workspace.WorkspaceManager", return_value=manager
            ) as manager_cls,
            pytest.raises(RuntimeError, match="stop"),
        ):
            await store_media_file(
                MediaFileType("workspace://any-file"),
                ctx,
                return_format="for_local_processing",
            )

        workspace_db.assert_not_called()
        manager_cls.assert_called_once_with(
            "user-1",
            "ws-1",
            None,
            organization_id=None,
            team_id=None,
            execution_id="exec-1",
            access="execute",
            scope=None,
        )

    @pytest.mark.asyncio
    async def test_owner_run_keeps_the_full_workspace(self):
        ctx = ExecutionContext(
            user_id="user-1",
            graph_exec_id="exec-1",
            workspace_id="ws-1",
            session_id="sess-1",
        )
        manager = MagicMock()
        manager.read_file_by_id = AsyncMock(side_effect=RuntimeError("stop"))
        with (
            patch(
                "backend.util.file.get_cloud_storage_handler",
                new=AsyncMock(return_value=MagicMock()),
            ),
            patch("backend.data.db_accessors.workspace_db") as workspace_db,
            patch(
                "backend.util.workspace.WorkspaceManager", return_value=manager
            ) as manager_cls,
            pytest.raises(RuntimeError, match="stop"),
        ):
            await store_media_file(
                MediaFileType("workspace://any-file"),
                ctx,
                return_format="for_local_processing",
            )

        workspace_db.assert_not_called()
        manager_cls.assert_called_once_with(
            "user-1",
            "ws-1",
            "sess-1",
            organization_id=None,
            team_id=None,
            execution_id=None,
            access="execute",
            scope=None,
        )
