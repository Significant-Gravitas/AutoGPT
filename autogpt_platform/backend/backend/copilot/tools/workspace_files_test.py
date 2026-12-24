"""Tests for workspace file tool helpers and path validation."""

import base64
import json
import os
import shutil
from datetime import UTC, datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.features.store.exceptions import VirusScanError
from backend.copilot import db as copilot_db
from backend.copilot.context import SDK_PROJECTS_DIR, _current_project_dir
from backend.copilot.google_data_redaction import GOOGLE_DATA_METADATA_KEY
from backend.copilot.response_model import StreamToolOutputAvailable
from backend.copilot.tools._test_data import make_session, setup_test_data
from backend.copilot.tools.models import ErrorResponse
from backend.copilot.tools.workdir import validate_ephemeral_path
from backend.copilot.tools.workspace_files import (
    DeleteWorkspaceFileTool,
    ListWorkspaceFilesTool,
    ReadWorkspaceFileTool,
    WorkspaceDeleteResponse,
    WorkspaceFileContentResponse,
    WorkspaceFileListResponse,
    WorkspaceWriteResponse,
    WriteWorkspaceFileTool,
    _read_local_tool_result,
    _resolve_file,
    _resolve_write_content,
)
from backend.data.workspace import WorkspaceFile

# Re-export so pytest discovers the session-scoped fixture
setup_test_data = setup_test_data


async def _make_persisted_session(user_id: str):
    session = make_session(user_id)
    await copilot_db.create_chat_session(
        session.session_id,
        user_id,
        organization_id=session.organization_id,
        team_id=session.team_id,
        metadata=session.metadata,
    )
    return session


# We need to mock make_session_path to return a known temp dir for tests.
# The real one uses WORKSPACE_PREFIX = "/tmp/copilot-"


@pytest.fixture
def ephemeral_dir(tmp_path, monkeypatch):
    """Create a temp dir that acts as the ephemeral session directory."""
    session_dir = tmp_path / "copilot-test-session"
    session_dir.mkdir()

    monkeypatch.setattr(
        "backend.copilot.tools.workdir.make_session_path",
        lambda session_id: str(session_dir),
    )
    return session_dir


# ---------------------------------------------------------------------------
# validate_ephemeral_path
# ---------------------------------------------------------------------------


class TestValidateEphemeralPath:
    def test_path_longer_than_any_host_path_is_refused_unresolved(
        self, ephemeral_dir, mocker
    ):
        realpath = mocker.patch("backend.copilot.tools.workdir.os.path.realpath")
        deep = str(ephemeral_dir) + "/a" * 2_100

        result = validate_ephemeral_path(deep, param_name="test", session_id="s1")

        assert isinstance(result, ErrorResponse)
        realpath.assert_not_called()

    def test_valid_path(self, ephemeral_dir):
        target = ephemeral_dir / "file.txt"
        target.touch()
        result = validate_ephemeral_path(
            str(target), param_name="test", session_id="s1"
        )
        assert isinstance(result, str)
        assert result == os.path.realpath(str(target))

    def test_path_traversal_rejected(self, ephemeral_dir):
        evil_path = str(ephemeral_dir / ".." / "etc" / "passwd")
        result = validate_ephemeral_path(evil_path, param_name="test", session_id="s1")
        # Should return ErrorResponse
        from backend.copilot.tools.models import ErrorResponse

        assert isinstance(result, ErrorResponse)

    def test_different_session_rejected(self, ephemeral_dir, tmp_path):
        other_dir = tmp_path / "copilot-evil-session"
        other_dir.mkdir()
        target = other_dir / "steal.txt"
        target.touch()
        result = validate_ephemeral_path(
            str(target), param_name="test", session_id="s1"
        )
        from backend.copilot.tools.models import ErrorResponse

        assert isinstance(result, ErrorResponse)

    def test_symlink_escape_rejected(self, ephemeral_dir, tmp_path):
        """Symlink inside session dir pointing outside should be rejected."""
        outside_file = tmp_path / "secret.txt"
        outside_file.write_text("secret")
        symlink = ephemeral_dir / "link.txt"
        symlink.symlink_to(outside_file)
        result = validate_ephemeral_path(
            str(symlink), param_name="test", session_id="s1"
        )
        from backend.copilot.tools.models import ErrorResponse

        assert isinstance(result, ErrorResponse)

    def test_nested_path_valid(self, ephemeral_dir):
        nested = ephemeral_dir / "subdir" / "deep"
        nested.mkdir(parents=True)
        target = nested / "data.csv"
        target.touch()
        result = validate_ephemeral_path(
            str(target), param_name="test", session_id="s1"
        )
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# _resolve_write_content
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
class TestResolveWriteContent:
    async def test_no_sources_returns_error(self):
        from backend.copilot.tools.models import ErrorResponse

        result = await _resolve_write_content(None, None, None, "s1")
        assert isinstance(result, ErrorResponse)

    async def test_multiple_sources_returns_error(self):
        from backend.copilot.tools.models import ErrorResponse

        result = await _resolve_write_content("text", "b64data", None, "s1")
        assert isinstance(result, ErrorResponse)

    async def test_plain_text_content(self):
        result = await _resolve_write_content("hello world", None, None, "s1")
        assert result == b"hello world"

    async def test_base64_content(self):
        raw = b"binary data"
        b64 = base64.b64encode(raw).decode()
        result = await _resolve_write_content(None, b64, None, "s1")
        assert result == raw

    async def test_invalid_base64_returns_error(self):
        from backend.copilot.tools.models import ErrorResponse

        result = await _resolve_write_content(None, "not-valid-b64!!!", None, "s1")
        assert isinstance(result, ErrorResponse)
        assert "base64" in result.message.lower()

    async def test_source_path(self, ephemeral_dir):
        target = ephemeral_dir / "input.txt"
        target.write_bytes(b"file content")
        result = await _resolve_write_content(None, None, str(target), "s1")
        assert result == b"file content"

    async def test_source_path_is_read_only_past_the_size_limit(self, ephemeral_dir):
        big = ephemeral_dir / "big.bin"
        big.touch()
        os.truncate(big, 3 * 1024 * 1024)
        with patch("backend.copilot.tools.workspace_files._MAX_FILE_SIZE_MB", 1):
            result = await _resolve_write_content(None, None, str(big), "s1")
        assert isinstance(result, bytes)
        assert len(result) == 1024 * 1024 + 1

    async def test_sandbox_source_path_is_read_only_past_the_size_limit(self):
        sandbox = MagicMock()
        read = AsyncMock(return_value=b"x")
        with (
            patch("backend.copilot.tools.workspace_files._MAX_FILE_SIZE_MB", 1),
            patch(
                "backend.copilot.tools.workspace_files.get_current_sandbox",
                return_value=sandbox,
            ),
            patch(
                "backend.copilot.tools.workspace_files.resolve_sandbox_path_or_error",
                return_value="/home/user/big.bin",
            ),
            patch("backend.copilot.tools.workspace_files.read_sandbox_file", read),
        ):
            result = await _resolve_write_content(None, None, "big.bin", "s1")
        assert result == b"x"
        read.assert_awaited_once_with(sandbox, "/home/user/big.bin", 1024 * 1024)

    async def test_source_path_not_found(self, ephemeral_dir):
        from backend.copilot.tools.models import ErrorResponse

        missing = str(ephemeral_dir / "nope.txt")
        result = await _resolve_write_content(None, None, missing, "s1")
        assert isinstance(result, ErrorResponse)

    async def test_source_path_outside_ephemeral(self, ephemeral_dir, tmp_path):
        from backend.copilot.tools.models import ErrorResponse

        outside = tmp_path / "outside.txt"
        outside.write_text("nope")
        result = await _resolve_write_content(None, None, str(outside), "s1")
        assert isinstance(result, ErrorResponse)

    async def test_empty_string_sources_treated_as_none(self):
        from backend.copilot.tools.models import ErrorResponse

        # All empty strings → same as no sources
        result = await _resolve_write_content("", "", "", "s1")
        assert isinstance(result, ErrorResponse)

    async def test_empty_string_source_path_with_text(self):
        # source_path="" should be normalised to None, so only content counts
        result = await _resolve_write_content("hello", "", "", "s1")
        assert result == b"hello"


# ---------------------------------------------------------------------------
# E2E: workspace file tool round-trip (write → list → read → delete)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
async def test_workspace_file_round_trip(setup_test_data):
    """E2E: write a file, list it, read it back (with save_to_path), then delete it."""
    user = setup_test_data["user"]
    session = await _make_persisted_session(user.id)
    session_id = session.session_id

    # ---- Write ----
    write_tool = WriteWorkspaceFileTool()
    write_resp = await write_tool._execute(
        user_id=user.id,
        session=session,
        filename="test_round_trip.txt",
        content="Hello from e2e test!",
    )
    assert isinstance(write_resp, WorkspaceWriteResponse), write_resp.message
    file_id = write_resp.file_id

    # ---- List ----
    list_tool = ListWorkspaceFilesTool()
    list_resp = await list_tool._execute(user_id=user.id, session=session)
    assert isinstance(list_resp, WorkspaceFileListResponse), list_resp.message
    assert any(f.file_id == file_id for f in list_resp.files)

    # ---- Read (inline) ----
    read_tool = ReadWorkspaceFileTool()
    read_resp = await read_tool._execute(
        user_id=user.id, session=session, file_id=file_id
    )
    from backend.copilot.tools.workspace_files import WorkspaceFileContentResponse

    assert isinstance(read_resp, WorkspaceFileContentResponse), read_resp.message
    decoded = read_resp.content
    assert decoded == "Hello from e2e test!"

    # ---- Read with save_to_path ----
    from backend.copilot.tools.sandbox import make_session_path

    ephemeral_dir = make_session_path(session_id)
    os.makedirs(ephemeral_dir, exist_ok=True)
    save_path = os.path.join(ephemeral_dir, "saved_copy.txt")

    read_resp2 = await read_tool._execute(
        user_id=user.id, session=session, file_id=file_id, save_to_path=save_path
    )
    assert not isinstance(read_resp2, type(None))
    assert os.path.exists(save_path)
    with open(save_path) as f:
        assert f.read() == "Hello from e2e test!"

    # ---- Delete ----
    delete_tool = DeleteWorkspaceFileTool()
    del_resp = await delete_tool._execute(
        user_id=user.id, session=session, file_id=file_id
    )
    assert isinstance(del_resp, WorkspaceDeleteResponse), del_resp.message
    assert del_resp.success is True

    # Verify file is gone
    list_resp2 = await list_tool._execute(user_id=user.id, session=session)
    assert isinstance(list_resp2, WorkspaceFileListResponse)
    assert not any(f.file_id == file_id for f in list_resp2.files)


# ---------------------------------------------------------------------------
# Ranged reads (offset / length)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
async def test_read_workspace_file_with_offset_and_length(setup_test_data):
    """Read a slice of a text file using offset and length."""
    user = setup_test_data["user"]
    session = await _make_persisted_session(user.id)

    # Write a known-content file
    content = "ABCDEFGHIJKLMNOPQRSTUVWXYZ" * 100  # 2600 chars
    write_tool = WriteWorkspaceFileTool()
    write_resp = await write_tool._execute(
        user_id=user.id,
        session=session,
        filename="ranged_test.txt",
        content=content,
    )
    assert isinstance(write_resp, WorkspaceWriteResponse), write_resp.message
    file_id = write_resp.file_id

    from backend.copilot.tools.workspace_files import WorkspaceFileContentResponse

    read_tool = ReadWorkspaceFileTool()

    # Read with offset=100, length=50
    resp = await read_tool._execute(
        user_id=user.id, session=session, file_id=file_id, offset=100, length=50
    )
    assert isinstance(resp, WorkspaceFileContentResponse), resp.message
    decoded = resp.content
    assert decoded == content[100:150]
    assert "100" in resp.message
    assert "2,600" in resp.message  # total chars (comma-formatted)

    # Read with offset only (no length) — returns from offset to end
    resp2 = await read_tool._execute(
        user_id=user.id, session=session, file_id=file_id, offset=2500
    )
    assert isinstance(resp2, WorkspaceFileContentResponse)
    decoded2 = resp2.content
    assert decoded2 == content[2500:]
    assert len(decoded2) == 100

    # Read with offset beyond file length — returns empty string
    resp3 = await read_tool._execute(
        user_id=user.id, session=session, file_id=file_id, offset=9999, length=10
    )
    assert isinstance(resp3, WorkspaceFileContentResponse)
    decoded3 = resp3.content
    assert decoded3 == ""

    # Cleanup
    delete_tool = DeleteWorkspaceFileTool()
    await delete_tool._execute(user_id=user.id, session=session, file_id=file_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_write_workspace_file_source_path(setup_test_data):
    """E2E: write a file from ephemeral source_path to workspace."""
    user = setup_test_data["user"]
    session = await _make_persisted_session(user.id)
    session_id = session.session_id

    # Create a file in the ephemeral dir
    from backend.copilot.tools.sandbox import make_session_path

    ephemeral_dir = make_session_path(session_id)
    os.makedirs(ephemeral_dir, exist_ok=True)
    source = os.path.join(ephemeral_dir, "generated_output.csv")
    with open(source, "w") as f:
        f.write("col1,col2\n1,2\n")

    write_tool = WriteWorkspaceFileTool()
    write_resp = await write_tool._execute(
        user_id=user.id,
        session=session,
        filename="output.csv",
        source_path=source,
    )
    assert isinstance(write_resp, WorkspaceWriteResponse), write_resp.message

    # Clean up
    delete_tool = DeleteWorkspaceFileTool()
    await delete_tool._execute(
        user_id=user.id, session=session, file_id=write_resp.file_id
    )


# ---------------------------------------------------------------------------
# _read_local_tool_result — local disk fallback for SDK tool-result files
# ---------------------------------------------------------------------------

_CONV_UUID = "a1b2c3d4-e5f6-7890-abcd-ef1234567890"


class TestReadLocalToolResult:
    """Tests for _read_local_tool_result (local disk fallback)."""

    def _make_tool_result(self, encoded: str, filename: str, content: bytes) -> str:
        """Create a tool-results file and return its path."""
        tool_dir = os.path.join(SDK_PROJECTS_DIR, encoded, _CONV_UUID, "tool-results")
        os.makedirs(tool_dir, exist_ok=True)
        filepath = os.path.join(tool_dir, filename)
        with open(filepath, "wb") as f:
            f.write(content)
        return filepath

    def _cleanup(self, encoded: str) -> None:
        shutil.rmtree(os.path.join(SDK_PROJECTS_DIR, encoded), ignore_errors=True)

    def test_read_text_file(self):
        """Read a UTF-8 text tool-result file."""
        encoded = "-tmp-copilot-local-read-text"
        path = self._make_tool_result(encoded, "output.txt", b"hello world")
        token = _current_project_dir.set(encoded)
        try:
            result = _read_local_tool_result(path, 0, None, "s1")
            assert isinstance(result, WorkspaceFileContentResponse)
            decoded = result.content
            assert decoded == "hello world"
            assert "text/plain" in result.mime_type
        finally:
            _current_project_dir.reset(token)
            self._cleanup(encoded)

    def test_read_text_with_offset(self):
        """Read a slice of a text file using char_offset and char_length."""
        encoded = "-tmp-copilot-local-read-offset"
        path = self._make_tool_result(encoded, "data.txt", b"ABCDEFGHIJ")
        token = _current_project_dir.set(encoded)
        try:
            result = _read_local_tool_result(path, 3, 4, "s1")
            assert isinstance(result, WorkspaceFileContentResponse)
            decoded = result.content
            assert decoded == "DEFG"
        finally:
            _current_project_dir.reset(token)
            self._cleanup(encoded)

    def test_read_binary_file(self):
        """Binary files are returned as raw base64."""
        encoded = "-tmp-copilot-local-read-binary"
        binary_data = bytes(range(256))
        path = self._make_tool_result(encoded, "image.png", binary_data)
        token = _current_project_dir.set(encoded)
        try:
            result = _read_local_tool_result(path, 0, None, "s1")
            assert isinstance(result, WorkspaceFileContentResponse)
            assert result.content is None and result.content_base64 is not None
            decoded = base64.b64decode(result.content_base64)
            assert decoded == binary_data
            assert "binary" in result.message
        finally:
            _current_project_dir.reset(token)
            self._cleanup(encoded)

    def test_disallowed_path_rejected(self):
        """Paths not under allowed directories are rejected."""
        result = _read_local_tool_result("/etc/passwd", 0, None, "s1")
        assert isinstance(result, ErrorResponse)
        assert "not allowed" in result.message.lower()

    def test_file_not_found(self):
        """Missing files return an error."""
        encoded = "-tmp-copilot-local-read-missing"
        tool_dir = os.path.join(SDK_PROJECTS_DIR, encoded, _CONV_UUID, "tool-results")
        os.makedirs(tool_dir, exist_ok=True)
        path = os.path.join(tool_dir, "nope.txt")
        token = _current_project_dir.set(encoded)
        try:
            result = _read_local_tool_result(path, 0, None, "s1")
            assert isinstance(result, ErrorResponse)
            assert "not found" in result.message.lower()
        finally:
            _current_project_dir.reset(token)
            self._cleanup(encoded)

    def test_file_too_large(self, monkeypatch):
        """Files exceeding the size limit are rejected."""
        encoded = "-tmp-copilot-local-read-large"
        # A small file, with the cap lowered below its size
        path = self._make_tool_result(encoded, "big.txt", b"small")
        token = _current_project_dir.set(encoded)
        monkeypatch.setattr(
            "backend.copilot.tools.workspace_files._MAX_LOCAL_TOOL_RESULT_BYTES", 4
        )
        try:
            result = _read_local_tool_result(path, 0, None, "s1")
            assert isinstance(result, ErrorResponse)
            assert "too large" in result.message.lower()
        finally:
            _current_project_dir.reset(token)
            self._cleanup(encoded)

    def test_offset_beyond_file_length(self):
        """Offset past end-of-file returns empty content."""
        encoded = "-tmp-copilot-local-read-past-eof"
        path = self._make_tool_result(encoded, "short.txt", b"abc")
        token = _current_project_dir.set(encoded)
        try:
            result = _read_local_tool_result(path, 999, 10, "s1")
            assert isinstance(result, WorkspaceFileContentResponse)
            decoded = result.content
            assert decoded == ""
        finally:
            _current_project_dir.reset(token)
            self._cleanup(encoded)

    def test_zero_length_read(self):
        """Requesting zero characters returns empty content."""
        encoded = "-tmp-copilot-local-read-zero-len"
        path = self._make_tool_result(encoded, "data.txt", b"ABCDEF")
        token = _current_project_dir.set(encoded)
        try:
            result = _read_local_tool_result(path, 2, 0, "s1")
            assert isinstance(result, WorkspaceFileContentResponse)
            decoded = result.content
            assert decoded == ""
        finally:
            _current_project_dir.reset(token)
            self._cleanup(encoded)

    def test_mime_type_from_json_extension(self):
        """JSON files get application/json MIME type, not hardcoded text/plain."""
        encoded = "-tmp-copilot-local-read-json"
        path = self._make_tool_result(encoded, "result.json", b'{"key": "value"}')
        token = _current_project_dir.set(encoded)
        try:
            result = _read_local_tool_result(path, 0, None, "s1")
            assert isinstance(result, WorkspaceFileContentResponse)
            assert result.mime_type == "application/json"
        finally:
            _current_project_dir.reset(token)
            self._cleanup(encoded)

    def test_mime_type_from_png_extension(self):
        """Binary .png files get image/png MIME type via mimetypes."""
        encoded = "-tmp-copilot-local-read-png-mime"
        binary_data = bytes(range(256))
        path = self._make_tool_result(encoded, "chart.png", binary_data)
        token = _current_project_dir.set(encoded)
        try:
            result = _read_local_tool_result(path, 0, None, "s1")
            assert isinstance(result, WorkspaceFileContentResponse)
            assert result.mime_type == "image/png"
        finally:
            _current_project_dir.reset(token)
            self._cleanup(encoded)

    def test_explicit_sdk_cwd_parameter(self):
        """The sdk_cwd parameter overrides get_sdk_cwd() for path validation."""
        encoded = "-tmp-copilot-local-read-sdkcwd"
        path = self._make_tool_result(encoded, "out.txt", b"content")
        token = _current_project_dir.set(encoded)
        try:
            # Pass sdk_cwd explicitly — should still succeed because the path
            # is under SDK_PROJECTS_DIR which is always allowed.
            result = _read_local_tool_result(
                path, 0, None, "s1", sdk_cwd="/tmp/copilot-test"
            )
            assert isinstance(result, WorkspaceFileContentResponse)
            decoded = result.content
            assert decoded == "content"
        finally:
            _current_project_dir.reset(token)
            self._cleanup(encoded)

    def test_offset_with_no_length_reads_to_end(self):
        """When char_length is None, read from offset to end of file."""
        encoded = "-tmp-copilot-local-read-offset-noLen"
        path = self._make_tool_result(encoded, "data.txt", b"0123456789")
        token = _current_project_dir.set(encoded)
        try:
            result = _read_local_tool_result(path, 5, None, "s1")
            assert isinstance(result, WorkspaceFileContentResponse)
            decoded = result.content
            assert decoded == "56789"
        finally:
            _current_project_dir.reset(token)
            self._cleanup(encoded)


# ---------------------------------------------------------------------------
# ReadWorkspaceFileTool fallback to _read_local_tool_result
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
async def test_read_workspace_file_falls_back_to_local_tool_result(setup_test_data):
    """When _resolve_file returns ErrorResponse for an allowed local path,
    ReadWorkspaceFileTool should fall back to _read_local_tool_result."""
    user = setup_test_data["user"]
    session = await _make_persisted_session(user.id)

    # Create a real tool-result file on disk so the fallback can read it.
    encoded = "-tmp-copilot-fallback-test"
    conv_uuid = "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"
    tool_dir = os.path.join(SDK_PROJECTS_DIR, encoded, conv_uuid, "tool-results")
    os.makedirs(tool_dir, exist_ok=True)
    filepath = os.path.join(tool_dir, "result.txt")
    with open(filepath, "w") as f:
        f.write("fallback content")

    token = _current_project_dir.set(encoded)
    try:
        # Mock _resolve_file to return an ErrorResponse (simulating "file not
        # found in workspace") so the fallback branch is exercised.
        mock_resolve = AsyncMock(
            return_value=ErrorResponse(
                message="File not found at path: result.txt",
                session_id=session.session_id,
            )
        )
        with patch("backend.copilot.tools.workspace_files._resolve_file", mock_resolve):
            read_tool = ReadWorkspaceFileTool()
            result = await read_tool._execute(
                user_id=user.id,
                session=session,
                path=filepath,
            )

        # Should have fallen back to _read_local_tool_result and succeeded.
        assert isinstance(result, WorkspaceFileContentResponse), (
            f"Expected fallback to local read, got {type(result).__name__}: "
            f"{getattr(result, 'message', '')}"
        )
        decoded = result.content
        assert decoded == "fallback content"
        mock_resolve.assert_awaited_once()
    finally:
        _current_project_dir.reset(token)
        shutil.rmtree(os.path.join(SDK_PROJECTS_DIR, encoded), ignore_errors=True)


@pytest.mark.asyncio(loop_scope="session")
async def test_read_workspace_file_no_fallback_when_resolve_succeeds(setup_test_data):
    """When _resolve_file succeeds, the local-disk fallback must NOT be invoked."""
    user = setup_test_data["user"]
    session = await _make_persisted_session(user.id)

    fake_file_id = "fake-file-id-001"
    fake_content = b"workspace content"

    # Build a minimal file_info stub that the tool's happy-path needs.
    class _FakeFileInfo:
        id = fake_file_id
        name = "result.json"
        path = "/result.json"
        mime_type = "text/plain"
        size_bytes = len(fake_content)

        def __init__(self) -> None:
            self.metadata: dict = {}

    mock_resolve = AsyncMock(return_value=(fake_file_id, _FakeFileInfo()))

    mock_manager = AsyncMock()
    mock_manager.read_file_by_id = AsyncMock(return_value=fake_content)

    with (
        patch("backend.copilot.tools.workspace_files._resolve_file", mock_resolve),
        patch(
            "backend.copilot.tools.workspace_files.get_workspace_manager",
            AsyncMock(return_value=mock_manager),
        ),
        patch(
            "backend.copilot.tools.workspace_files._read_local_tool_result"
        ) as patched_local,
    ):
        read_tool = ReadWorkspaceFileTool()
        result = await read_tool._execute(
            user_id=user.id,
            session=session,
            file_id=fake_file_id,
        )

    # Fallback must not have been called.
    patched_local.assert_not_called()
    # Normal workspace path must have produced a content response.
    assert isinstance(result, WorkspaceFileContentResponse)
    assert result.content == fake_content.decode()
    assert result.content_base64 is None


@pytest.mark.asyncio(loop_scope="session")
async def test_read_workspace_file_redirects_sdk_tool_result_shorthand(
    setup_test_data,
):
    """A shorthand SDK path (``tool-outputs/<id>.json``) that doesn't
    resolve in cloud workspace and doesn't exist on disk must return the
    redirect hint pointing at ``read_tool_result`` / ``@@agptfile``
    rather than the generic ``Path not allowed``."""
    user = setup_test_data["user"]
    session = await _make_persisted_session(user.id)

    mock_resolve = AsyncMock(
        return_value=ErrorResponse(
            message="Path not allowed",
            session_id=session.session_id,
        )
    )
    with patch("backend.copilot.tools.workspace_files._resolve_file", mock_resolve):
        read_tool = ReadWorkspaceFileTool()
        result = await read_tool._execute(
            user_id=user.id,
            session=session,
            path="tool-outputs/toolu_abc.json",
        )

    assert isinstance(result, ErrorResponse)
    assert "read_tool_result" in result.message
    assert "@@agptfile" in result.message


# ---------------------------------------------------------------------------
# WriteWorkspaceFileTool exception handling (quota, virus, scan errors)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio(loop_scope="session")
class TestWriteWorkspaceFileToolWorkingFiles:
    """The write reports what the workspace marked, for the activity log."""

    async def _write(self, filename: str, is_internal: bool):
        session = make_session("user-1")
        record = WorkspaceFile(
            id="file-1",
            workspace_id="ws-1",
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            name=filename,
            path=f"/sessions/{session.session_id}/{filename}",
            storage_path="local://file-1",
            mime_type="application/json",
            size_bytes=2,
            is_internal=is_internal,
        )
        mock_manager = AsyncMock()
        mock_manager.write_file = AsyncMock(return_value=record)
        with patch(
            "backend.copilot.tools.workspace_files.get_workspace_manager",
            AsyncMock(return_value=mock_manager),
        ):
            tool = WriteWorkspaceFileTool()
            result = await tool._execute(
                user_id="user-1", session=session, filename=filename, content="{}"
            )
        return tool.activity_event(session=session, result=result, filename=filename)

    async def test_a_working_file_leaves_no_activity(self):
        assert await self._write("build_state.json", is_internal=True) is None

    async def test_a_deliverable_is_reported(self):
        draft = await self._write("sticker-catalog.json", is_internal=False)

        assert draft is not None
        assert draft.title == "sticker-catalog.json"


class TestWriteWorkspaceFileToolReplacedFile:
    """The result names the file an overwrite replaced, so the panel can follow."""

    async def _write(self, replaced_file_id: str | None) -> WorkspaceWriteResponse:
        session = make_session("user-1")
        record = WorkspaceFile(
            id="new-id",
            workspace_id="ws-1",
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            name="report.md",
            path=f"/sessions/{session.session_id}/report.md",
            storage_path="local://new-id",
            mime_type="text/markdown",
            size_bytes=2,
            replaced_file_id=replaced_file_id,
        )
        mock_manager = AsyncMock()
        mock_manager.write_file = AsyncMock(return_value=record)
        with patch(
            "backend.copilot.tools.workspace_files.get_workspace_manager",
            AsyncMock(return_value=mock_manager),
        ):
            result = await WriteWorkspaceFileTool()._execute(
                user_id="user-1",
                session=session,
                filename="report.md",
                content="v2",
                overwrite=True,
            )
        assert isinstance(result, WorkspaceWriteResponse), result.message
        return result

    async def test_an_overwrite_names_the_replaced_file(self):
        output = json.loads(
            (await self._write("old-id")).model_dump_json(exclude_none=True)
        )
        assert output["replaced_file_id"] == "old-id"

    async def test_a_new_file_adds_nothing_to_the_output(self):
        output = json.loads(
            (await self._write(None)).model_dump_json(exclude_none=True)
        )
        assert "replaced_file_id" not in output


class TestWriteWorkspaceFileToolErrorHandling:
    """Verify WriteWorkspaceFileTool returns proper ErrorResponse for exceptions."""

    async def _execute_write(self, side_effect, setup_test_data):
        """Helper: run WriteWorkspaceFileTool with mocked write_file."""
        user = setup_test_data["user"]
        session = make_session(user.id)

        mock_manager = AsyncMock()
        mock_manager.write_file = AsyncMock(side_effect=side_effect)

        with patch(
            "backend.copilot.tools.workspace_files.get_workspace_manager",
            AsyncMock(return_value=mock_manager),
        ):
            tool = WriteWorkspaceFileTool()
            return await tool._execute(
                user_id=user.id,
                session=session,
                filename="test.txt",
                content="hello",
            )

    async def test_quota_exceeded_returns_error_response(self, setup_test_data):
        """Quota exceeded (ValueError) → ErrorResponse with storage message + recovery hint."""
        result = await self._execute_write(
            ValueError("Storage limit exceeded: 250 MB used of 250 MB (100.0%)"),
            setup_test_data,
        )
        assert isinstance(result, ErrorResponse)
        assert "Storage limit exceeded" in result.message
        # The agent needs an actionable hint so it can offer to clean up rather
        # than just relaying the error to the user.
        assert "delete_workspace_file" in result.message
        assert "list_workspace_files" in result.message

    async def test_virus_detected_returns_error_response(self, setup_test_data):
        """VirusDetectedError → ErrorResponse with virus message."""
        from backend.api.features.store.exceptions import VirusDetectedError

        result = await self._execute_write(
            VirusDetectedError("Eicar-Test-Signature"),
            setup_test_data,
        )
        assert isinstance(result, ErrorResponse)
        assert "Virus detected" in result.message

    async def test_virus_scan_error_returns_error_response(self, setup_test_data):
        """VirusScanError (infra failure) → ErrorResponse with scan message."""
        from backend.api.features.store.exceptions import VirusScanError

        result = await self._execute_write(
            VirusScanError("ClamAV connection refused"),
            setup_test_data,
        )
        assert isinstance(result, ErrorResponse)
        assert "ClamAV" in result.message

    async def test_file_conflict_returns_error_response(self, setup_test_data):
        """File path conflict (ValueError) → ErrorResponse."""
        result = await self._execute_write(
            ValueError("File already exists at path: /sessions/abc/test.txt"),
            setup_test_data,
        )
        assert isinstance(result, ErrorResponse)
        assert "already exists" in result.message


@pytest.mark.parametrize("external_caller", [True, False])
@pytest.mark.asyncio(loop_scope="session")
async def test_a_virus_scan_outage_tells_an_external_caller_no_internals(
    external_caller: bool,
):
    """The scanner client's text can name its host; the chat keeps it, once."""
    manager = AsyncMock()
    manager.write_file = AsyncMock(
        side_effect=VirusScanError(
            "Virus scanning failed: connect to clamav.internal:3310 refused"
        )
    )
    session = make_session("user-1")
    session.external_caller = external_caller

    with patch(
        "backend.copilot.tools.workspace_files.get_workspace_manager",
        AsyncMock(return_value=manager),
    ):
        result = await WriteWorkspaceFileTool()._execute(
            user_id="user-1", session=session, filename="a.txt", content="hi"
        )

    assert isinstance(result, ErrorResponse)
    assert result.message.count("Virus scanning failed") == 1
    assert ("clamav.internal" in result.message) is not external_caller


class TestReadWorkspaceFileSdkToolResultRedirect:
    """The model sometimes calls read_workspace_file with an SDK
    tool-result shorthand path (e.g. ``tool-outputs/<id>.json``).
    That path is neither in workspace storage nor a resolvable local
    file, so without the redirect branch the model gets a generic
    "Path not allowed" with no pointer to the right tool. This mirrors
    the bash_exec redirect coverage.

    Mocks ``_resolve_file`` and ``get_workspace_manager`` so the unit
    test stays scoped to the redirect branch without touching Prisma /
    workspace storage.
    """

    @pytest.fixture(autouse=True)
    def _clear_sdk_cwd(self):
        """Sibling test classes set ``sdk_cwd`` via the shared ContextVar.
        Clear it so ``is_allowed_local_path`` doesn't claim our relative
        shorthand paths as legitimate sdk_cwd children and short-circuit
        the redirect branch we're testing."""
        from backend.copilot.context import set_execution_context

        set_execution_context(user_id="test", session=None, sandbox=None, sdk_cwd=None)

    @staticmethod
    async def _call_read_with_resolve_failure(path: str):
        read_tool = ReadWorkspaceFileTool()
        session = make_session("user-redirect-test")
        with (
            patch(
                "backend.copilot.tools.workspace_files.get_workspace_manager",
                new=AsyncMock(return_value=AsyncMock()),
            ),
            patch(
                "backend.copilot.tools.workspace_files._resolve_file",
                new=AsyncMock(
                    return_value=ErrorResponse(
                        message="not found", session_id=session.session_id
                    )
                ),
            ),
        ):
            return await read_tool._execute(
                user_id="user-redirect-test",
                session=session,
                path=path,
            )

    @pytest.mark.asyncio
    async def test_relative_tool_outputs_shorthand_returns_redirect_hint(self):
        result = await self._call_read_with_resolve_failure(
            "tool-outputs/toolu_nonexistent.json"
        )
        assert isinstance(result, ErrorResponse)
        assert "read_tool_result" in result.message
        assert "@@agptfile" in result.message

    @pytest.mark.asyncio
    async def test_relative_tool_results_shorthand_returns_redirect_hint(self):
        result = await self._call_read_with_resolve_failure(
            "tool-results/toolu_nonexistent.json"
        )
        assert isinstance(result, ErrorResponse)
        assert "read_tool_result" in result.message

    @pytest.mark.asyncio
    async def test_unrelated_missing_path_does_not_redirect(self):
        """Regression: paths that don't look like SDK tool-results must
        still surface the original resolve error, not the redirect hint."""
        result = await self._call_read_with_resolve_failure(
            "some/random/missing-file.txt"
        )
        assert isinstance(result, ErrorResponse)
        assert "read_tool_result" not in result.message
        assert "@@agptfile" not in result.message

    @pytest.mark.asyncio
    async def test_redirect_wins_over_sdk_cwd_local_fallback(self):
        """When ``sdk_cwd`` is set, the relative shorthand
        ``tool-outputs/<id>.json`` resolves under it and would otherwise
        pass the ``is_allowed_local_path`` check, dispatching to
        ``_read_local_tool_result`` which fails with a generic "Path not
        allowed" — defeating the whole point of the redirect.

        Regression coverage: with ``sdk_cwd`` set, the relative-shorthand
        redirect must still fire before the local-read fallback runs.
        """
        from backend.copilot.context import set_execution_context

        # Override the autouse fixture that cleared sdk_cwd — we
        # specifically want sdk_cwd set here to exercise the bug.
        set_execution_context(
            user_id="user-redirect-test",
            session=None,
            sandbox=None,
            sdk_cwd="/tmp/copilot-redirect-test",
        )

        read_tool = ReadWorkspaceFileTool()
        session = make_session("user-redirect-test")
        with (
            patch(
                "backend.copilot.tools.workspace_files.get_workspace_manager",
                new=AsyncMock(return_value=AsyncMock()),
            ),
            patch(
                "backend.copilot.tools.workspace_files._resolve_file",
                new=AsyncMock(
                    return_value=ErrorResponse(
                        message="not found", session_id=session.session_id
                    )
                ),
            ),
            patch(
                "backend.copilot.tools.workspace_files._read_local_tool_result",
            ) as mock_local_read,
        ):
            result = await read_tool._execute(
                user_id="user-redirect-test",
                session=session,
                path="tool-outputs/toolu_x.json",
            )
        assert isinstance(result, ErrorResponse)
        assert "read_tool_result" in result.message
        assert "@@agptfile" in result.message
        # The local-read fallback must NOT have run — that's the bug
        # this test guards against.
        mock_local_read.assert_not_called()


class TestSkillsRegistryACL:
    """Writes and deletes targeting either skills folder — Otto's
    ``/skills/`` or an expert's ``/experts/<id>/skills/`` — must go through
    the skills registry (``store_skill`` / ``delete_skill``) which enforces
    frontmatter validation, the per-expert cap, and content sanitisation.
    A direct workspace write would bypass all of that."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "path",
        [
            "skills/foo/SKILL.md",
            "/skills/foo/SKILL.md",
            "  /Skills/foo/SKILL.md  ",  # case + whitespace tolerance
            "skills",
            "/skills/",
            "/experts/expert-a/skills/foo/SKILL.md",
            "experts/expert-a/skills/foo/scripts/run.py",
            "  /Experts/expert-a/Skills/foo/SKILL.md  ",
            "/experts/expert-a/skills",
        ],
    )
    async def test_write_workspace_file_rejects_skills_path(self, path):
        tool = WriteWorkspaceFileTool()
        session = make_session("user-acl-test")
        result = await tool._execute(
            user_id="user-acl-test",
            session=session,
            filename="SKILL.md",
            content="---\nname: foo\ndescription: x\n---\nbody",
            path=path,
        )
        assert isinstance(result, ErrorResponse)
        assert "skills registry" in result.message
        assert "store_skill" in result.message

    @pytest.mark.asyncio
    async def test_write_workspace_file_rejects_skills_filename_default_path(self):
        """When ``path`` is omitted the default path is ``/{filename}``,
        so a filename like ``skills`` (or starting with ``skills/``)
        must still be blocked."""
        tool = WriteWorkspaceFileTool()
        session = make_session("user-acl-test")
        # Filename like ``skills/SKILL.md`` would default to path ``/skills/SKILL.md``.
        # WorkspaceManager typically forbids slashes in filename, but the
        # ACL must reject this before we ever reach the manager.
        result = await tool._execute(
            user_id="user-acl-test",
            session=session,
            filename="skills/SKILL.md",
            content="x",
        )
        assert isinstance(result, ErrorResponse)
        assert "skills registry" in result.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "path",
        [
            "/skills/foo/SKILL.md",
            "/experts/expert-a/skills/foo/SKILL.md",
            "/experts/expert-a/skills/foo/references/notes.md",
        ],
    )
    async def test_delete_workspace_file_rejects_skills_path(self, path):
        tool = DeleteWorkspaceFileTool()
        session = make_session("user-acl-test")
        result = await tool._execute(
            user_id="user-acl-test",
            session=session,
            path=path,
        )
        assert isinstance(result, ErrorResponse)
        assert "skills registry" in result.message

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "path",
        [
            "/experts/expert-a/notes.md",
            "/experts",
            "/expertskills/foo/SKILL.md",
            "/documents/skills-notes.md",
        ],
    )
    async def test_paths_outside_either_registry_are_not_blocked(self, path):
        """The guard must not swallow an ordinary path that merely starts the
        same way — an expert folder that is not its skills folder, or a
        lookalike name."""
        from backend.copilot.tools.workspace_files import _path_under_skills_registry

        assert _path_under_skills_registry(path) is False


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "offset, length, reads",
    [
        # Only the bytes the slice can reach: four per character at most.
        (100, 50, 4 * 150),
        # "From here to the end" stops at the per-read cap.
        (10, None, 4 * (10 + 30_000)),
    ],
)
async def test_a_ranged_read_loads_only_the_bytes_it_can_return(
    offset: int, length: int | None, reads: int
):
    """A large file was loaded and decoded whole for every slice of it."""
    content = ("x" * 2_000_000).encode()
    manager = AsyncMock()
    manager.get_file_info = AsyncMock(return_value=_text_file(len(content)))
    manager.read_file_head_by_id = AsyncMock(
        side_effect=lambda _file_id, max_bytes: content[:max_bytes]
    )
    manager.read_file_by_id = AsyncMock(side_effect=AssertionError("read whole"))

    with patch(
        "backend.copilot.tools.workspace_files.get_workspace_manager",
        AsyncMock(return_value=manager),
    ):
        resp = await ReadWorkspaceFileTool()._execute(
            user_id="user-1",
            session=make_session("user-1"),
            file_id="f-1",
            offset=offset,
            length=length,
        )

    assert isinstance(resp, WorkspaceFileContentResponse), resp.message
    manager.read_file_head_by_id.assert_awaited_once_with("f-1", reads)
    assert resp.content == "x" * (length if length is not None else 30_000)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "offset, length, reads, returned",
    [
        # A slice crossing the bound is cut at it.
        (999_990, 100, 4 * 1_000_000, 10),
        # One read returns what fits in a tool result, and reads no further.
        (10, None, 4 * 60_010, 60_000),
        (0, 1_000_000, 4 * 60_000, 60_000),
    ],
)
async def test_an_external_ranged_read_reads_no_further_than_its_bound(
    offset: int, length: int | None, reads: int, returned: int
):
    content = ("x" * 2_000_000).encode()
    manager = AsyncMock()
    manager.get_file_info = AsyncMock(return_value=_text_file(len(content)))
    manager.read_file_head_by_id = AsyncMock(
        side_effect=lambda _file_id, max_bytes: content[:max_bytes]
    )
    session = make_session("user-1")
    session.external_caller = True

    with patch(
        "backend.copilot.tools.workspace_files.get_workspace_manager",
        AsyncMock(return_value=manager),
    ):
        resp = await ReadWorkspaceFileTool()._execute(
            user_id="user-1",
            session=session,
            file_id="f-1",
            offset=offset,
            length=length,
        )

    assert isinstance(resp, WorkspaceFileContentResponse), resp.message
    manager.read_file_head_by_id.assert_awaited_once_with("f-1", reads)
    assert resp.content == "x" * returned


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "char, kept",
    [
        ("é", 30_000),  # 60,000 bytes
        ('"', 40_000),  # 80,000 characters escaped
        ("\x01", 13_333),  # six characters each, escaped
    ],
)
async def test_an_external_ranged_read_comes_back_whole_in_one_tool_result(
    char: str, kept: int
):
    """A slice past what a result keeps came back cut in the middle."""
    content = (char * 1_000_000).encode()
    manager = AsyncMock()
    manager.get_file_info = AsyncMock(return_value=_text_file(len(content)))
    manager.read_file_head_by_id = AsyncMock(
        side_effect=lambda _file_id, max_bytes: content[:max_bytes]
    )
    session = make_session("user-1")
    session.external_caller = True

    with patch(
        "backend.copilot.tools.workspace_files.get_workspace_manager",
        AsyncMock(return_value=manager),
    ):
        resp = await ReadWorkspaceFileTool()._execute(
            user_id="user-1", session=session, file_id="f-1", offset=0, length=1_000_000
        )

    # What the tool result keeps of it, as BaseTool.execute builds it.
    result = StreamToolOutputAvailable(
        toolCallId="tc-1", output=resp.model_dump_json(exclude_none=True)
    )
    assert isinstance(result.output, str)
    payload = json.loads(result.output)
    assert payload["content"] == char * kept
    assert f"Read chars 0–{kept} " in payload["message"]


@pytest.mark.asyncio(loop_scope="session")
async def test_an_external_caller_cannot_read_from_deep_in_a_file():
    """A deep offset made the tool load the whole file for a tiny slice."""
    manager = AsyncMock()
    manager.get_file_info = AsyncMock(return_value=_text_file(100_000_000))
    manager.read_file_head_by_id = AsyncMock(side_effect=AssertionError("read"))
    manager.read_file_by_id = AsyncMock(side_effect=AssertionError("read whole"))
    session = make_session("user-1")
    session.external_caller = True

    with patch(
        "backend.copilot.tools.workspace_files.get_workspace_manager",
        AsyncMock(return_value=manager),
    ):
        resp = await ReadWorkspaceFileTool()._execute(
            user_id="user-1",
            session=session,
            file_id="f-1",
            offset=104_857_600,
            length=1,
        )

    assert isinstance(resp, ErrorResponse)
    assert "Download the file" in resp.message


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "external_caller", [False, True], ids=["a chat", "an MCP call"]
)
async def test_an_mcp_call_lists_what_the_files_page_shows(external_caller: bool):
    """An MCP call has no chat of its own: it lists every file but Otto's
    working ones, and gets no advice about this chat's files."""
    manager = AsyncMock()
    manager.list_folders = AsyncMock(return_value=[])
    manager.list_files = AsyncMock(return_value=[])
    manager.get_file_count = AsyncMock(return_value=0)
    session = make_session("user-1")
    session.external_caller = external_caller

    with patch(
        "backend.copilot.tools.workspace_files.get_workspace_manager",
        AsyncMock(return_value=manager),
    ):
        resp = await ListWorkspaceFilesTool()._execute(
            user_id="user-1", session=session
        )

    assert isinstance(resp, WorkspaceFileListResponse), resp.message
    for call in (manager.list_folders, manager.list_files, manager.get_file_count):
        assert call.await_args.kwargs["include_internal"] is not external_caller
    assert ("Only this chat's files" in resp.message) is not external_caller


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "external_caller, overwrite, expected",
    [
        (False, False, (False, False)),
        (True, False, (True, True)),
        (True, True, (True, False)),
    ],
    ids=["a chat", "an MCP call", "an MCP call that overwrites"],
)
async def test_an_mcp_write_may_take_a_name_only_a_hidden_working_file_holds(
    external_caller: bool, overwrite: bool, expected: tuple[bool, bool]
):
    """An MCP client can't see Otto's working files, so without overwrite its
    write replaces one of those at the path, but never one of the user's."""
    manager = AsyncMock()
    manager.write_file = AsyncMock(return_value=_text_file(2))
    session = make_session("user-1")
    session.external_caller = external_caller

    with patch(
        "backend.copilot.tools.workspace_files.get_workspace_manager",
        AsyncMock(return_value=manager),
    ):
        resp = await WriteWorkspaceFileTool()._execute(
            user_id="user-1",
            session=session,
            filename="a.txt",
            content="hi",
            overwrite=overwrite,
        )

    assert isinstance(resp, WorkspaceWriteResponse), resp.message
    write = manager.write_file.await_args.kwargs
    assert (write["overwrite"], write["replace_internal_only"]) == expected


def test_the_file_tools_tell_mcp_clients_paths_start_at_the_root():
    """Otto's descriptions scope paths to the chat; an MCP client has none."""
    tools = [
        ListWorkspaceFilesTool(),
        ReadWorkspaceFileTool(),
        WriteWorkspaceFileTool(),
        DeleteWorkspaceFileTool(),
    ]
    for tool in tools:
        assert "workspace root" in tool.external_description, tool.name
        assert "current session" not in tool.external_description, tool.name
    listing = ListWorkspaceFilesTool().external_parameters["properties"]
    assert "include_all_sessions" not in listing
    assert "this chat" not in listing["folder_id"]["description"]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_large_text_files_preview_reads_only_its_head():
    manager = AsyncMock()
    manager.get_file_info = AsyncMock(return_value=_text_file(50_000_000))
    manager.read_file_head_by_id = AsyncMock(return_value=b"y" * 501)
    manager.read_file_by_id = AsyncMock(side_effect=AssertionError("read whole"))

    with patch(
        "backend.copilot.tools.workspace_files.get_workspace_manager",
        AsyncMock(return_value=manager),
    ):
        await ReadWorkspaceFileTool()._execute(
            user_id="user-1", session=make_session("user-1"), file_id="f-1"
        )

    manager.read_file_head_by_id.assert_awaited_once_with("f-1", 501)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_text_file_that_is_not_utf8_comes_back_whole_as_base64():
    """Decoding it as text would replace the bytes the model may need to recover."""
    raw = "café, naïve".encode("latin-1")
    manager = AsyncMock()
    manager.get_file_info = AsyncMock(return_value=_text_file(len(raw)))
    manager.read_file_by_id = AsyncMock(return_value=raw)

    with patch(
        "backend.copilot.tools.workspace_files.get_workspace_manager",
        AsyncMock(return_value=manager),
    ):
        resp = await ReadWorkspaceFileTool()._execute(
            user_id="user-1", session=make_session("user-1"), file_id="f-1"
        )

    assert isinstance(resp, WorkspaceFileContentResponse), resp.message
    assert resp.content is None and resp.content_base64 is not None
    assert base64.b64decode(resp.content_base64) == raw


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("external_caller, as_text", [(False, False), (True, True)])
async def test_a_whole_read_too_long_once_escaped_comes_back_as_base64(
    external_caller: bool, as_text: bool
):
    """25,000 quotes escape to 50,000 characters: past what an internal result
    keeps inline, so as text it was saved again as a preview."""
    raw = ('"' * 25_000).encode()
    manager = AsyncMock()
    manager.get_file_info = AsyncMock(return_value=_text_file(len(raw)))
    manager.read_file_by_id = AsyncMock(return_value=raw)
    session = make_session("user-1")
    session.external_caller = external_caller

    with patch(
        "backend.copilot.tools.workspace_files.get_workspace_manager",
        AsyncMock(return_value=manager),
    ):
        resp = await ReadWorkspaceFileTool()._execute(
            user_id="user-1", session=session, file_id="f-1"
        )

    assert isinstance(resp, WorkspaceFileContentResponse), resp.message
    if as_text:
        assert resp.content == raw.decode() and resp.content_base64 is None
    else:
        assert resp.content is None
        assert base64.b64decode(resp.content_base64 or "") == raw


def _text_file(size_bytes: int) -> WorkspaceFile:
    now = datetime.now(timezone.utc)
    return WorkspaceFile(
        id="f-1",
        workspace_id="ws-1",
        created_at=now,
        updated_at=now,
        name="big.txt",
        path="/big.txt",
        storage_path="local://big.txt",
        mime_type="text/plain",
        size_bytes=size_bytes,
    )


class TestReadingASpilledGoogleOutput:
    """A Google block's output too large for the model is saved to
    ``tool-outputs/``; reading it back is Google data too."""

    @staticmethod
    async def _read(metadata: dict, **kwargs):
        content = b'{"type": "block_output", "outputs": {"result": ["the email"]}}'
        info = WorkspaceFile(
            id="file-1",
            workspace_id="ws-1",
            created_at=datetime.now(UTC),
            updated_at=datetime.now(UTC),
            name="call-1.json",
            path="/tool-outputs/call-1.json",
            storage_path="s",
            mime_type="application/json",
            size_bytes=len(content) if kwargs.pop("small", True) else 10**6,
            metadata=metadata,
        )
        manager = AsyncMock()
        manager.read_file_by_id = AsyncMock(return_value=content)
        manager.read_file_head_by_id = AsyncMock(
            side_effect=lambda _file_id, max_bytes: content[:max_bytes]
        )
        with (
            patch(
                "backend.copilot.tools.workspace_files._resolve_file",
                AsyncMock(return_value=(info.id, info)),
            ),
            patch(
                "backend.copilot.tools.workspace_files.get_workspace_manager",
                AsyncMock(return_value=manager),
            ),
        ):
            return await ReadWorkspaceFileTool()._execute(
                user_id="user-1",
                session=MagicMock(session_id="s1", external_caller=False),
                path="tool-outputs/call-1.json",
                **kwargs,
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "read",
        [{}, {"offset": 5, "length": 20}, {"small": False}],
        ids=["whole", "a window", "a preview"],
    )
    async def test_flagged_as_google_data(self, read):
        google = {"purpose": "tool-output", GOOGLE_DATA_METADATA_KEY: True}

        assert (await self._read(google, **read)).holds_google_data
        assert not (
            await self._read({"purpose": "tool-output"}, **read)
        ).holds_google_data


@pytest.mark.asyncio(loop_scope="session")
# '"' is twice as long once escaped as JSON; 20,000 characters fit one read.
@pytest.mark.parametrize("character", ["x", "é", '"'])
@pytest.mark.parametrize("size", [20_000, 35_000])
@pytest.mark.parametrize("source", ["workspace", "local"])
async def test_workspace_windows_stay_readable_without_another_saved_preview(
    character, size, source, tmp_path
):
    content = character * size
    raw = content.encode()
    manager = AsyncMock()
    manager.get_file_info.return_value = _text_file(len(raw))
    manager.read_file_head_by_id.side_effect = lambda _file_id, max_bytes: raw[
        :max_bytes
    ]
    local = tmp_path / "result.txt"
    local.write_bytes(raw)
    manager.get_file_info_by_path.return_value = None
    reference = {"file_id": "f-1"} if source == "workspace" else {"path": str(local)}
    session = make_session("user-1")
    chunks = []
    offset = 0
    with (
        patch(
            "backend.copilot.tools.workspace_files.get_sdk_cwd",
            return_value=str(tmp_path),
        ),
        patch(
            "backend.copilot.tools.workspace_files.get_workspace_manager",
            AsyncMock(return_value=manager),
        ),
        patch(
            "backend.copilot.tools.base._persist_and_summarize", AsyncMock()
        ) as persist,
        patch("backend.copilot.gate.reads.screen_mode", AsyncMock(return_value="off")),
    ):
        while offset < len(content):
            result = await ReadWorkspaceFileTool().execute(
                "user-1",
                session,
                "tc-window",
                offset=offset,
                length=50_000,
                **reference,
            )
            persist.assert_not_awaited()
            payload = json.loads(result.output)
            chunk = payload["content"]
            assert chunk
            assert len(result.output) < 45_000
            chunks.append(chunk)
            offset += len(chunk)
    assert "".join(chunks) == content


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "file_id, path",
    [("file-9", None), (None, "/notes/missing.txt")],
    ids=["by id", "by path"],
)
async def test_a_file_that_isnt_there_is_file_not_found(file_id, path):
    """A file id or path naming nothing is an error with its code, as an
    unknown id is in every tool."""
    manager = AsyncMock()
    manager.get_file_info = AsyncMock(return_value=None)
    manager.get_file_info_by_path = AsyncMock(return_value=None)

    result = await _resolve_file(manager, file_id, path, "s1")

    assert isinstance(result, ErrorResponse)
    assert result.error == "file_not_found"


@pytest.mark.asyncio
async def test_deleting_a_file_already_gone_is_file_not_found():
    info = MagicMock(path="/notes/a.txt", size_bytes=3)
    info.name = "a.txt"
    manager = AsyncMock()
    manager.delete_file = AsyncMock(return_value=False)
    with (
        patch(
            "backend.copilot.tools.workspace_files._resolve_file",
            AsyncMock(return_value=("file-1", info)),
        ),
        patch(
            "backend.copilot.tools.workspace_files.get_workspace_manager",
            AsyncMock(return_value=manager),
        ),
    ):
        result = await DeleteWorkspaceFileTool()._execute(
            user_id="user-1",
            session=MagicMock(session_id="s1", external_caller=False),
            file_id="file-1",
        )

    assert isinstance(result, ErrorResponse)
    assert result.error == "file_not_found"
