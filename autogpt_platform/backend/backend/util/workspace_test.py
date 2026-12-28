"""
Tests for WorkspaceManager.write_file UniqueViolationError handling.
"""

import hashlib
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prisma.errors import UniqueViolationError

from backend.data.workspace import FileAttributeTooLongError, WorkspaceFile
from backend.util.workspace import WorkspaceFileExistsError, WorkspaceManager

_NOW = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _make_workspace_file(
    id: str = "existing-file-id",
    workspace_id: str = "ws-123",
    name: str = "test.txt",
    path: str = "/test.txt",
    storage_path: str = "ws-123/existing-uuid/test.txt",
    mime_type: str = "text/plain",
    size_bytes: int = 5,
    checksum: str = "abc123",
) -> WorkspaceFile:
    """Create a mock WorkspaceFile with sensible defaults."""
    return WorkspaceFile(
        id=id,
        workspace_id=workspace_id,
        name=name,
        path=path,
        storage_path=storage_path,
        mime_type=mime_type,
        size_bytes=size_bytes,
        checksum=checksum,
        metadata={},
        created_at=_NOW,
        updated_at=_NOW,
    )


def _unique_violation() -> UniqueViolationError:
    """Create a UniqueViolationError for testing."""
    data = {
        "user_facing_error": {
            "message": "Unique constraint failed on the fields: (`path`)",
        }
    }
    return UniqueViolationError(data)


@pytest.fixture
def manager():
    return WorkspaceManager(user_id="user-123", workspace_id="ws-123")


@pytest.fixture
def mock_storage():
    storage = AsyncMock()
    storage.store.return_value = "ws-123/some-uuid/test.txt"
    storage.delete = AsyncMock()
    return storage


@pytest.fixture
def mock_db():
    """Create a mock workspace_db() return value."""
    db = MagicMock()
    db.create_workspace_file = AsyncMock()
    db.get_workspace_file_by_path = AsyncMock()
    # No row with the file's id: a failed write wrote none.
    db.get_workspace_file = AsyncMock(return_value=None)
    db.get_workspace_total_size = AsyncMock(return_value=0)
    return db


@pytest.mark.asyncio
async def test_write_file_no_overwrite_unique_violation_raises_and_cleans_up(
    manager, mock_storage, mock_db
):
    """overwrite=False + UniqueViolationError → ValueError + storage cleanup."""
    mock_db.get_workspace_file_by_path.return_value = None
    mock_db.create_workspace_file.side_effect = _unique_violation()

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,
        ),
    ):
        with pytest.raises(ValueError, match="File already exists"):
            await manager.write_file(
                filename="test.txt", content=b"hello", overwrite=False
            )

    mock_storage.delete.assert_called_once()


@pytest.mark.asyncio
async def test_write_file_overwrite_conflict_then_retry_succeeds(
    manager, mock_storage, mock_db
):
    """overwrite=True + conflict → the retry replaces the file now at the path
    in its own insert, and that file's blob goes only after the commit."""
    created_file = _make_workspace_file()
    existing_file = _make_workspace_file(
        id="old-id", storage_path="ws-123/old/test.txt"
    )

    mock_db.get_workspace_file_by_path.return_value = existing_file
    mock_db.create_workspace_file.side_effect = [_unique_violation(), created_file]
    mock_db.get_workspace_file.return_value = None  # the insert retired it

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,
        ),
        patch.object(manager, "delete_file", new_callable=AsyncMock) as mock_delete,
        patch(
            "backend.api.features.workspace.embeddings.delete_workspace_file_embedding",
            new_callable=AsyncMock,
        ) as mock_unindex,
    ):
        result = await manager.write_file(
            filename="test.txt", content=b"hello", overwrite=True
        )

    assert result.id == created_file.id
    assert result.replaced_file_id == "old-id"
    mock_delete.assert_not_called()
    assert [
        c.kwargs["replacing_file_id"]
        for c in mock_db.create_workspace_file.call_args_list
    ] == ["old-id", "old-id"]
    mock_storage.delete.assert_awaited_once_with("ws-123/old/test.txt")
    mock_unindex.assert_awaited_once_with(file_id="old-id", user_id=manager.user_id)


@pytest.mark.asyncio
async def test_write_file_overwrite_exhausted_retries_raises_and_cleans_up(
    manager, mock_storage, mock_db
):
    """overwrite=True + all retries exhausted → ValueError + cleanup."""
    existing_file = _make_workspace_file(id="old-id")

    mock_db.get_workspace_file_by_path.return_value = existing_file
    # Initial + 2 retries = 3 UniqueViolationErrors
    mock_db.create_workspace_file.side_effect = [
        _unique_violation(),
        _unique_violation(),
        _unique_violation(),
    ]

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,
        ),
        patch.object(manager, "delete_file", new_callable=AsyncMock),
    ):
        with pytest.raises(ValueError, match="Unable to overwrite.*concurrent write"):
            await manager.write_file(
                filename="test.txt", content=b"hello", overwrite=True
            )

    mock_storage.delete.assert_called_once()


@pytest.mark.asyncio
async def test_write_file_rename_takes_the_next_name_when_a_racer_took_the_free_one(
    manager, mock_storage, mock_db
):
    """A write that takes ``test (1).txt`` between our look and our insert
    pushes us to ``test (2).txt``; nothing is deleted."""
    mock_db.get_workspace_file_by_path.return_value = _make_workspace_file()
    mock_db.list_workspace_files = AsyncMock(
        side_effect=[[], [_make_workspace_file(path="/test (1).txt")]]
    )
    created = _make_workspace_file(id="new-id", name="test (2).txt")
    mock_db.create_workspace_file.side_effect = [_unique_violation(), created]

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,
        ),
        patch.object(manager, "delete_file", new_callable=AsyncMock) as mock_delete,
    ):
        result = await manager.write_file(
            filename="test.txt", content=b"hello", rename_on_conflict=True
        )

    assert result == created
    assert [
        (c.kwargs["path"], c.kwargs["name"])
        for c in mock_db.create_workspace_file.call_args_list
    ] == [("/test (1).txt", "test (1).txt"), ("/test (2).txt", "test (2).txt")]
    mock_delete.assert_not_called()
    mock_storage.delete.assert_not_called()


@pytest.mark.asyncio
async def test_write_file_rename_keeps_the_callers_name_when_the_path_is_free(
    manager, mock_storage, mock_db
):
    mock_db.get_workspace_file_by_path.return_value = None
    mock_db.create_workspace_file.return_value = _make_workspace_file()

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,
        ),
    ):
        await manager.write_file(
            filename="report.txt",
            content=b"hello",
            path="/out.bin",
            rename_on_conflict=True,
        )

    call = mock_db.create_workspace_file.call_args
    assert (call.kwargs["path"], call.kwargs["name"], call.kwargs["mime_type"]) == (
        "/out.bin",
        "report.txt",
        "text/plain",
    )


@pytest.mark.asyncio
async def test_write_file_quota_exceeded_raises_value_error(
    manager, mock_storage, mock_db
):
    """write_file raises ValueError when workspace storage quota is exceeded."""
    mock_db.get_workspace_file_by_path.return_value = None

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch(
            "backend.util.workspace.scan_content_safe", new_callable=AsyncMock
        ) as mock_scan,
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,  # 250 MB limit
        ),
    ):
        mock_db.get_workspace_total_size.return_value = 250 * 1024 * 1024  # at limit
        with pytest.raises(ValueError, match="Storage limit exceeded"):
            await manager.write_file(filename="test.txt", content=b"hello")

    # Quota rejection should short-circuit before expensive virus scan
    mock_scan.assert_not_called()
    # Storage should NOT have been written to
    mock_storage.store.assert_not_called()


@pytest.mark.asyncio
async def test_write_file_quota_is_the_tier_in_the_org_the_file_lands_in(
    mock_storage, mock_db
):
    """The quota is the user's tier in the organization the write lands in,
    over their files in every scope, and the row's own commit enforces it."""

    scope_db = MagicMock(has_live_resource_access=AsyncMock(return_value=True))
    manager = WorkspaceManager(
        user_id="user-123",
        workspace_id="ws-123",
        organization_id="org-1",
        team_id="team-1",
        access="create",
    )
    mock_db.get_workspace_file_by_path.return_value = None
    mock_db.create_workspace_file.return_value = _make_workspace_file()
    limit = AsyncMock(return_value=250 * 1024 * 1024)

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch("backend.util.workspace.credit_db", return_value=scope_db),
        patch("backend.util.workspace.get_workspace_storage_limit_bytes", limit),
    ):
        await manager.write_file(filename="test.txt", content=b"hello")

    limit.assert_awaited_once_with("user-123", "org-1")
    mock_db.get_workspace_total_size.assert_awaited_once_with("ws-123", all_scopes=True)
    record = mock_db.create_workspace_file.await_args.kwargs
    assert (
        record["organization_id"],
        record["team_id"],
        record["storage_limit_bytes"],
    ) == ("org-1", "team-1", 250 * 1024 * 1024)


@pytest.mark.asyncio
async def test_write_file_rejects_upload_when_usage_already_exceeds_downgraded_limit(
    manager, mock_storage, mock_db
):
    """Downgrading below current usage should block further uploads until usage drops."""
    mock_db.get_workspace_file_by_path.return_value = None

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch(
            "backend.util.workspace.scan_content_safe", new_callable=AsyncMock
        ) as mock_scan,
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,
        ),
    ):
        mock_db.get_workspace_total_size.return_value = 300 * 1024 * 1024
        with pytest.raises(ValueError, match="Storage limit exceeded"):
            await manager.write_file(filename="test.txt", content=b"hello")

    mock_scan.assert_not_called()
    mock_storage.store.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "existing_id, still_live, expected",
    [
        ("old-id", False, "old-id"),
        ("old-id", True, None),
        (None, False, None),
    ],
    ids=["retired", "renamed-away-before-the-insert", "nothing-at-the-path"],
)
async def test_write_file_names_only_a_file_it_retired(
    manager, mock_storage, mock_db, existing_id, still_live, expected
):
    created_file = _make_workspace_file(id="new-id")
    existing = _make_workspace_file(id=existing_id) if existing_id else None
    mock_db.get_workspace_file_by_path.return_value = existing
    mock_db.create_workspace_file.return_value = created_file
    mock_db.get_workspace_file.return_value = existing if still_live else None

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,
        ),
        patch(
            "backend.api.features.workspace.embeddings.delete_workspace_file_embedding",
            new_callable=AsyncMock,
        ),
    ):
        result = await manager.write_file(
            filename="test.txt", content=b"hello", overwrite=True
        )

    assert result.replaced_file_id == expected
    assert "replaced_file_id" not in result.model_dump()


_USERS_FILE = _make_workspace_file(id="users-file", storage_path="ws-123/u/test.txt")
_WORKING_FILE = _make_workspace_file(
    id="working-file", storage_path="ws-123/w/test.txt"
).model_copy(update={"is_internal": True})


@pytest.mark.asyncio
async def test_an_internal_only_overwrite_refuses_the_users_file_at_the_path(
    manager, mock_storage, mock_db
):
    """The user's own file is at the path already: refused before anything is
    stored."""
    mock_db.get_workspace_file_by_path.return_value = _USERS_FILE

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,
        ),
    ):
        with pytest.raises(WorkspaceFileExistsError):
            await manager.write_file(
                filename="test.txt",
                content=b"hello",
                overwrite=True,
                replace_internal_only=True,
            )

    mock_storage.store.assert_not_called()
    mock_db.create_workspace_file.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "saved_meanwhile, replaced",
    [(_USERS_FILE, False), (_WORKING_FILE, True)],
    ids=["the user's file", "one of Otto's working files"],
)
async def test_an_internal_only_overwrite_checks_a_file_saved_during_the_write(
    manager, mock_storage, mock_db, saved_meanwhile, replaced
):
    """The path was free at the first look, and a file was saved there before
    the insert. The insert retires only the file it is handed, so the retry
    hands it the new file only if that is one of Otto's working files."""
    mock_db.get_workspace_file_by_path.side_effect = [None, saved_meanwhile]
    mock_db.create_workspace_file.side_effect = [
        _unique_violation(),
        _make_workspace_file(id="new-id"),
    ]
    mock_db.get_workspace_file.return_value = None  # the insert retired it

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,
        ),
        patch(
            "backend.api.features.workspace.embeddings.delete_workspace_file_embedding",
            new_callable=AsyncMock,
        ),
    ):
        if replaced:
            result = await manager.write_file(
                filename="test.txt",
                content=b"hello",
                overwrite=True,
                replace_internal_only=True,
            )
            assert result.replaced_file_id == "working-file"
        else:
            with pytest.raises(WorkspaceFileExistsError):
                await manager.write_file(
                    filename="test.txt",
                    content=b"hello",
                    overwrite=True,
                    replace_internal_only=True,
                )

    handed = [
        c.kwargs["replacing_file_id"]
        for c in mock_db.create_workspace_file.call_args_list
    ]
    assert handed == ([None, "working-file"] if replaced else [None])
    deleted = [c.args[0] for c in mock_storage.delete.await_args_list]
    assert deleted == (
        ["ws-123/w/test.txt"] if replaced else ["ws-123/some-uuid/test.txt"]
    )


@pytest.mark.asyncio
async def test_write_file_overwrite_not_double_counted(manager, mock_storage, mock_db):
    """Overwriting a file subtracts the old file size from usage check."""
    existing_file = _make_workspace_file(size_bytes=50)
    created_file = _make_workspace_file()
    mock_db.get_workspace_file_by_path.return_value = existing_file
    mock_db.create_workspace_file.return_value = created_file

    limit_bytes = 100
    current_usage = 90  # 90 bytes used, 50 of which is the file being replaced
    content = b"x" * 50  # replacing with same-size file — should succeed

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=limit_bytes,
        ),
    ):
        mock_db.get_workspace_total_size.return_value = current_usage
        # Should NOT raise — net usage after overwrite is 90 - 50 + 50 = 90, under 100
        result = await manager.write_file(
            filename="test.txt", content=content, overwrite=True
        )
    assert result == created_file


@pytest.mark.parametrize(
    "scanned, expect_scan",
    [((), True), (("0" * 64,), True), ((hashlib.sha256(b"hello").hexdigest(),), False)],
    ids=["none-recorded", "other-bytes", "same-bytes"],
)
async def test_write_file_skips_the_scan_only_for_bytes_already_scanned(
    manager, mock_storage, mock_db, scanned, expect_scan
):
    mock_db.get_workspace_file_by_path.return_value = None
    mock_db.create_workspace_file.return_value = _make_workspace_file()
    with (
        patch(
            "backend.util.workspace.get_workspace_storage", return_value=mock_storage
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch(
            "backend.util.workspace.scan_content_safe", new_callable=AsyncMock
        ) as scan,
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=1_000,
        ),
    ):
        await manager.write_file(
            filename="test.txt", content=b"hello", scanned_checksums=scanned
        )
    # Kills: skipping on any recorded hash, or never skipping.
    assert scan.await_count == (1 if expect_scan else 0)


@pytest.mark.asyncio
async def test_write_file_storage_check_routes_through_workspace_db_accessor(
    manager, mock_storage, mock_db
):
    """Storage-limit pre-check must go through ``workspace_db()`` so the
    executor (which has no Prisma connection) hits the database-manager RPC
    instead of raising ``ClientNotConnectedError``."""
    created_file = _make_workspace_file()
    mock_db.get_workspace_file_by_path.return_value = None
    mock_db.create_workspace_file.return_value = created_file
    mock_db.get_workspace_total_size.return_value = 100

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=1_000_000,
        ),
    ):
        await manager.write_file(filename="test.txt", content=b"hello")

    mock_db.get_workspace_total_size.assert_awaited_once_with("ws-123", all_scopes=True)


# ---------------------------------------------------------------------------
# Path resolution: which roots a session-scoped manager takes literally
# ---------------------------------------------------------------------------


@pytest.fixture
def session_manager():
    return WorkspaceManager(
        user_id="user-123", workspace_id="ws-123", session_id="sess-1"
    )


@pytest.mark.parametrize(
    "path",
    [
        "/skills/pdf/SKILL.md",
        "/skills/pdf/references/guide.md",
        "/experts/expert-a/skills/pdf/scripts/extract.py",
        "/sessions/other/report.pdf",
    ],
)
def test_shared_roots_resolve_as_written(session_manager, path: str):
    """A skill package belongs to the account, not to the chat that opened it:
    prefixing the session folder would make ``read_workspace_file`` miss every
    path ``read_skill`` hands the model."""
    assert session_manager._resolve_path(path) == path


@pytest.mark.parametrize(
    "path,expected",
    [
        ("/report.pdf", "/sessions/sess-1/report.pdf"),
        ("report.pdf", "/sessions/sess-1/report.pdf"),
        ("skills/pdf/SKILL.md", "/sessions/sess-1/skills/pdf/SKILL.md"),
        ("/skillset/notes.md", "/sessions/sess-1/skillset/notes.md"),
    ],
)
def test_everything_else_still_resolves_under_the_session(
    session_manager, path: str, expected: str
):
    """Only an absolute path into a shared root escapes session scoping — a
    relative ``skills/...`` and a lookalike folder must not."""
    assert session_manager._resolve_path(path) == expected


# ---------------------------------------------------------------------------
# Otto's working files: marked once, where every write goes through
# ---------------------------------------------------------------------------


async def _write_in_session(
    mock_storage, mock_db, *, filename: str, path: str | None = None, **kwargs
):
    manager = WorkspaceManager(
        user_id="user-123", workspace_id="ws-123", session_id="sess-1"
    )
    mock_db.get_workspace_file_by_path.return_value = None

    async def create(**record):
        return _make_workspace_file(
            name=record["name"], path=record["path"]
        ).model_copy(update={"is_internal": record["is_internal"]})

    mock_db.create_workspace_file.side_effect = create
    with (
        patch(
            "backend.util.workspace.get_workspace_storage", return_value=mock_storage
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,
        ),
    ):
        return await manager.write_file(
            content=b"{}", filename=filename, path=path, overwrite=True, **kwargs
        )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filename, path, metadata",
    [
        (
            "sdk-926fe642657d.json",
            "tool-outputs/sdk-926fe642657d.json",
            {"purpose": "tool-output"},
        ),
        ("build_state.json", None, {"origin": "agent-created"}),
        ("agent.json", None, {"origin": "agent-created", "purpose": "working-file"}),
    ],
)
async def test_write_file_marks_ottos_working_files_internal(
    mock_storage, mock_db, filename, path, metadata
):
    file = await _write_in_session(
        mock_storage, mock_db, filename=filename, path=path, metadata=metadata
    )

    assert file.is_internal is True
    assert mock_db.create_workspace_file.await_args.kwargs["is_internal"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "filename, metadata",
    [
        ("sticker-01.png", {"origin": "agent-created"}),
        ("sticker-designs-2026-10-23.tar.gz", None),
        ("build_state.json", {"origin": "user-upload"}),
    ],
)
async def test_write_file_keeps_deliverables_visible(
    mock_storage, mock_db, filename, metadata
):
    file = await _write_in_session(
        mock_storage, mock_db, filename=filename, metadata=metadata
    )

    assert file.is_internal is False
    assert mock_db.create_workspace_file.await_args.kwargs["is_internal"] is False


@pytest.mark.asyncio
async def test_list_files_passes_the_written_window_to_the_query(manager, mock_db):
    """A window on when files were written reaches the query itself, ahead of
    the limit, rather than trimming the rows the query returned."""
    mock_db.list_workspace_files = AsyncMock(return_value=[])
    since, until = _NOW.replace(minute=0), _NOW.replace(minute=5)

    with patch("backend.util.workspace.workspace_db", return_value=mock_db):
        await manager.list_files(created_after=since, created_before=until)

    kwargs = mock_db.list_workspace_files.await_args.kwargs
    assert (kwargs["created_after"], kwargs["created_before"]) == (since, until)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "session_id, write",
    [
        pytest.param(None, {"filename": "a" * 256 + ".txt"}, id="name"),
        pytest.param(
            None, {"filename": "a.txt", "path": "/d" * 520 + "/a.txt"}, id="path"
        ),
        pytest.param("s" * 1_024, {"filename": "a.txt"}, id="session-path"),
        pytest.param(
            None, {"filename": "a.txt", "mime_type": "text/" + "x" * 251}, id="mime"
        ),
    ],
)
async def test_write_file_refuses_an_over_long_attribute_before_storing(
    mock_storage, mock_db, session_id, write
):
    manager = WorkspaceManager(
        user_id="user-123", workspace_id="ws-123", session_id=session_id
    )
    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,
        ),
    ):
        with pytest.raises(FileAttributeTooLongError):
            await manager.write_file(content=b"x", **write)

    mock_storage.store.assert_not_called()
    mock_db.create_workspace_file.assert_not_called()


@pytest.mark.asyncio
async def test_write_file_refuses_a_renamed_retry_over_the_name_limit(
    manager, mock_storage, mock_db
):
    """A racer takes ``(9)``, so the retry's ``(10)`` is one character over."""
    stem = "a" * 247
    mock_db.get_workspace_file_by_path.return_value = _make_workspace_file()
    mock_db.list_workspace_files = AsyncMock(
        side_effect=[
            [_make_workspace_file(path=f"/{stem} ({n}).txt") for n in range(1, last)]
            for last in (9, 10)
        ]
    )
    mock_db.create_workspace_file.side_effect = _unique_violation()

    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,
        ),
        pytest.raises(FileAttributeTooLongError),
    ):
        await manager.write_file(
            filename=f"{stem}.txt", content=b"x", rename_on_conflict=True
        )

    assert [
        len(c.kwargs["name"]) for c in mock_db.create_workspace_file.call_args_list
    ] == [255]
    mock_storage.delete.assert_awaited_once()


@pytest.mark.asyncio
async def test_write_file_stores_attributes_at_their_limit(
    manager, mock_storage, mock_db
):
    mock_db.get_workspace_file_by_path.return_value = None
    mock_db.create_workspace_file.return_value = _make_workspace_file()
    with (
        patch(
            "backend.util.workspace.get_workspace_storage",
            return_value=mock_storage,
        ),
        patch("backend.util.workspace.workspace_db", return_value=mock_db),
        patch("backend.util.workspace.scan_content_safe", new_callable=AsyncMock),
        patch(
            "backend.util.workspace.get_workspace_storage_limit_bytes",
            return_value=250 * 1024 * 1024,
        ),
    ):
        await manager.write_file(
            content=b"x", filename="a" * 251 + ".txt", mime_type="text/" + "x" * 250
        )

    mock_db.create_workspace_file.assert_awaited_once()
