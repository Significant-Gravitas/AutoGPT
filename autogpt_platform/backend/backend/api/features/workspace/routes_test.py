import asyncio
import io
import posixpath
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import aiohttp
import fastapi
import fastapi.testclient
import pytest
from autogpt_libs.auth.models import RequestContext
from multidict import CIMultiDict, CIMultiDictProxy
from prisma.errors import UniqueViolationError
from yarl import URL

from backend.api.features.workspace.routes import (
    RenameFileRequest,
    delete_workspace_file,
    rename_workspace_file_route,
    router,
)
from backend.copilot.db import ChatSessionSource
from backend.copilot.tools.skills import (
    ParsedSkill,
    list_user_skills,
    render_skill_markdown,
)
from backend.copilot.tools.skills_test import _cached_skills, _FakeWorkspaceManager
from backend.data.skill_capacity import SkillLimitError
from backend.data.workspace import FileAttributeTooLongError, Workspace, WorkspaceFile
from backend.data.workspace_scope import WorkspaceScope
from backend.util.workspace_storage import LocalWorkspaceStorage
from backend.util.workspace_storage_base import STREAM_CHUNK_BYTES

_ROUTES = "backend.api.features.workspace.routes"

app = fastapi.FastAPI()
app.include_router(router)


@app.exception_handler(ValueError)
async def _value_error_handler(
    request: fastapi.Request, exc: ValueError
) -> fastapi.responses.JSONResponse:
    """Mirror the production ValueError → 400 mapping from the REST app."""
    return fastapi.responses.JSONResponse(status_code=400, content={"detail": str(exc)})


client = fastapi.testclient.TestClient(app)


@pytest.fixture(autouse=True)
def setup_app_auth(mock_jwt_user):
    from autogpt_libs.auth.dependencies import get_request_context
    from autogpt_libs.auth.jwt_utils import get_jwt_payload

    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    app.dependency_overrides[get_request_context] = mock_jwt_user["get_request_context"]
    yield
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def live_workspace_access(mocker):
    """The caller may still act in their workspace: its live checks, and the
    barrier a write takes (`checked_writes`), let it through."""
    mocker.patch(
        "backend.api.features.workspace.routes.credit_db",
        return_value=MagicMock(has_live_resource_access=AsyncMock(return_value=True)),
    )

    @asynccontextmanager
    async def let_through(*_args, **_kwargs) -> AsyncIterator[None]:
        yield

    mocker.patch("backend.api.features.workspace.routes.checked_writes", let_through)


def _make_workspace(user_id: str = "test-user-id") -> Workspace:
    return Workspace(
        id="ws-001",
        user_id=user_id,
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


def _make_file(**overrides) -> WorkspaceFile:
    defaults = {
        "id": "file-001",
        "workspace_id": "ws-001",
        "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "updated_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "name": "test.txt",
        "path": "/test.txt",
        "storage_path": "local://test.txt",
        "mime_type": "text/plain",
        "size_bytes": 100,
        "checksum": None,
        "is_deleted": False,
        "deleted_at": None,
        "metadata": {},
    }
    defaults.update(overrides)
    return WorkspaceFile(**defaults)


def _make_file_mock(**overrides) -> MagicMock:
    """Create a mock WorkspaceFile to simulate DB records with null fields."""
    defaults = {
        "id": "file-001",
        "name": "test.txt",
        "path": "/test.txt",
        "mime_type": "text/plain",
        "size_bytes": 100,
        "folder_id": None,
        "metadata": {},
        "is_internal": False,
        "organization_id": None,
        "team_id": None,
        "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
    }
    defaults.update(overrides)
    mock = MagicMock(spec=WorkspaceFile)
    for k, v in defaults.items():
        setattr(mock, k, v)
    return mock


# -- list_workspace_files tests --


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_returns_all_when_no_session(mock_manager_cls, mock_get_workspace):
    mock_get_workspace.return_value = _make_workspace()
    files = [
        _make_file(
            id="f1",
            name="a.txt",
            metadata={"origin": "user-upload"},
            organization_id="org-1",
            team_id="team-a",
        ),
        _make_file(id="f2", name="b.csv", metadata={"origin": "agent-created"}),
        _make_file(id="f3", name="tc-123.json", metadata={"purpose": "tool-output"}),
    ]
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = files
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files")
    assert response.status_code == 200

    data = response.json()
    assert len(data["files"]) == 3
    assert data["has_more"] is False
    assert data["offset"] == 0
    assert data["files"][0]["id"] == "f1"
    assert data["files"][0]["metadata"] == {"origin": "user-upload"}
    assert data["files"][0]["origin"] == "uploaded"
    assert data["files"][0]["organization_id"] == "org-1"
    assert data["files"][0]["team_id"] == "team-a"
    assert data["files"][1]["id"] == "f2"
    assert data["files"][1]["origin"] == "generated"
    assert data["files"][2]["metadata"] == {"purpose": "tool-output"}
    assert data["files"][2]["origin"] == "generated"
    mock_instance.list_files.assert_called_once_with(
        limit=201,
        offset=0,
        include_all_sessions=True,
        name_contains=None,
        metadata_equals=None,
        metadata_not_equals=None,
        folder_id=None,
        root_only=False,
        include_internal=False,
    )


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_include_internal_opts_into_skill_files(
    mock_manager_cls, mock_get_workspace
):
    """Skill packages and Otto's working files are left out unless asked for,
    and each listed file says whether it is one."""
    mock_get_workspace.return_value = _make_workspace()
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = [
        _make_file(id="f1", name="dewleaf-launch-brief.md"),
        _make_file(
            id="f2",
            name="SKILL.md",
            path="/experts/e1/skills/copywriting/SKILL.md",
            is_internal=True,
        ),
    ]
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files", params={"include_internal": "true"})

    assert response.status_code == 200
    assert [f["is_internal"] for f in response.json()["files"]] == [False, True]
    assert mock_instance.list_files.call_args.kwargs["include_internal"] is True


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_uploaded_origin_filters_on_metadata(
    mock_manager_cls, mock_get_workspace
):
    mock_get_workspace.return_value = _make_workspace()
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = []
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files?origin=uploaded")
    assert response.status_code == 200
    mock_instance.list_files.assert_called_once_with(
        limit=201,
        offset=0,
        include_all_sessions=True,
        name_contains=None,
        metadata_equals={"origin": "user-upload"},
        metadata_not_equals=None,
        folder_id=None,
        root_only=False,
        include_internal=False,
    )


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_generated_origin_excludes_uploads(
    mock_manager_cls, mock_get_workspace
):
    mock_get_workspace.return_value = _make_workspace()
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = []
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files?origin=generated")
    assert response.status_code == 200
    mock_instance.list_files.assert_called_once_with(
        limit=201,
        offset=0,
        include_all_sessions=True,
        name_contains=None,
        metadata_equals=None,
        metadata_not_equals={"origin": "user-upload"},
        folder_id=None,
        root_only=False,
        include_internal=False,
    )


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_scopes_to_session_when_provided(
    mock_manager_cls, mock_get_workspace, test_user_id
):
    mock_get_workspace.return_value = _make_workspace(user_id=test_user_id)
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = []
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files?session_id=sess-123")
    assert response.status_code == 200

    data = response.json()
    assert data["files"] == []
    assert data["has_more"] is False
    mock_manager_cls.assert_called_once_with(
        test_user_id,
        "ws-001",
        "sess-123",
        organization_id="test-org",
        team_id="test-team",
        access="view",
    )
    mock_instance.list_files.assert_called_once_with(
        limit=201,
        offset=0,
        include_all_sessions=False,
        name_contains=None,
        metadata_equals=None,
        metadata_not_equals=None,
        folder_id=None,
        root_only=False,
        include_internal=False,
    )


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_null_metadata_coerced_to_empty_dict(
    mock_manager_cls, mock_get_workspace
):
    """Route uses `f.metadata or {}` for pre-existing files with null metadata."""
    mock_get_workspace.return_value = _make_workspace()
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = [_make_file_mock(metadata=None)]
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files")
    assert response.status_code == 200
    assert response.json()["files"][0]["metadata"] == {}


# -- upload_file metadata tests --


@patch("backend.api.features.workspace.service.get_or_create_workspace")
@patch("backend.api.features.workspace.service.WorkspaceManager")
def test_upload_passes_user_upload_origin_metadata(
    mock_manager_cls, mock_get_workspace
):
    mock_get_workspace.return_value = _make_workspace()
    written = _make_file(id="new-file", name="doc.pdf")
    mock_instance = AsyncMock()
    mock_instance.write_file.return_value = written
    mock_manager_cls.return_value = mock_instance

    response = client.post(
        "/files/upload",
        files={"file": ("doc.pdf", b"fake-pdf-content", "application/pdf")},
    )
    assert response.status_code == 200

    mock_instance.write_file.assert_called_once()
    call_kwargs = mock_instance.write_file.call_args
    assert call_kwargs.kwargs.get("metadata") == {"origin": "user-upload"}


@patch("backend.api.features.workspace.service.get_or_create_workspace")
@patch("backend.api.features.workspace.service.WorkspaceManager")
def test_upload_returns_409_on_file_conflict(mock_manager_cls, mock_get_workspace):
    mock_get_workspace.return_value = _make_workspace()
    mock_instance = AsyncMock()
    mock_instance.write_file.side_effect = ValueError("File already exists at path")
    mock_manager_cls.return_value = mock_instance

    response = client.post(
        "/files/upload",
        files={"file": ("dup.txt", b"content", "text/plain")},
    )
    assert response.status_code == 409
    assert "already exists" in response.json()["detail"]


# -- Restored upload/download/delete security + invariant tests --


def _upload(
    filename: str = "hello.txt",
    content: bytes = b"Hello, world!",
    content_type: str = "text/plain",
):
    return client.post(
        "/files/upload?session_id=sess-1",
        files={"file": (filename, io.BytesIO(content), content_type)},
    )


_MOCK_FILE = WorkspaceFile(
    id="file-aaa-bbb",
    workspace_id="ws-001",
    created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    name="hello.txt",
    path="/sessions/sess-1/hello.txt",
    mime_type="text/plain",
    size_bytes=13,
    storage_path="local://hello.txt",
)


def test_upload_happy_path(mocker):
    mocker.patch(
        "backend.api.features.workspace.service.get_or_create_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.write_file = mocker.AsyncMock(return_value=_MOCK_FILE)
    mocker.patch(
        "backend.api.features.workspace.service.WorkspaceManager",
        return_value=mock_manager,
    )

    response = _upload()
    assert response.status_code == 200
    data = response.json()
    assert data["file_id"] == "file-aaa-bbb"
    assert data["name"] == "hello.txt"
    assert data["size_bytes"] == 13


def test_upload_exceeds_max_file_size(mocker):
    """Files larger than max_file_size_mb should be rejected with 413."""
    cfg = mocker.patch("backend.api.features.workspace.service.Config")
    cfg.return_value.max_file_size_mb = 0  # 0 MB → any content is too big

    response = _upload(content=b"x" * 1024)
    assert response.status_code == 413


def test_upload_storage_quota_exceeded(mocker):
    """WorkspaceManager.write_file raises ValueError when quota exceeded → 413."""
    mocker.patch(
        "backend.api.features.workspace.service.get_or_create_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.write_file = mocker.AsyncMock(
        side_effect=ValueError("Storage limit exceeded: 500 MB used of 250 MB (200.0%)")
    )
    mocker.patch(
        "backend.api.features.workspace.service.WorkspaceManager",
        return_value=mock_manager,
    )

    response = _upload()
    assert response.status_code == 413
    assert "Storage limit exceeded" in response.text


def test_upload_any_extension(mocker):
    """Any file extension should be accepted — ClamAV is the security layer."""
    mocker.patch(
        "backend.api.features.workspace.service.get_or_create_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.write_file = mocker.AsyncMock(return_value=_MOCK_FILE)
    mocker.patch(
        "backend.api.features.workspace.service.WorkspaceManager",
        return_value=mock_manager,
    )

    response = _upload(filename="data.xyz", content=b"arbitrary")
    assert response.status_code == 200


def test_upload_blocked_by_virus_scan(mocker):
    """Files flagged by ClamAV should be rejected via WorkspaceManager."""
    from backend.api.features.store.exceptions import VirusDetectedError

    mocker.patch(
        "backend.api.features.workspace.service.get_or_create_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.write_file = mocker.AsyncMock(
        side_effect=VirusDetectedError("Eicar-Test-Signature"),
    )
    mocker.patch(
        "backend.api.features.workspace.service.WorkspaceManager",
        return_value=mock_manager,
    )

    response = _upload(filename="evil.exe", content=b"X5O!P%@AP...")
    assert response.status_code == 400


def test_upload_file_without_extension(mocker):
    """Files without an extension should be accepted and stored as-is."""
    mocker.patch(
        "backend.api.features.workspace.service.get_or_create_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.write_file = mocker.AsyncMock(return_value=_MOCK_FILE)
    mocker.patch(
        "backend.api.features.workspace.service.WorkspaceManager",
        return_value=mock_manager,
    )

    response = _upload(
        filename="Makefile",
        content=b"all:\n\techo hello",
        content_type="application/octet-stream",
    )
    assert response.status_code == 200
    mock_manager.write_file.assert_called_once()
    assert mock_manager.write_file.call_args[0][1] == "Makefile"


def test_upload_strips_path_components(mocker):
    """Path-traversal filenames should be reduced to their basename."""
    mocker.patch(
        "backend.api.features.workspace.service.get_or_create_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.write_file = mocker.AsyncMock(return_value=_MOCK_FILE)
    mocker.patch(
        "backend.api.features.workspace.service.WorkspaceManager",
        return_value=mock_manager,
    )

    _upload(filename="../../etc/passwd.txt")

    mock_manager.write_file.assert_called_once()
    call_args = mock_manager.write_file.call_args
    assert call_args[0][1] == "passwd.txt"


def test_download_file_not_found(mocker):
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace_file_scopes",
        new=mocker.AsyncMock(return_value={}),
    )
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.get_file_info = mocker.AsyncMock(return_value=None)
    mocker.patch(
        "backend.api.features.workspace.routes.WorkspaceManager",
        return_value=mock_manager,
    )

    response = client.get("/files/some-file-id/download")
    assert response.status_code == 404


def test_delete_file_success(mocker):
    """Deleting an existing file should return {"deleted": true}."""
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.get_file_info = mocker.AsyncMock(return_value=_make_file())
    mock_manager.delete_file = mocker.AsyncMock(return_value=True)
    mocker.patch(
        "backend.api.features.workspace.routes.WorkspaceManager",
        return_value=mock_manager,
    )

    response = client.delete("/files/file-aaa-bbb")
    assert response.status_code == 200
    assert response.json() == {"deleted": True}
    mock_manager.delete_file.assert_called_once_with("file-aaa-bbb")


_SHARED_PATHS = [
    "/skills/_shared/refs/guide.md",
    "/experts/expert-a/skills/_shared/guide.md",
]


@pytest.mark.parametrize("path", _SHARED_PATHS)
def test_delete_file_refuses_a_shared_skill_file(mocker, path):
    """The shared-file route checks which skills list a file; this one does not."""
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.get_file_info = mocker.AsyncMock(return_value=_make_file(path=path))
    mock_manager.delete_file = mocker.AsyncMock(return_value=True)
    mocker.patch(
        "backend.api.features.workspace.routes.WorkspaceManager",
        return_value=mock_manager,
    )

    response = client.delete("/files/file-aaa-bbb")

    assert response.status_code == 409
    assert "/api/skills/_shared" in response.json()["detail"]
    mock_manager.delete_file.assert_not_called()


@pytest.mark.parametrize("found_first", [False, True])
def test_delete_file_not_found(mocker, found_first):
    """A file that is missing, or gone by the time it is deleted, is a 404."""
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.get_file_info = mocker.AsyncMock(
        return_value=_make_file() if found_first else None
    )
    mock_manager.delete_file = mocker.AsyncMock(return_value=False)
    mocker.patch(
        "backend.api.features.workspace.routes.WorkspaceManager",
        return_value=mock_manager,
    )

    response = client.delete("/files/nonexistent-id")
    assert response.status_code == 404
    assert "File not found" in response.text


def test_delete_file_no_workspace(mocker):
    """Deleting when user has no workspace should return 404."""
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace",
        return_value=None,
    )

    response = client.delete("/files/file-aaa-bbb")
    assert response.status_code == 404
    assert "Workspace not found" in response.text


class _FilesOverSkills(_FakeWorkspaceManager):
    """The Files page's view of the fake skills workspace: skill files are
    plain files there, renamed and deleted by id."""

    async def get_file_info(self, file_id):
        return next(
            (
                _make_file(id=file_id, name=posixpath.basename(path), path=path)
                for path in self.files
                if f"id-{path}" == file_id
            ),
            None,
        )

    async def delete_file(self, file_id):
        found = await self.get_file_info(file_id)
        await super().delete_file(file_id)
        return found is not None

    async def rename(self, file_id, workspace_id, name, **_scope):
        file = await self.get_file_info(file_id)
        assert file is not None
        path = posixpath.join(posixpath.dirname(file.path), name)
        self.files[path] = self.files.pop(file.path)
        self.metadata[path] = self.metadata.pop(file.path, {})
        return _make_file(id=f"id-{path}", name=name, path=path)


_EXPERT_SKILL = "/experts/expert-1/skills/brief/SKILL.md"


def _personal_ctx(user_id: str = "u-1") -> RequestContext:
    """The owner acting in their personal scope, which the routes take whole."""
    return RequestContext(
        user_id=user_id,
        org_id=None,
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


def _reads_file(mocker, file: WorkspaceFile | None) -> None:
    """The routes read the file through their scoped WorkspaceManager first."""
    mocker.patch(
        f"{_ROUTES}.WorkspaceManager",
        return_value=MagicMock(get_file_info=AsyncMock(return_value=file)),
    )


def _files_page_over_skills():
    files = _FilesOverSkills()
    files.files[_EXPERT_SKILL] = render_skill_markdown(
        ParsedSkill(name="brief", description="d", body="steps")
    ).encode()
    return files


@pytest.mark.asyncio
async def test_deleting_a_skill_file_reaches_the_owners_cached_skill_index():
    """Deleting an unassigned root removes it from the next index."""
    files = _files_page_over_skills()
    with (
        _cached_skills(files),
        patch(
            f"{_ROUTES}.get_workspace", new=AsyncMock(return_value=_make_workspace())
        ),
        patch(f"{_ROUTES}.WorkspaceManager", return_value=files),
    ):
        assert [s.name for s in await list_user_skills("u-1", "expert-1")] == ["brief"]
        await delete_workspace_file(ctx=_personal_ctx(), file_id=f"id-{_EXPERT_SKILL}")

        assert await list_user_skills("u-1", "expert-1") == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error", [RuntimeError("cleanup failed"), asyncio.CancelledError()]
)
async def test_a_deleted_skill_file_leaves_the_index_when_cleanup_fails(error):
    files = _files_page_over_skills()
    delete = files.delete_file

    async def delete_then_fail(file_id):
        await delete(file_id)
        raise error

    with (
        _cached_skills(files),
        patch(f"{_ROUTES}.get_workspace", AsyncMock(return_value=_make_workspace())),
        patch(f"{_ROUTES}.WorkspaceManager", return_value=files),
    ):
        assert [s.name for s in await list_user_skills("u-1", "expert-1")] == ["brief"]
        with (
            patch.object(files, "delete_file", delete_then_fail),
            pytest.raises(type(error)),
        ):
            await delete_workspace_file(
                ctx=_personal_ctx(), file_id=f"id-{_EXPERT_SKILL}"
            )

        assert _EXPERT_SKILL not in files.files
        assert await list_user_skills("u-1", "expert-1") == []


@pytest.mark.asyncio
async def test_renaming_a_skill_file_reaches_the_owners_cached_skill_index():
    """Renaming an unassigned root removes it from the next index."""
    files = _files_page_over_skills()
    with (
        _cached_skills(files),
        patch(
            f"{_ROUTES}.get_workspace", new=AsyncMock(return_value=_make_workspace())
        ),
        patch(f"{_ROUTES}.WorkspaceManager", return_value=files),
        patch(f"{_ROUTES}.rename_workspace_file", new=files.rename),
    ):
        assert [s.name for s in await list_user_skills("u-1", "expert-1")] == ["brief"]
        await rename_workspace_file_route(
            ctx=_personal_ctx(),
            file_id=f"id-{_EXPERT_SKILL}",
            payload=RenameFileRequest(name="notes.md"),
        )

        assert await list_user_skills("u-1", "expert-1") == []


def test_upload_rejects_nul_in_session_id(mocker):
    mock_manager = mocker.patch(
        "backend.api.features.workspace.service.WorkspaceManager"
    )
    response = client.post(
        "/files/upload?session_id=sess%001",
        files={"file": ("hello.txt", io.BytesIO(b"Hello, world!"), "text/plain")},
    )
    assert response.status_code == 400
    assert "invisible character" in response.text
    mock_manager.assert_not_called()


def test_upload_write_file_too_large_returns_413(mocker):
    """write_file raises ValueError("File too large: …") → must map to 413."""
    mocker.patch(
        "backend.api.features.workspace.service.get_or_create_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.write_file = mocker.AsyncMock(
        side_effect=ValueError("File too large: 900 bytes exceeds 1MB limit")
    )
    mocker.patch(
        "backend.api.features.workspace.service.WorkspaceManager",
        return_value=mock_manager,
    )

    response = _upload()
    assert response.status_code == 413
    assert "File too large" in response.text


def test_upload_of_an_over_long_name_returns_400(mocker):
    mocker.patch(
        "backend.api.features.workspace.service.get_or_create_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.write_file = mocker.AsyncMock(
        side_effect=FileAttributeTooLongError("File name is too long")
    )
    mocker.patch(
        "backend.api.features.workspace.service.WorkspaceManager",
        return_value=mock_manager,
    )

    response = _upload()
    assert response.status_code == 400
    assert "File name is too long" in response.text


def test_upload_write_file_conflict_returns_409(mocker):
    """Non-'File too large' ValueErrors from write_file stay as 409."""
    mocker.patch(
        "backend.api.features.workspace.service.get_or_create_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.write_file = mocker.AsyncMock(
        side_effect=ValueError("File already exists at path: /sessions/x/a.txt")
    )
    mocker.patch(
        "backend.api.features.workspace.service.WorkspaceManager",
        return_value=mock_manager,
    )

    response = _upload()
    assert response.status_code == 409
    assert "already exists" in response.text


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_has_more_true_when_limit_exceeded(
    mock_manager_cls, mock_get_workspace
):
    """The limit+1 fetch trick must flip has_more=True and trim the page."""
    mock_get_workspace.return_value = _make_workspace()
    # Backend was asked for limit+1=3, and returned exactly 3 items.
    files = [
        _make_file(id="f1", name="a.txt"),
        _make_file(id="f2", name="b.txt"),
        _make_file(id="f3", name="c.txt"),
    ]
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = files
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files?limit=2")
    assert response.status_code == 200
    data = response.json()
    assert data["has_more"] is True
    assert len(data["files"]) == 2
    assert data["files"][0]["id"] == "f1"
    assert data["files"][1]["id"] == "f2"
    mock_instance.list_files.assert_called_once_with(
        limit=3,
        offset=0,
        include_all_sessions=True,
        name_contains=None,
        metadata_equals=None,
        metadata_not_equals=None,
        folder_id=None,
        root_only=False,
        include_internal=False,
    )


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_has_more_false_when_exactly_page_size(
    mock_manager_cls, mock_get_workspace
):
    """Exactly `limit` rows means we're on the last page — has_more=False."""
    mock_get_workspace.return_value = _make_workspace()
    files = [_make_file(id="f1", name="a.txt"), _make_file(id="f2", name="b.txt")]
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = files
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files?limit=2")
    assert response.status_code == 200
    data = response.json()
    assert data["has_more"] is False
    assert len(data["files"]) == 2


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_offset_is_echoed_back(mock_manager_cls, mock_get_workspace):
    mock_get_workspace.return_value = _make_workspace()
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = []
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files?offset=50&limit=10")
    assert response.status_code == 200
    assert response.json()["offset"] == 50
    mock_instance.list_files.assert_called_once_with(
        limit=11,
        offset=50,
        include_all_sessions=True,
        name_contains=None,
        metadata_equals=None,
        metadata_not_equals=None,
        folder_id=None,
        root_only=False,
        include_internal=False,
    )


@pytest.mark.parametrize(
    "query, passed",
    [
        pytest.param(
            "origin=generated&session_id=sess-123",
            {"include_all_sessions": False},
            id="origin_ignored_when_session_id_set",
        ),
        pytest.param("q=report", {"name_contains": "report"}, id="q_search"),
        pytest.param("q=%20%20%20", {}, id="blank_q_becomes_none"),
        pytest.param("folder_id=fld-1", {"folder_id": "fld-1"}, id="folder_id"),
        pytest.param("root_only=true", {"root_only": True}, id="root_only"),
    ],
)
@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_passes_the_query_through(
    mock_manager_cls, mock_get_workspace, query, passed
):
    mock_get_workspace.return_value = _make_workspace()
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = []
    mock_manager_cls.return_value = mock_instance

    response = client.get(f"/files?{query}")
    assert response.status_code == 200
    defaults = {
        "limit": 201,
        "offset": 0,
        "include_all_sessions": True,
        "name_contains": None,
        "metadata_equals": None,
        "metadata_not_equals": None,
        "folder_id": None,
        "root_only": False,
        "include_internal": False,
    }
    mock_instance.list_files.assert_called_once_with(**(defaults | passed))


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_q_and_origin_combine(mock_manager_cls, mock_get_workspace):
    """q and origin compose into one filter on the manager call."""
    mock_get_workspace.return_value = _make_workspace()
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = []
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files?q=report&origin=generated")
    assert response.status_code == 200
    mock_instance.list_files.assert_called_once_with(
        limit=201,
        offset=0,
        include_all_sessions=True,
        name_contains="report",
        metadata_equals=None,
        metadata_not_equals={"origin": "user-upload"},
        folder_id=None,
        root_only=False,
        include_internal=False,
    )


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_empty_session_id_treated_as_omitted(
    mock_manager_cls, mock_get_workspace, test_user_id
):
    """Empty session_id must not silently list files across every session."""
    mock_get_workspace.return_value = _make_workspace(user_id=test_user_id)
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = []
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files?session_id=")
    assert response.status_code == 200
    # Manager should be constructed with session_id=None, not ""
    mock_manager_cls.assert_called_once_with(
        test_user_id,
        "ws-001",
        None,
        organization_id="test-org",
        team_id="test-team",
        access="view",
    )
    mock_instance.list_files.assert_called_once_with(
        limit=201,
        offset=0,
        include_all_sessions=True,
        name_contains=None,
        metadata_equals=None,
        metadata_not_equals=None,
        folder_id=None,
        root_only=False,
        include_internal=False,
    )


def test_list_files_rejects_invalid_origin():
    """FastAPI Literal validation rejects unknown origin values."""
    response = client.get("/files?origin=nonsense")
    assert response.status_code == 422


@pytest.mark.parametrize(
    "query",
    [
        # session_id and folder_id/root_only are separate axes, and folder_id
        # and root_only contradict each other.
        "session_id=sess-1&folder_id=fld-1",
        "session_id=sess-1&root_only=true",
        "folder_id=fld-1&root_only=true",
    ],
)
@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_rejects_combined_scopes(
    mock_manager_cls, mock_get_workspace, query
):
    mock_get_workspace.return_value = _make_workspace()
    mock_instance = AsyncMock()
    mock_manager_cls.return_value = mock_instance

    response = client.get(f"/files?{query}")
    assert response.status_code == 400
    mock_instance.list_files.assert_not_called()


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_includes_folder_id_in_response(
    mock_manager_cls, mock_get_workspace
):
    """The listed item exposes its folder_id so the UI knows membership."""
    mock_get_workspace.return_value = _make_workspace()
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = [_make_file(id="f1", folder_id="fld-1")]
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files")
    assert response.status_code == 200
    assert response.json()["files"][0]["folder_id"] == "fld-1"


def test_upload_virus_scan_infrastructure_error_returns_500(mocker):
    """VirusScanError (ClamAV outage) should return 500, not 409."""
    from backend.api.features.store.exceptions import VirusScanError

    mocker.patch(
        "backend.api.features.workspace.service.get_or_create_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.write_file = mocker.AsyncMock(
        side_effect=VirusScanError("ClamAV connection refused"),
    )
    mocker.patch(
        "backend.api.features.workspace.service.WorkspaceManager",
        return_value=mock_manager,
    )

    response = _upload()
    assert response.status_code == 500


def test_get_storage_usage_returns_tier_based_limit(mocker):
    """get_storage_usage should return the user's tier-based limit, not a static config."""
    mocker.patch(
        "backend.api.features.workspace.routes.get_or_create_workspace",
        return_value=_make_workspace(),
    )
    scope_files = mocker.patch(
        "backend.api.features.workspace.routes.workspace_db.list_workspace_files",
        # 100 MB used, 3 MB of it skills and working files
        return_value=[
            _make_file(id="f1", size_bytes=97 * 1024 * 1024),
            _make_file(id="f2", size_bytes=3 * 1024 * 1024, is_internal=True),
        ],
    )
    count = mocker.patch(
        "backend.api.features.workspace.routes.count_workspace_files",
        return_value=5,
    )
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace_storage_limit_bytes",
        return_value=1024 * 1024 * 1024,  # 1 GB (PRO tier)
    )

    response = client.get("/storage/usage")
    assert response.status_code == 200
    data = response.json()
    assert data["limit_bytes"] == 1024 * 1024 * 1024
    assert data["used_bytes"] == 100 * 1024 * 1024
    assert data["file_count"] == 5
    # Skills and working files still use the quota, and are named apart.
    assert data["internal_bytes"] == 3 * 1024 * 1024
    # Both read only the caller's organization and team.
    scope_files.assert_awaited_once_with(
        "ws-001",
        organization_id="test-org",
        team_id="test-team",
        with_team_ids=None,
    )
    # The count is of the files the user sees, not Otto's working files.
    assert count.call_args.kwargs == {
        "organization_id": "test-org",
        "team_id": "test-team",
        "include_internal": False,
        "with_team_ids": None,
    }


# -- _sanitize_filename_for_header tests --


class TestSanitizeFilenameForHeader:
    def test_simple_ascii_attachment(self):
        from backend.api.features.workspace.routes import _sanitize_filename_for_header

        assert _sanitize_filename_for_header("report.pdf") == (
            'attachment; filename="report.pdf"'
        )

    def test_inline_disposition(self):
        from backend.api.features.workspace.routes import _sanitize_filename_for_header

        assert _sanitize_filename_for_header("image.png", disposition="inline") == (
            'inline; filename="image.png"'
        )

    def test_strips_cr_lf_null(self):
        from backend.api.features.workspace.routes import _sanitize_filename_for_header

        result = _sanitize_filename_for_header("a\rb\nc\x00d.txt")
        assert "\r" not in result
        assert "\n" not in result
        assert "\x00" not in result
        assert 'filename="abcd.txt"' in result

    def test_escapes_quotes(self):
        from backend.api.features.workspace.routes import _sanitize_filename_for_header

        result = _sanitize_filename_for_header('file"name.txt')
        assert 'filename="file\\"name.txt"' in result

    def test_header_injection_blocked(self):
        from backend.api.features.workspace.routes import _sanitize_filename_for_header

        result = _sanitize_filename_for_header("evil.txt\r\nX-Injected: true")
        # CR/LF stripped — the remaining text is safely inside the quoted value
        assert "\r" not in result
        assert "\n" not in result
        assert result == 'attachment; filename="evil.txtX-Injected: true"'

    def test_unicode_uses_rfc5987(self):
        from backend.api.features.workspace.routes import _sanitize_filename_for_header

        result = _sanitize_filename_for_header("日本語.pdf")
        assert "filename*=UTF-8''" in result
        assert "attachment" in result

    def test_unicode_inline(self):
        from backend.api.features.workspace.routes import _sanitize_filename_for_header

        result = _sanitize_filename_for_header("图片.png", disposition="inline")
        assert result.startswith("inline; filename*=UTF-8''")

    def test_empty_filename(self):
        from backend.api.features.workspace.routes import _sanitize_filename_for_header

        result = _sanitize_filename_for_header("")
        assert result == 'attachment; filename=""'

    @staticmethod
    def _parse(header_value: str):
        from email import policy
        from email.message import EmailMessage

        msg = EmailMessage(policy=policy.default)
        msg["Content-Disposition"] = header_value
        header = msg["Content-Disposition"]
        return header.content_disposition, dict(header.params), header.defects

    def test_backslash_quote_cannot_inject_params(self):
        from backend.api.features.workspace.routes import _sanitize_filename_for_header

        name = "report.pdf\\\"; filename*=UTF-8''pwn.exe; x=\""
        disposition, params, defects = self._parse(_sanitize_filename_for_header(name))
        assert disposition == "attachment"
        assert not defects
        assert params == {"filename": name}

    def test_trailing_backslash_is_well_formed(self):
        from backend.api.features.workspace.routes import _sanitize_filename_for_header

        result = _sanitize_filename_for_header("a\\")
        assert result == 'attachment; filename="a\\\\"'
        _, params, defects = self._parse(result)
        assert not defects
        assert params == {"filename": "a\\"}

    def test_unicode_encodes_raw_name(self):
        from backend.api.features.workspace.routes import _sanitize_filename_for_header

        result = _sanitize_filename_for_header('日本"語\\.pdf')
        assert "%5C%22" not in result
        _, params, defects = self._parse(result)
        assert not defects
        assert params == {"filename": '日本"語\\.pdf'}


# -- _create_streaming_response tests --


class TestCreateStreamingResponse:
    @pytest.mark.asyncio
    async def test_attachment_disposition_by_default(self):
        from backend.api.features.workspace.routes import _create_streaming_response

        file = _make_file(name="data.bin", mime_type="application/octet-stream")
        response = _create_streaming_response(_stream_of(b"binary-", b"data"), file)
        assert (
            response.headers["Content-Disposition"] == 'attachment; filename="data.bin"'
        )
        assert response.headers["Content-Security-Policy"] == "sandbox"
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["Content-Type"] == "application/octet-stream"
        assert await _read_body(response) == b"binary-data"

    def test_inline_disposition(self):
        from backend.api.features.workspace.routes import _create_streaming_response

        file = _make_file(name="photo.png", mime_type="image/png")
        response = _create_streaming_response(_stream_of(b"\x89PNG"), file, inline=True)
        assert response.headers["Content-Disposition"] == 'inline; filename="photo.png"'
        assert response.headers["Content-Security-Policy"] == "sandbox"
        assert response.headers["X-Content-Type-Options"] == "nosniff"
        assert response.headers["Content-Type"] == "image/png"

    def test_inline_sanitizes_filename(self):
        from backend.api.features.workspace.routes import _create_streaming_response

        file = _make_file(name='evil"\r\n.txt', mime_type="text/plain")
        response = _create_streaming_response(_stream_of(b"data"), file, inline=True)
        assert "\r" not in response.headers["Content-Disposition"]
        assert "\n" not in response.headers["Content-Disposition"]
        assert "inline" in response.headers["Content-Disposition"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("mime_type", ["text/csv", "text/plain"])
    async def test_text_download_does_not_force_utf8_charset(self, mime_type: str):
        from backend.api.features.workspace.routes import _create_streaming_response

        cp1252_bytes = b"Employee,Rate\r\nZo\xeb,\x8021.50\r\n"
        file = _make_file(name="export.csv", mime_type=mime_type)
        response = _create_streaming_response(_stream_of(cp1252_bytes), file)
        assert response.headers["Content-Type"] == mime_type
        assert "charset=" not in response.headers["Content-Type"].lower()
        assert await _read_body(response) == cp1252_bytes


# -- create_file_download_response tests --


class TestCreateFileDownloadResponse:
    @pytest.mark.asyncio
    async def test_local_storage_returns_streaming_response(self, mocker):
        from backend.api.features.workspace.routes import create_file_download_response

        mock_storage = AsyncMock()
        mock_storage.retrieve_stream = MagicMock(
            return_value=_stream_of(b"file contents")
        )
        mocker.patch(
            "backend.api.features.workspace.routes.get_workspace_storage",
            return_value=mock_storage,
        )

        file = _make_file(
            storage_path="local://uploads/test.txt",
            mime_type="text/plain",
        )
        response = await create_file_download_response(file)
        assert response.status_code == 200
        assert await _read_body(response) == b"file contents"
        assert "attachment" in response.headers["Content-Disposition"]

    @pytest.mark.asyncio
    async def test_local_storage_inline(self, mocker):
        from backend.api.features.workspace.routes import create_file_download_response

        mock_storage = AsyncMock()
        mock_storage.retrieve_stream = MagicMock(return_value=_stream_of(b"\x89PNG"))
        mocker.patch(
            "backend.api.features.workspace.routes.get_workspace_storage",
            return_value=mock_storage,
        )

        file = _make_file(
            storage_path="local://uploads/photo.png",
            mime_type="image/png",
            name="photo.png",
        )
        response = await create_file_download_response(file, inline=True)
        assert "inline" in response.headers["Content-Disposition"]

    @pytest.mark.asyncio
    async def test_gcs_redirect(self, mocker):
        from backend.api.features.workspace.routes import create_file_download_response

        mock_storage = AsyncMock()
        mock_storage.get_download_url.return_value = (
            "https://storage.googleapis.com/signed-url"
        )
        mocker.patch(
            "backend.api.features.workspace.routes.get_workspace_storage",
            return_value=mock_storage,
        )

        file = _make_file(storage_path="gcs://bucket/file.pdf")
        response = await create_file_download_response(file)
        assert response.status_code == 302
        assert (
            response.headers["location"] == "https://storage.googleapis.com/signed-url"
        )

    @pytest.mark.asyncio
    async def test_gcs_api_fallback_streams_directly(self, mocker):
        from backend.api.features.workspace.routes import create_file_download_response

        mock_storage = AsyncMock()
        mock_storage.get_download_url.return_value = "/api/fallback"
        mock_storage.retrieve_stream = MagicMock(
            return_value=_stream_of(b"fallback content")
        )
        mocker.patch(
            "backend.api.features.workspace.routes.get_workspace_storage",
            return_value=mock_storage,
        )

        file = _make_file(storage_path="gcs://bucket/file.txt")
        response = await create_file_download_response(file)
        assert response.status_code == 200
        assert await _read_body(response) == b"fallback content"

    @pytest.mark.asyncio
    async def test_gcs_signed_url_failure_falls_back_to_streaming(self, mocker):
        from backend.api.features.workspace.routes import create_file_download_response

        mock_storage = AsyncMock()
        mock_storage.get_download_url.side_effect = RuntimeError("GCS error")
        mock_storage.retrieve_stream = MagicMock(return_value=_stream_of(b"streamed"))
        mocker.patch(
            "backend.api.features.workspace.routes.get_workspace_storage",
            return_value=mock_storage,
        )

        file = _make_file(storage_path="gcs://bucket/file.txt")
        response = await create_file_download_response(file)
        assert response.status_code == 200
        assert await _read_body(response) == b"streamed"

    @pytest.mark.asyncio
    async def test_gcs_total_failure_raises(self, mocker):
        from backend.api.features.workspace.routes import create_file_download_response

        mock_storage = AsyncMock()
        mock_storage.get_download_url.side_effect = RuntimeError("GCS error")
        mock_storage.retrieve_stream = MagicMock(
            return_value=_stream_of(RuntimeError("Also failed"))
        )
        mocker.patch(
            "backend.api.features.workspace.routes.get_workspace_storage",
            return_value=mock_storage,
        )

        file = _make_file(storage_path="gcs://bucket/file.txt")
        with pytest.raises(RuntimeError, match="Also failed"):
            await create_file_download_response(file)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "storage_path", ["gcs://bucket/file.txt", "local://ws/file-001/file.txt"]
    )
    async def test_missing_content_returns_404_without_retry(
        self, mocker, storage_path
    ):
        from backend.api.features.workspace.routes import create_file_download_response

        mock_storage = AsyncMock()
        mock_storage.get_download_url.return_value = "/api/fallback"
        mock_storage.retrieve_stream = MagicMock(
            return_value=_stream_of(FileNotFoundError("File not found"))
        )
        mocker.patch(
            "backend.api.features.workspace.routes.get_workspace_storage",
            return_value=mock_storage,
        )

        file = _make_file(storage_path=storage_path)
        with pytest.raises(fastapi.HTTPException) as exc_info:
            await create_file_download_response(file)
        assert exc_info.value.status_code == 404
        assert mock_storage.retrieve_stream.call_count == 1

    @pytest.mark.asyncio
    async def test_transient_storage_error_is_retried(self, mocker, caplog):
        from backend.api.features.workspace.routes import create_file_download_response

        mock_storage = AsyncMock()
        mock_storage.get_download_url.return_value = "/api/fallback"
        mock_storage.retrieve_stream = MagicMock(
            side_effect=[
                _stream_of(
                    aiohttp.ClientPayloadError("Response payload is not completed")
                ),
                _stream_of(b"second try"),
            ]
        )
        mocker.patch(
            "backend.api.features.workspace.routes.get_workspace_storage",
            return_value=mock_storage,
        )

        file = _make_file(storage_path="gcs://bucket/file.txt")
        with caplog.at_level("WARNING"):
            response = await create_file_download_response(file)
        assert response.status_code == 200
        assert await _read_body(response) == b"second try"
        assert not [r for r in caplog.records if r.levelname == "ERROR"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            aiohttp.ClientPayloadError("Response payload is not completed"),
            TimeoutError(),
            aiohttp.ClientResponseError(
                aiohttp.RequestInfo(
                    url=URL("https://storage.googleapis.com/storage/v1/b/bucket/o/f"),
                    method="GET",
                    headers=CIMultiDictProxy(
                        CIMultiDict(Authorization="Bearer test-token")
                    ),
                ),
                (),
                status=503,
            ),
            PermissionError(13, "Permission denied", "/srv/workspaces/ws/file.txt"),
        ],
    )
    async def test_persistent_storage_error_returns_502_and_logs(
        self, mocker, caplog, error
    ):
        from backend.api.features.workspace.routes import create_file_download_response

        mock_storage = AsyncMock()
        mock_storage.get_download_url.return_value = "/api/fallback"
        mock_storage.retrieve_stream = MagicMock(
            side_effect=lambda _: _stream_of(error)
        )
        mocker.patch(
            "backend.api.features.workspace.routes.get_workspace_storage",
            return_value=mock_storage,
        )

        file = _make_file(storage_path="gcs://bucket/file.txt")
        with (
            caplog.at_level("WARNING"),
            pytest.raises(fastapi.HTTPException) as exc_info,
        ):
            await create_file_download_response(file)
        assert exc_info.value.status_code == 502
        assert mock_storage.retrieve_stream.call_count == 2
        errors = [r for r in caplog.records if r.levelname == "ERROR"]
        assert len(errors) == 1
        assert errors[0].exc_info is not None
        assert type(error).__name__ in errors[0].getMessage()
        assert "test-token" not in caplog.text
        assert not [r for r in caplog.records if "/srv/" in r.getMessage()]


def test_download_file_missing_content_returns_404(mocker):
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace",
        return_value=_make_workspace(),
    )
    mock_manager = mocker.MagicMock()
    mock_manager.get_file_info = mocker.AsyncMock(
        return_value=_make_file(storage_path="gcs://bucket/ws/file-001/gone.png")
    )
    mocker.patch(
        "backend.api.features.workspace.routes.WorkspaceManager",
        return_value=mock_manager,
    )
    mock_storage = AsyncMock()
    mock_storage.get_download_url.return_value = "/api/fallback"
    mock_storage.retrieve_stream = MagicMock(
        return_value=_stream_of(FileNotFoundError("File not found"))
    )
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace_storage",
        return_value=mock_storage,
    )

    response = client.get("/files/file-001/download")
    assert response.status_code == 404


@pytest.mark.asyncio
async def test_a_download_reads_storage_only_as_its_body_is_taken(mocker):
    from backend.api.features.workspace.routes import create_file_download_response

    chunks = [b"first", b"second", b"third"]
    taken: list[bytes] = []

    async def retrieve_stream(_: str) -> AsyncIterator[bytes]:
        for chunk in chunks:
            taken.append(chunk)
            yield chunk

    storage = AsyncMock()
    storage.retrieve_stream = retrieve_stream
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace_storage",
        return_value=storage,
    )

    response = await create_file_download_response(
        _make_file(storage_path="local://ws/file-001/file.bin")
    )

    assert taken == chunks[:1]
    assert await _read_body(response) == b"".join(chunks)
    assert taken == chunks


def test_download_file_sends_a_local_file_in_full(mocker, tmp_path):
    content = bytes(range(256)) * (STREAM_CHUNK_BYTES // 256) * 2 + b"tail"
    (tmp_path / "ws-001" / "file-001").mkdir(parents=True)
    (tmp_path / "ws-001" / "file-001" / "a.bin").write_bytes(content)
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace",
        return_value=_make_workspace(),
    )
    _reads_file(mocker, _make_file(storage_path="local://ws-001/file-001/a.bin"))
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace_storage",
        return_value=LocalWorkspaceStorage(str(tmp_path)),
    )

    response = client.get("/files/file-001/download")

    assert response.status_code == 200
    assert response.content == content


async def _stream_of(*chunks: bytes | Exception) -> AsyncIterator[bytes]:
    for chunk in chunks:
        if isinstance(chunk, Exception):
            raise chunk
        yield chunk


async def _read_body(response: fastapi.Response) -> bytes:
    assert isinstance(response, fastapi.responses.StreamingResponse)
    return b"".join([bytes(chunk) async for chunk in response.body_iterator])


# -- list_workspace_files: expert filter + attribution --


@patch("backend.api.features.workspace.routes.resolve_expert_workspace_scope")
@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_filters_to_the_experts_own_conversations(
    mock_manager_cls, mock_get_workspace, mock_resolve_scope, test_user_id
):
    mock_get_workspace.return_value = _make_workspace(user_id=test_user_id)
    mock_resolve_scope.return_value = WorkspaceScope(
        expert_id="expert-a",
        session_ids=["s1", "s2"],
        delegated_session_ids=["delegated"],
    )
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = []
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files?expert_id=expert-a&q=plan")
    assert response.status_code == 200
    mock_resolve_scope.assert_awaited_once_with(test_user_id, "expert-a")
    mock_instance.list_files.assert_called_once_with(
        limit=201,
        offset=0,
        include_all_sessions=True,
        name_contains="plan",
        metadata_equals=None,
        metadata_not_equals=None,
        folder_id=None,
        root_only=False,
        allowed_path_prefixes=["/sessions/s1/", "/sessions/s2/"],
        include_user_files=False,
        include_internal=False,
    )


@patch("backend.api.features.workspace.routes.resolve_expert_workspace_scope")
@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_unowned_expert_lists_nothing(
    mock_manager_cls, mock_get_workspace, mock_resolve_scope
):
    mock_get_workspace.return_value = _make_workspace()
    mock_resolve_scope.return_value = WorkspaceScope(expert_id="expert-x")
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = []
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files?expert_id=expert-x")
    assert response.status_code == 200
    assert response.json()["files"] == []
    # Both branches of the filter fail closed: no session prefixes, and the
    # user-files grant is carried by the scope, never inferred from expert_id.
    assert mock_instance.list_files.call_args.kwargs["allowed_path_prefixes"] == []
    assert mock_instance.list_files.call_args.kwargs["include_user_files"] is False


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
def test_list_files_rejects_expert_id_with_session_id(mock_get_workspace):
    """Both name which conversations to show, so combining them is ambiguous."""
    response = client.get("/files?expert_id=expert-a&session_id=sess-1")
    assert response.status_code == 400
    assert "expert_id" in response.json()["detail"]
    mock_get_workspace.assert_not_called()


@pytest.mark.parametrize("query", ["folder_id=fld-1", "root_only=true"])
@patch("backend.api.features.workspace.routes.resolve_expert_workspace_scope")
@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_combines_expert_id_with_the_folder_filters(
    mock_manager_cls, mock_get_workspace, mock_resolve_scope, query
):
    """A folder selects across the whole workspace, which is exactly the axis
    the picker needs while filtered to one expert."""
    mock_get_workspace.return_value = _make_workspace()
    mock_resolve_scope.return_value = WorkspaceScope(
        expert_id="expert-a", session_ids=["s1"], reads_user_files=True
    )
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = []
    mock_manager_cls.return_value = mock_instance

    response = client.get(f"/files?expert_id=expert-a&{query}&include_user_files=true")

    assert response.status_code == 200
    kwargs = mock_instance.list_files.call_args.kwargs
    assert kwargs["allowed_path_prefixes"] == ["/sessions/s1/"]
    assert kwargs["include_user_files"] is True


@pytest.mark.parametrize(
    "query,expected",
    [
        ("expert_id=expert-a", False),
        ("expert_id=expert-a&include_user_files=true", True),
    ],
)
@patch("backend.api.features.workspace.routes.resolve_expert_workspace_scope")
@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_spans_the_users_own_files_only_when_asked(
    mock_manager_cls, mock_get_workspace, mock_resolve_scope, query, expected
):
    """Opt-in: a view already filtered to one expert keeps showing that
    expert's files, so the existing "From: <expert>" tab does not silently
    start listing every upload the user ever made."""
    mock_get_workspace.return_value = _make_workspace()
    mock_resolve_scope.return_value = WorkspaceScope(
        expert_id="expert-a", session_ids=["s1"], reads_user_files=True
    )
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = []
    mock_manager_cls.return_value = mock_instance

    response = client.get(f"/files?{query}")

    assert response.status_code == 200
    assert mock_instance.list_files.call_args.kwargs["include_user_files"] is expected


@patch("backend.api.features.workspace.routes.resolve_expert_workspace_scope")
@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_include_user_files_cannot_widen_a_revoked_experts_listing(
    mock_manager_cls, mock_get_workspace, mock_resolve_scope
):
    """The scope decides: asking for user files does not grant them."""
    mock_get_workspace.return_value = _make_workspace()
    mock_resolve_scope.return_value = WorkspaceScope(expert_id="expert-x")
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = []
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files?expert_id=expert-x&include_user_files=true")

    assert response.status_code == 200
    assert mock_instance.list_files.call_args.kwargs["include_user_files"] is False


@patch("backend.api.features.workspace.routes.get_or_create_workspace")
def test_list_files_rejects_include_user_files_without_an_expert(mock_get_workspace):
    response = client.get("/files?include_user_files=true")
    assert response.status_code == 400
    assert "include_user_files" in response.json()["detail"]
    mock_get_workspace.assert_not_called()


@patch("backend.api.features.workspace.routes.get_chat_session_sources")
@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_attributes_each_file_to_its_expert(
    mock_manager_cls, mock_get_workspace, mock_expert_ids, test_user_id
):
    mock_get_workspace.return_value = _make_workspace(user_id=test_user_id)
    mock_expert_ids.return_value = {
        "sess-a": ChatSessionSource(
            expert_id="expert-a", opens=True, title="Plan the launch"
        ),
        "sess-p": ChatSessionSource(expert_id=None, opens=True, title=None),
    }
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = [
        _make_file(id="f1", path="/sessions/sess-a/plan.md"),
        _make_file(id="f2", path="/sessions/sess-p/notes.md"),
        _make_file(id="f3", path="/report.pdf"),
    ]
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files")
    assert response.status_code == 200
    assert [f["expert_id"] for f in response.json()["files"]] == [
        "expert-a",
        None,
        None,
    ]
    # Scoped to the active organization, as the chat page is.
    mock_expert_ids.assert_awaited_once_with(
        test_user_id,
        ["sess-a", "sess-p"],
        organization_id="test-org",
        team_id="test-team",
        with_team_ids=None,
    )


@patch("backend.api.features.workspace.routes.get_chat_session_sources")
@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_returns_the_source_chat_of_each_file(
    mock_manager_cls, mock_get_workspace, mock_sources, test_user_id
):
    """Two files with the same name in different chats can be told apart."""
    mock_get_workspace.return_value = _make_workspace(user_id=test_user_id)
    mock_sources.return_value = {
        "sess-a": ChatSessionSource(
            expert_id="expert-a", opens=True, title="Plan the launch"
        ),
        "sess-b": ChatSessionSource(expert_id=None, opens=True, title=None),
        # A reset expert's archived chat: still the expert's, but not opened.
        "sess-r": ChatSessionSource(expert_id="expert-r"),
    }
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = [
        _make_file(id="f1", name="report.md", path="/sessions/sess-a/report.md"),
        _make_file(id="f2", name="report.md", path="/sessions/sess-b/report.md"),
        _make_file(id="f3", name="report.md", path="/sessions/sess-r/report.md"),
        # A chat the lookup left out (deleted, someone else's, or in another
        # organization) has nothing to link to.
        _make_file(id="f4", name="report.md", path="/sessions/gone/report.md"),
        _make_file(id="f5", name="report.md", path="/report.md"),
    ]
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files")
    assert response.status_code == 200
    files = response.json()["files"]
    assert [(f["expert_id"], f["session_id"], f["session_title"]) for f in files] == [
        ("expert-a", "sess-a", "Plan the launch"),
        (None, "sess-b", None),
        ("expert-r", None, None),
        (None, None, None),
        (None, None, None),
    ]


@patch("backend.api.features.workspace.routes.get_chat_session_sources")
@patch("backend.api.features.workspace.routes.get_or_create_workspace")
@patch("backend.api.features.workspace.routes.WorkspaceManager")
def test_list_files_skips_the_session_lookup_without_session_paths(
    mock_manager_cls, mock_get_workspace, mock_expert_ids
):
    mock_get_workspace.return_value = _make_workspace()
    mock_instance = AsyncMock()
    mock_instance.list_files.return_value = [_make_file(id="f1", path="/report.pdf")]
    mock_manager_cls.return_value = mock_instance

    response = client.get("/files")
    assert response.status_code == 200
    assert response.json()["files"][0]["expert_id"] is None
    mock_expert_ids.assert_not_called()


# -- rename_workspace_file tests --


def _unique_violation() -> UniqueViolationError:
    return UniqueViolationError(
        {"user_facing_error": {"message": "Unique constraint failed: (`path`)"}}
    )


@patch("backend.api.features.workspace.routes.get_chat_session_sources")
@patch("backend.api.features.workspace.routes.rename_workspace_file")
@patch("backend.api.features.workspace.routes.get_workspace")
def test_rename_file_success(
    mock_get_workspace, mock_rename, mock_expert_ids, mocker, test_user_id
):
    _reads_file(mocker, _make_file())
    mock_get_workspace.return_value = _make_workspace()
    mock_rename.return_value = _make_file(
        id="f1", name="plan.md", path="/sessions/sess-a/plan.md"
    )
    mock_expert_ids.return_value = {
        "sess-a": ChatSessionSource(
            expert_id="expert-a", opens=True, title="Plan the launch"
        )
    }

    response = client.patch("/files/f1", json={"name": "  plan.md "})
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "plan.md"
    assert data["path"] == "/sessions/sess-a/plan.md"
    assert data["expert_id"] == "expert-a"
    assert (data["session_id"], data["session_title"]) == ("sess-a", "Plan the launch")
    mock_rename.assert_awaited_once_with(
        "f1", "ws-001", "plan.md", organization_id="test-org", team_id="test-team"
    )
    mock_expert_ids.assert_awaited_once_with(
        test_user_id,
        ["sess-a"],
        organization_id="test-org",
        team_id="test-team",
        with_team_ids=None,
    )


@pytest.mark.parametrize("path", _SHARED_PATHS)
@patch("backend.api.features.workspace.routes.rename_workspace_file")
@patch("backend.api.features.workspace.routes.get_workspace")
def test_rename_file_refuses_a_shared_skill_file(
    mock_get_workspace, mock_rename, mocker, path
):
    _reads_file(mocker, _make_file(path=path))
    mock_get_workspace.return_value = _make_workspace()

    response = client.patch("/files/f1", json={"name": "other.md"})

    assert response.status_code == 409
    assert "/api/skills/_shared" in response.json()["detail"]
    mock_rename.assert_not_awaited()


@patch("backend.api.features.workspace.routes.rename_workspace_file")
@patch("backend.api.features.workspace.routes.get_workspace")
def test_rename_file_not_found(mock_get_workspace, mock_rename, mocker):
    _reads_file(mocker, None)
    mock_get_workspace.return_value = _make_workspace()
    mock_rename.return_value = None

    response = client.patch("/files/missing", json={"name": "plan.md"})
    assert response.status_code == 404
    assert "File not found" in response.text


@patch("backend.api.features.workspace.routes.rename_workspace_file")
@patch("backend.api.features.workspace.routes.get_workspace")
def test_rename_file_conflict(mock_get_workspace, mock_rename, mocker):
    _reads_file(mocker, _make_file())
    mock_get_workspace.return_value = _make_workspace()
    mock_rename.side_effect = _unique_violation()

    response = client.patch("/files/f1", json={"name": "taken.md"})
    assert response.status_code == 409
    assert "already exists" in response.text


@pytest.mark.parametrize(
    "name",
    ["", "   ", ".", "..", "a/b.txt", "a\\b.txt", "bad\x00name.txt", "\x00"],
)
@patch("backend.api.features.workspace.routes.rename_workspace_file")
@patch("backend.api.features.workspace.routes.get_workspace")
def test_rename_file_rejects_bad_names(mock_get_workspace, mock_rename, name):
    response = client.patch("/files/f1", json={"name": name})
    assert response.status_code == 422
    mock_rename.assert_not_called()


@patch("backend.api.features.workspace.routes.rename_workspace_file")
@patch("backend.api.features.workspace.routes.get_workspace")
def test_rename_file_reports_skill_capacity_conflict(
    mock_get_workspace, mock_rename, mocker
):
    _reads_file(mocker, _make_file())
    mock_get_workspace.return_value = _make_workspace()
    mock_rename.side_effect = SkillLimitError("Skill limit reached (150 saved skills).")
    response = client.patch("/files/f1", json={"name": "SKILL.md"})
    assert response.status_code == 409
    assert response.json()["detail"] == "Skill limit reached (150 saved skills)."
