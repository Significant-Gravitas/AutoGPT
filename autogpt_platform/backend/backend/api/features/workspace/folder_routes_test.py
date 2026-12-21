from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import fastapi
import fastapi.testclient
import pytest

from backend.api.features.library.exceptions import (
    FolderAlreadyExistsError,
    FolderValidationError,
)
from backend.api.features.workspace.folder_routes import router
from backend.data.workspace import Workspace, WorkspaceFile
from backend.data.workspace_folder import UNCHANGED, WorkspaceFolder
from backend.util.exceptions import NotFoundError

app = fastapi.FastAPI()
# The router owns its /folders prefix (see folder_routes.py), so mounting it
# plainly here exercises the same /folders/* paths the app serves.
app.include_router(router)


@app.exception_handler(FolderAlreadyExistsError)
async def _folder_exists_handler(
    request: fastapi.Request, exc: FolderAlreadyExistsError
) -> fastapi.responses.JSONResponse:
    return fastapi.responses.JSONResponse(status_code=409, content={"detail": str(exc)})


@app.exception_handler(FolderValidationError)
async def _folder_invalid_handler(
    request: fastapi.Request, exc: FolderValidationError
) -> fastapi.responses.JSONResponse:
    return fastapi.responses.JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(NotFoundError)
async def _not_found_handler(
    request: fastapi.Request, exc: NotFoundError
) -> fastapi.responses.JSONResponse:
    return fastapi.responses.JSONResponse(status_code=404, content={"detail": str(exc)})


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
    """The caller may still act in their workspace."""
    mocker.patch(
        "backend.api.features.workspace.folder_routes.credit_db",
        return_value=MagicMock(has_live_resource_access=AsyncMock(return_value=True)),
    )


def _make_workspace() -> Workspace:
    return Workspace(
        id="ws-001",
        user_id="test-user-id",
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


def _make_folder(**overrides) -> WorkspaceFolder:
    defaults = {
        "id": "fld-1",
        "workspace_id": "ws-001",
        "name": "Reports",
        "icon": None,
        "created_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "updated_at": datetime(2026, 1, 1, tzinfo=timezone.utc),
        "file_count": 0,
    }
    defaults.update(overrides)
    return WorkspaceFolder(**defaults)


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
    }
    defaults.update(overrides)
    return WorkspaceFile(**defaults)


def test_list_folders_returns_folders(mocker):
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    mocker.patch(
        "backend.api.features.workspace.folder_routes.list_workspace_folders",
        AsyncMock(return_value=[_make_folder(file_count=3)]),
    )

    response = client.get("/folders")
    assert response.status_code == 200
    data = response.json()
    assert len(data["folders"]) == 1
    assert data["folders"][0]["id"] == "fld-1"
    assert data["folders"][0]["file_count"] == 3


def test_create_folder_success(mocker):
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    create = mocker.patch(
        "backend.api.features.workspace.folder_routes.create_folder",
        AsyncMock(return_value=_make_folder(name="Invoices")),
    )

    response = client.post("/folders", json={"name": "Invoices"})
    assert response.status_code == 201
    assert response.json()["name"] == "Invoices"
    create.assert_awaited_once_with(
        workspace_id="ws-001",
        name="Invoices",
        icon=None,
        organization_id="test-org",
        team_id="test-team",
        parent_id=None,
    )


def test_create_folder_name_conflict_returns_409(mocker):
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    mocker.patch(
        "backend.api.features.workspace.folder_routes.create_folder",
        AsyncMock(side_effect=FolderAlreadyExistsError("exists")),
    )

    response = client.post("/folders", json={"name": "Reports"})
    assert response.status_code == 409


def test_update_folder_success(mocker):
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    update = mocker.patch(
        "backend.api.features.workspace.folder_routes.apply_folder_update",
        AsyncMock(return_value=_make_folder(name="Renamed")),
    )

    response = client.patch("/folders/fld-1", json={"name": "Renamed"})
    assert response.status_code == 200
    assert response.json()["name"] == "Renamed"
    update.assert_awaited_once_with(
        folder_id="fld-1",
        workspace_id="ws-001",
        name="Renamed",
        icon=UNCHANGED,
        organization_id="test-org",
        team_id="test-team",
        parent_id=UNCHANGED,
    )


def test_update_folder_not_found_returns_404(mocker):
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    mocker.patch(
        "backend.api.features.workspace.folder_routes.apply_folder_update",
        AsyncMock(side_effect=NotFoundError("nope")),
    )

    response = client.patch("/folders/missing", json={"name": "X"})
    assert response.status_code == 404


def test_delete_folder_returns_204(mocker):
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    delete = mocker.patch(
        "backend.api.features.workspace.folder_routes.delete_folder",
        AsyncMock(return_value=None),
    )

    response = client.delete("/folders/fld-1")
    assert response.status_code == 204
    delete.assert_awaited_once_with(
        folder_id="fld-1",
        workspace_id="ws-001",
        organization_id="test-org",
        team_id="test-team",
    )


def test_bulk_move_files_returns_updated_files(mocker):
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    move = mocker.patch(
        "backend.api.features.workspace.folder_routes.bulk_move_files_to_folder",
        AsyncMock(return_value=[_make_file(id="f1", folder_id="fld-1")]),
    )

    response = client.post(
        "/folders/files/bulk-move",
        json={"file_ids": ["f1"], "folder_id": "fld-1"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data[0]["id"] == "f1"
    assert data[0]["folder_id"] == "fld-1"
    move.assert_awaited_once_with(
        workspace_id="ws-001",
        file_ids=["f1"],
        folder_id="fld-1",
        organization_id="test-org",
        team_id="test-team",
    )


def test_bulk_move_rejects_empty_folder_id():
    """An empty-string folder_id is rejected at validation (422), not passed
    through to a foreign-key error."""
    response = client.post(
        "/folders/files/bulk-move",
        json={"file_ids": ["f1"], "folder_id": ""},
    )
    assert response.status_code == 422


def test_bulk_move_files_to_root(mocker):
    """folder_id omitted means move to root (None)."""
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    move = mocker.patch(
        "backend.api.features.workspace.folder_routes.bulk_move_files_to_folder",
        AsyncMock(return_value=[]),
    )

    response = client.post("/folders/files/bulk-move", json={"file_ids": ["f1"]})
    assert response.status_code == 200
    move.assert_awaited_once_with(
        workspace_id="ws-001",
        file_ids=["f1"],
        folder_id=None,
        organization_id="test-org",
        team_id="test-team",
    )


def test_create_folder_under_a_parent(mocker):
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    create = mocker.patch(
        "backend.api.features.workspace.folder_routes.create_folder",
        AsyncMock(return_value=_make_folder(name="2026")),
    )

    response = client.post("/folders", json={"name": "2026", "parent_id": "invoices"})

    assert response.status_code == 201
    create.assert_awaited_once_with(
        workspace_id="ws-001",
        name="2026",
        icon=None,
        parent_id="invoices",
        organization_id="test-org",
        team_id="test-team",
    )


def test_update_folder_without_parent_id_does_not_move_it(mocker):
    """An absent field means "leave it where it is"; only a present one moves
    the folder, which a plain default could not express."""
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    update = mocker.patch(
        "backend.api.features.workspace.folder_routes.apply_folder_update",
        AsyncMock(return_value=_make_folder(name="Renamed")),
    )

    response = client.patch("/folders/fld-1", json={"name": "Renamed"})

    assert response.status_code == 200
    assert update.await_args.kwargs["parent_id"] is UNCHANGED


@pytest.mark.parametrize("destination", ["invoices", None])
def test_update_folder_moves_it_when_parent_id_is_present(mocker, destination):
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    update = mocker.patch(
        "backend.api.features.workspace.folder_routes.apply_folder_update",
        AsyncMock(return_value=_make_folder()),
    )

    response = client.patch("/folders/fld-1", json={"parent_id": destination})

    assert response.status_code == 200
    update.assert_awaited_once_with(
        folder_id="fld-1",
        workspace_id="ws-001",
        parent_id=destination,
        name=None,
        icon=UNCHANGED,
        organization_id="test-org",
        team_id="test-team",
    )


def test_update_folder_cycle_returns_400(mocker):
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    mocker.patch(
        "backend.api.features.workspace.folder_routes.apply_folder_update",
        AsyncMock(side_effect=FolderValidationError("cycle")),
    )

    response = client.patch("/folders/fld-1", json={"parent_id": "own-child"})

    assert response.status_code == 400


def test_create_folder_validation_error_returns_400(mocker):
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    mocker.patch(
        "backend.api.features.workspace.folder_routes.create_folder",
        AsyncMock(side_effect=FolderValidationError("limit reached")),
    )

    response = client.post("/folders", json={"name": "Deep"})

    assert response.status_code == 400


@pytest.mark.parametrize("blank_name", ["", "   ", "\t\n "])
def test_create_and_update_folder_reject_blank_names(mocker, blank_name: str):
    create = mocker.patch(
        "backend.api.features.workspace.folder_routes.create_folder",
        AsyncMock(),
    )
    update = mocker.patch(
        "backend.api.features.workspace.folder_routes.apply_folder_update",
        AsyncMock(),
    )

    create_resp = client.post("/folders", json={"name": blank_name})
    patch_resp = client.patch("/folders/fld-1", json={"name": blank_name})

    assert create_resp.status_code == 422
    assert patch_resp.status_code == 422
    create.assert_not_awaited()
    update.assert_not_awaited()


def test_create_and_update_folder_trim_surrounding_whitespace(mocker):
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    create = mocker.patch(
        "backend.api.features.workspace.folder_routes.create_folder",
        AsyncMock(return_value=_make_folder(name="Invoices")),
    )
    update = mocker.patch(
        "backend.api.features.workspace.folder_routes.apply_folder_update",
        AsyncMock(return_value=_make_folder(name="Renamed")),
    )

    create_resp = client.post("/folders", json={"name": "  Invoices  "})
    patch_resp = client.patch("/folders/fld-1", json={"name": "  Renamed  "})

    assert create_resp.status_code == 201
    assert patch_resp.status_code == 200
    assert create.await_args.kwargs["name"] == "Invoices"
    assert update.await_args.kwargs["name"] == "Renamed"


@pytest.mark.parametrize(
    ("body", "expected_icon"),
    [
        ({"name": "Renamed"}, UNCHANGED),
        ({"icon": None}, None),
        ({"icon": "star"}, "star"),
    ],
)
def test_update_folder_preserves_clears_or_sets_icon(mocker, body: dict, expected_icon):
    mocker.patch(
        "backend.api.features.workspace.folder_routes.get_or_create_workspace",
        AsyncMock(return_value=_make_workspace()),
    )
    update = mocker.patch(
        "backend.api.features.workspace.folder_routes.apply_folder_update",
        AsyncMock(return_value=_make_folder()),
    )

    response = client.patch("/folders/fld-1", json=body)

    assert response.status_code == 200
    assert update.await_args.kwargs["icon"] is expected_icon or (
        update.await_args.kwargs["icon"] == expected_icon
    )
