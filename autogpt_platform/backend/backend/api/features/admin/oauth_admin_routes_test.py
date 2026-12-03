"""The admin OAuth app routes, with the database mocked: who may call them,
what a registration is held to, and whose account owns a new app.

``oauth_admin_db_test.py`` runs the same routes against a real Postgres."""

from datetime import UTC, datetime
from unittest.mock import AsyncMock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.enums import APIKeyPermission

from backend.api.features.local_executor.oauth_app import RegistrationCheck
from backend.api.rest_api import app as rest_app
from backend.util.exceptions import ConflictError, NotFoundError

from .oauth_admin_mcp import AUTHORIZATION_SERVER_METADATA_PATH, MCPSignInCheck
from .oauth_admin_models import RegisteredOAuthApp
from .oauth_admin_routes import router

# Bad input reaches the client as the app-wide handlers map it (400, 404, 409).
app = fastapi.FastAPI(exception_handlers=rest_app.exception_handlers)
app.include_router(router)

client = fastapi.testclient.TestClient(app)

_MOCK_MODULE = "backend.api.features.admin.oauth_admin_routes"
_APP_ID = "0b5c2f3e-0000-4000-8000-000000000001"
_DATA_CALLS = (
    "list_oauth_apps",
    "create_oauth_app",
    "update_oauth_app",
    "delete_oauth_app",
    "check_local_executor_oauth_app",
    "ensure_local_executor_oauth_app",
    "check_mcp_sign_in",
)
_VALID_APP = {
    "name": "Zapier",
    "redirect_uris": ["https://zapier.com/callback"],
    "scopes": ["EXECUTE_GRAPH"],
}


@pytest.fixture(autouse=True)
def setup_app_admin_auth(mock_jwt_admin):
    app.dependency_overrides[get_jwt_payload] = mock_jwt_admin["get_jwt_payload"]
    yield
    app.dependency_overrides.clear()


@pytest.mark.parametrize(
    "method, path",
    [
        ("GET", "/admin/apps"),
        ("POST", "/admin/apps"),
        ("PATCH", f"/admin/apps/{_APP_ID}"),
        ("DELETE", f"/admin/apps/{_APP_ID}"),
        ("GET", "/admin/local-executor"),
        ("POST", "/admin/local-executor"),
        ("GET", "/admin/mcp"),
    ],
)
def test_every_route_refuses_a_non_admin(
    method: str, path: str, mock_jwt_user, mocker: pytest_mock.MockerFixture
) -> None:
    app.dependency_overrides[get_jwt_payload] = mock_jwt_user["get_jwt_payload"]
    data_calls = [
        mocker.patch(f"{_MOCK_MODULE}.{name}", new_callable=AsyncMock)
        for name in _DATA_CALLS
    ]

    response = client.request(method, path, json={**_VALID_APP, "is_active": False})

    assert response.status_code == 403
    for call in data_calls:
        call.assert_not_awaited()


def test_the_owner_is_the_admin_even_when_acting_as_another_user(
    admin_user_id: str, target_user_id: str, mocker: pytest_mock.MockerFixture
) -> None:
    create = mocker.patch(
        f"{_MOCK_MODULE}.create_oauth_app",
        new_callable=AsyncMock,
        return_value=_registered(owner_id=admin_user_id),
    )

    response = client.post(
        "/admin/apps",
        json=_VALID_APP,
        headers={"X-Act-As-User-Id": target_user_id},
    )

    assert response.status_code == 201
    assert create.await_args is not None
    assert create.await_args.kwargs["owner_id"] == admin_user_id


def test_registering_the_executor_makes_the_admin_its_owner(
    admin_user_id: str, target_user_id: str, mocker: pytest_mock.MockerFixture
) -> None:
    ensure = mocker.patch(
        f"{_MOCK_MODULE}.ensure_local_executor_oauth_app",
        new_callable=AsyncMock,
        return_value="created",
    )
    mocker.patch(
        f"{_MOCK_MODULE}.check_local_executor_oauth_app",
        new_callable=AsyncMock,
        return_value=RegistrationCheck(
            client_id="autogpt-local-executor", registered=True
        ),
    )

    response = client.post(
        "/admin/local-executor", headers={"X-Act-As-User-Id": target_user_id}
    )

    assert response.status_code == 200
    assert response.json() == {
        "client_id": "autogpt-local-executor",
        "registered": True,
        "problems": [],
        "must_reregister": False,
        "notes": [],
        "outcome": "created",
    }
    ensure.assert_awaited_once_with(admin_user_id)


@pytest.mark.parametrize("published", [False, True])
def test_the_mcp_check_is_told_whether_the_app_serving_it_publishes_its_endpoints(
    published: bool, mock_jwt_admin, mocker: pytest_mock.MockerFixture
) -> None:
    deployment = fastapi.FastAPI()
    deployment.include_router(router)
    deployment.dependency_overrides[get_jwt_payload] = mock_jwt_admin["get_jwt_payload"]
    if published:
        deployment.add_api_route(
            AUTHORIZATION_SERVER_METADATA_PATH, lambda: {}, methods=["GET"]
        )
    check = mocker.patch(
        f"{_MOCK_MODULE}.check_mcp_sign_in",
        new_callable=AsyncMock,
        return_value=MCPSignInCheck(
            server_url="https://backend.example.com/api/v2/mcp/",
            scopes=[APIKeyPermission.RUN_AGENT],
        ),
    )

    response = fastapi.testclient.TestClient(deployment).get("/admin/mcp")

    assert response.status_code == 200
    assert response.json() == {
        "server_url": "https://backend.example.com/api/v2/mcp/",
        "scopes": ["RUN_AGENT"],
        "apps": [],
        "problems": [],
        "notes": [],
    }
    check.assert_awaited_once_with(endpoints_published=published)


@pytest.mark.parametrize(
    "changes, field",
    [
        ({"redirect_uris": ["javascript:alert(1)"]}, "redirect_uris"),
        ({"redirect_uris": ["http://example.com/callback"]}, "redirect_uris"),
        ({"redirect_uris": ["https://user:pw@example.com/cb"]}, "redirect_uris"),
        ({"redirect_uris": ["https://example.com/cb#frag"]}, "redirect_uris"),
        (
            {"redirect_uris": ["https://example.com/cb", "https://example.com/cb"]},
            "redirect_uris",
        ),
        ({"redirect_uris": []}, "redirect_uris"),
        (
            {"redirect_uris": [f"https://example.com/{n}" for n in range(51)]},
            "redirect_uris",
        ),
        ({"redirect_uris": ["https://example.com/" + "a" * 2048]}, "redirect_uris"),
        ({"scopes": ["NOT_A_SCOPE"]}, "scopes"),
        ({"scopes": []}, "scopes"),
        ({"scopes": ["READ_GRAPH", "READ_GRAPH"]}, "scopes"),
        ({"client_id": "has space"}, "client_id"),
        ({"client_id": "slash/y"}, "client_id"),
        ({"client_id": ""}, "client_id"),
        ({"client_id": "a" * 129}, "client_id"),
        ({"name": ""}, "name"),
        ({"name": "   "}, "name"),
        ({"name": "a" * 101}, "name"),
        ({"description": "a" * 1001}, "description"),
        ({"grant_types": ["client_credentials"]}, "grant_types"),
    ],
)
def test_a_registration_the_authorize_endpoint_would_refuse_is_a_422(
    changes: dict, field: str, mocker: pytest_mock.MockerFixture
) -> None:
    create = mocker.patch(f"{_MOCK_MODULE}.create_oauth_app", new_callable=AsyncMock)

    response = client.post("/admin/apps", json={**_VALID_APP, **changes})

    assert response.status_code == 422
    assert field in {str(part) for e in response.json()["detail"] for part in e["loc"]}
    create.assert_not_awaited()


def test_loopback_and_localhost_http_redirects_are_accepted(
    admin_user_id: str, mocker: pytest_mock.MockerFixture
) -> None:
    create = mocker.patch(
        f"{_MOCK_MODULE}.create_oauth_app",
        new_callable=AsyncMock,
        return_value=_registered(owner_id=admin_user_id),
    )
    uris = ["http://localhost:41899/callback", "http://127.0.0.1:8080/cb"]

    response = client.post(
        "/admin/apps",
        json={**_VALID_APP, "redirect_uris": uris, "client_id": "my-app_1.0~x"},
    )

    assert response.status_code == 201
    assert create.await_args is not None
    request = create.await_args.args[0]
    assert request.redirect_uris == uris
    assert request.client_id == "my-app_1.0~x"


def test_a_taken_client_id_is_a_409(mocker: pytest_mock.MockerFixture) -> None:
    mocker.patch(
        f"{_MOCK_MODULE}.create_oauth_app",
        new_callable=AsyncMock,
        side_effect=ConflictError("The client ID 'taken' is already taken."),
    )

    response = client.post("/admin/apps", json={**_VALID_APP, "client_id": "taken"})

    assert response.status_code == 409


@pytest.mark.parametrize(
    "body",
    [
        {"name": "Zapier", "is_public": True},
        {"name": "Zapier", "client_id": "another"},
        {"name": "Zapier", "owner_id": "someone-else"},
        {"name": "Zapier", "client_secret": "agpt_secret_x"},
        {"name": "Zapier", "grant_types": ["client_credentials"]},
        {},
        {"name": None},
        {"redirect_uris": None},
        {"is_active": None},
        {"redirect_uris": ["http://example.com/cb"]},
    ],
)
def test_an_update_this_route_does_not_allow_is_a_422(
    body: dict, mocker: pytest_mock.MockerFixture
) -> None:
    update = mocker.patch(f"{_MOCK_MODULE}.update_oauth_app", new_callable=AsyncMock)

    response = client.patch(f"/admin/apps/{_APP_ID}", json=body)

    assert response.status_code == 422
    update.assert_not_awaited()


def test_an_update_passes_on_only_the_fields_sent(
    mocker: pytest_mock.MockerFixture,
) -> None:
    update = mocker.patch(
        f"{_MOCK_MODULE}.update_oauth_app",
        new_callable=AsyncMock,
        return_value=_registered(owner_id="admin-1"),
    )

    response = client.patch(
        f"/admin/apps/{_APP_ID}", json={"is_active": False, "description": None}
    )

    assert response.status_code == 200
    assert update.await_args is not None
    app_id, request = update.await_args.args
    assert app_id == _APP_ID
    assert request.model_fields_set == {"is_active", "description"}


@pytest.mark.parametrize(
    "method, name",
    [("PATCH", "update_oauth_app"), ("DELETE", "delete_oauth_app")],
)
def test_an_unknown_app_is_a_404(
    method: str, name: str, mocker: pytest_mock.MockerFixture
) -> None:
    mocker.patch(
        f"{_MOCK_MODULE}.{name}",
        new_callable=AsyncMock,
        side_effect=NotFoundError(f"OAuth app {_APP_ID} not found"),
    )

    response = client.request(
        method, f"/admin/apps/{_APP_ID}", json={"is_active": False}
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "query", ["page=0", "page_size=0", "page_size=101", f"search={'a' * 201}"]
)
def test_an_out_of_range_list_query_is_a_422(
    query: str, mocker: pytest_mock.MockerFixture
) -> None:
    listing = mocker.patch(f"{_MOCK_MODULE}.list_oauth_apps", new_callable=AsyncMock)

    response = client.get(f"/admin/apps?{query}")

    assert response.status_code == 422
    listing.assert_not_awaited()


def _registered(owner_id: str) -> RegisteredOAuthApp:
    return RegisteredOAuthApp(
        id=_APP_ID,
        name="Zapier",
        description=None,
        client_id="agpt_client_x",
        redirect_uris=["https://zapier.com/callback"],
        grant_types=["authorization_code", "refresh_token"],
        scopes=[APIKeyPermission.EXECUTE_GRAPH],
        is_active=True,
        is_public=False,
        created_at=datetime(2026, 12, 1, tzinfo=UTC),
        updated_at=datetime(2026, 12, 1, tzinfo=UTC),
        owner_id=owner_id,
        owner_email="test-admin@example.com",
        client_secret="agpt_secret_x",
    )
