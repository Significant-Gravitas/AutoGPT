"""v2 credential creation checks a login's scope and refuses blank secrets.

Also tests InvalidInputError handling for HTTP 400 responses.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, Mock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from prisma.enums import APIKeyPermission

from backend.util.exceptions import InvalidInputError
from backend.util.posthog_test_helpers import sent_properties

from ..errors import add_v2_exception_handlers
from ..tenancy import TenantContext, require_auth
from . import credentials as credentials_mod
from .credentials import credentials_router

app = fastapi.FastAPI()
app.include_router(credentials_router, prefix="/integrations")
add_v2_exception_handlers(app)
client = fastapi.testclient.TestClient(app, raise_server_exceptions=False)


@pytest.fixture(autouse=True)
def _auth(mocker: pytest_mock.MockFixture):
    async def fake_auth() -> TenantContext:
        return TenantContext(
            user_id="user-1",
            scopes=list(APIKeyPermission),
            type="api_key",
            organization_id="org-1",
        )

    app.dependency_overrides[require_auth] = fake_auth
    mocker.patch(
        "backend.api.external.v2.tenancy.enforce_entitlement",
        new_callable=AsyncMock,
    )

    # The live checks a credential read or change takes, letting it through;
    # `api/request_path/v2_credential_scope_test.py` runs them for real.
    @asynccontextmanager
    async def allowed(*_args, **_kwargs) -> AsyncIterator[bool]:
        yield True

    mocker.patch.object(credentials_mod, "live_resource_access_barrier", allowed)
    mocker.patch.object(credentials_mod, "live_resource_permission_barrier", allowed)
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def create(mocker: pytest_mock.MockFixture) -> AsyncMock:
    return mocker.patch.object(
        credentials_mod.creds_manager, "create", new_callable=AsyncMock
    )


def _login(provider: str, scope: str | None) -> dict:
    body = {
        "type": "user_password",
        "provider": provider,
        "title": "t",
        "username": "u",
        "password": "p",
    }
    if scope is not None:
        body["scope"] = scope
    return body


@pytest.mark.parametrize(
    "provider, scope",
    [
        ("smtp", None),
        ("smtp", ""),
        ("smtp", "smtp.example.com"),
        ("smtp", "smtp://*.example.com"),
        ("smtp", "postgresql://smtp.example.com"),
        ("database", None),
        ("database", "db.example.com:5432"),
        ("database", "smtp://db.example.com"),
    ],
)
def test_login_without_a_valid_scope_is_rejected(
    create: AsyncMock, provider: str, scope: str | None
):
    response = client.post("/integrations/credentials", json=_login(provider, scope))

    assert response.status_code == 422
    create.assert_not_awaited()


@pytest.mark.parametrize(
    "provider, scope",
    [
        ("smtp", "smtp://smtp.example.com:587"),
        ("database", "postgresql://db.example.com:5432"),
        ("database", "mysql://db.example.com"),
    ],
)
def test_login_with_a_scope_stores_it(create: AsyncMock, provider: str, scope: str):
    response = client.post("/integrations/credentials", json=_login(provider, scope))

    assert response.status_code == 201
    stored = create.await_args.args[1]
    assert stored.provider == provider
    assert stored.scope == scope


def _api_key(api_key: str, title: str = "t") -> dict:
    return {"type": "api_key", "provider": "openai", "title": title, "api_key": api_key}


@pytest.mark.parametrize(
    "body",
    [
        {**_api_key("sk-x"), "provider": "ProviderName.OPENAI"},
        {**_login("smtp", None), "provider": "ProviderName.SMTP"},
    ],
)
def test_provider_in_the_python_3_13_form_is_rejected(create: AsyncMock, body: dict):
    response = client.post("/integrations/credentials", json=body)

    assert response.status_code == 422
    create.assert_not_awaited()


def test_blank_secret_is_rejected_and_nothing_stored(create: AsyncMock):
    response = client.post("/integrations/credentials", json=_api_key("   "))

    assert response.status_code == 422
    assert response.json()["error"]["message"] == "API key must not be empty"
    create.assert_not_awaited()


def test_padded_secret_is_stored_stripped(create: AsyncMock):
    response = client.post(
        "/integrations/credentials", json=_api_key(" sk-padded \n", title=" K ")
    )

    assert response.status_code == 201
    stored = create.await_args.args[1]
    assert stored.api_key.get_secret_value() == "sk-padded"
    assert stored.title == "K"
    assert "sk-padded" not in response.text


def test_created_credential_is_reported(create: AsyncMock, posthog_capture: Mock):
    response = client.post("/integrations/credentials", json=_api_key("sk-x"))

    assert response.status_code == 201
    (connected,) = sent_properties(posthog_capture, "integration_connected")
    assert connected["provider"] == "openai"
    assert connected["credential_type"] == "api_key"
    assert connected["method"] == "manual"
    assert connected["surface"] == "api"


def test_create_credential_returns_400_on_invalid_input_error(create: AsyncMock):
    create.side_effect = InvalidInputError("Invalid input data")
    response = client.post(
        "/integrations/credentials",
        json={
            "type": "api_key",
            "provider": "openai",
            "title": "New Key",
            "api_key": "sk-newsecret",
        },
    )

    assert response.status_code == 400
    assert response.json()["error"]["message"] == "Invalid input data"
