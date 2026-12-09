"""v2 credential creation checks a login's scope and refuses blank secrets."""

from unittest.mock import AsyncMock, Mock

import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from prisma.enums import APIKeyPermission

from backend.util import posthog_client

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
        "backend.api.external.v2.tenancy.enforce_payment_paywall",
        new_callable=AsyncMock,
    )
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def create(mocker: pytest_mock.MockFixture) -> AsyncMock:
    return mocker.patch.object(
        credentials_mod.creds_manager, "create", new_callable=AsyncMock
    )


@pytest.fixture
def capture(mocker: pytest_mock.MockFixture) -> Mock:
    posthog = Mock()
    mocker.patch.object(posthog_client, "get_posthog_client", return_value=posthog)
    return posthog.capture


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


def test_created_credential_is_reported(create: AsyncMock, capture: Mock):
    response = client.post("/integrations/credentials", json=_api_key("sk-x"))

    assert response.status_code == 201
    (connected,) = [
        c.kwargs["properties"]
        for c in capture.call_args_list
        if c.kwargs["event"] == "integration_connected"
    ]
    assert connected["provider"] == "openai"
    assert connected["credential_type"] == "api_key"
    assert connected["method"] == "manual"
    assert connected["surface"] == "api"
