"""
End-to-end integration tests for OAuth 2.0 Provider Endpoints.

These tests hit the actual API endpoints and database, testing the complete
OAuth flow from endpoint to database.

Tests cover:
1. Authorization endpoint - creating authorization codes
2. Token endpoint - exchanging codes for tokens and refreshing
3. Token introspection endpoint - checking token validity
4. Token revocation endpoint - revoking tokens
5. Complete OAuth flow end-to-end
"""

import asyncio
import base64
import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone
from typing import AsyncGenerator
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlparse

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.api_key.keysmith import APIKeySmith
from autogpt_libs.auth import get_user_id
from prisma.enums import APIKeyPermission
from prisma.models import AuthUser as PrismaAuthUser
from prisma.models import OAuthAccessToken as PrismaOAuthAccessToken
from prisma.models import OAuthApplication as PrismaOAuthApplication
from prisma.models import OAuthAuthorizationCode as PrismaOAuthAuthorizationCode
from prisma.models import OAuthRefreshToken as PrismaOAuthRefreshToken
from prisma.models import User as PrismaUser
from pytest_mock import MockerFixture

from backend.api.features.oauth import MAX_STATE_LENGTH
from backend.api.rest_api import app
from backend.data.auth.oauth import (
    ACCESS_TOKEN_PREFIX,
    InvalidClientError,
    InvalidGrantError,
    consume_authorization_code,
    create_access_token,
    create_authorization_code,
    create_refresh_token,
    refresh_tokens,
    validate_access_token,
)
from backend.data.user import is_user_banned

keysmith = APIKeySmith()


# ============================================================================
# Test Fixtures
# ============================================================================


@pytest.fixture(scope="session")
def test_user_id() -> str:
    """Test user ID for OAuth tests."""
    return str(uuid.uuid4())


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def test_user(server, test_user_id: str):
    """Create a test user in the database."""
    await PrismaUser.prisma().create(
        data={
            "id": test_user_id,
            "email": f"oauth-test-{test_user_id}@example.com",
            "name": "OAuth Test User",
        }
    )

    yield test_user_id

    # Cleanup - delete in correct order due to foreign key constraints.
    # Wrap in try/except because the event loop or Prisma engine may already
    # be closed during session teardown on Python 3.12+.
    try:
        await asyncio.gather(
            PrismaOAuthAccessToken.prisma().delete_many(where={"userId": test_user_id}),
            PrismaOAuthRefreshToken.prisma().delete_many(
                where={"userId": test_user_id}
            ),
            PrismaOAuthAuthorizationCode.prisma().delete_many(
                where={"userId": test_user_id}
            ),
        )
        await asyncio.gather(
            PrismaOAuthApplication.prisma().delete_many(
                where={"ownerId": test_user_id}
            ),
            PrismaUser.prisma().delete(where={"id": test_user_id}),
        )
    except RuntimeError:
        pass


@pytest_asyncio.fixture
async def test_oauth_app(test_user: str):
    """Create a test OAuth application in the database."""
    app_id = str(uuid.uuid4())
    client_id = f"test_client_{secrets.token_urlsafe(8)}"
    # Secret must start with "agpt_" prefix for keysmith verification to work
    client_secret_plaintext = f"agpt_secret_{secrets.token_urlsafe(16)}"
    client_secret_hash, client_secret_salt = keysmith.hash_key(client_secret_plaintext)

    await PrismaOAuthApplication.prisma().create(
        data={
            "id": app_id,
            "name": "Test OAuth App",
            "description": "Test application for integration tests",
            "clientId": client_id,
            "clientSecret": client_secret_hash,
            "clientSecretSalt": client_secret_salt,
            "redirectUris": [
                "https://example.com/callback",
                "http://localhost:3000/callback",
            ],
            "grantTypes": ["authorization_code", "refresh_token"],
            "scopes": [APIKeyPermission.EXECUTE_GRAPH, APIKeyPermission.READ_GRAPH],
            "ownerId": test_user,
            "isActive": True,
        }
    )

    yield {
        "id": app_id,
        "client_id": client_id,
        "client_secret": client_secret_plaintext,
        "redirect_uri": "https://example.com/callback",
    }

    # Cleanup is handled by test_user fixture (cascade delete)


@pytest_asyncio.fixture
async def test_public_oauth_app(test_user: str):
    """Create a secretless PKCE OAuth application for desktop-client tests."""
    app_id = str(uuid.uuid4())
    client_id = f"test_public_client_{secrets.token_urlsafe(8)}"
    placeholder_hash, placeholder_salt = keysmith.hash_key(
        f"agpt_unused_{secrets.token_urlsafe(16)}"
    )

    await PrismaOAuthApplication.prisma().create(
        data={
            "id": app_id,
            "name": "Test Public OAuth App",
            "description": "Secretless desktop application for integration tests",
            "clientId": client_id,
            "clientSecret": placeholder_hash,
            "clientSecretSalt": placeholder_salt,
            "redirectUris": ["http://localhost:41899/callback"],
            "grantTypes": ["authorization_code", "refresh_token"],
            "scopes": [APIKeyPermission.USE_TOOLS],
            "ownerId": test_user,
            "isActive": True,
            "isPublic": True,
        }
    )

    yield {
        "id": app_id,
        "client_id": client_id,
        "redirect_uri": "http://localhost:41899/callback",
    }


def generate_pkce() -> tuple[str, str]:
    """Generate PKCE code verifier and challenge."""
    verifier = secrets.token_urlsafe(32)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest())
        .decode("ascii")
        .rstrip("=")
    )
    return verifier, challenge


@pytest.fixture
def pkce_credentials() -> tuple[str, str]:
    """Generate PKCE code verifier and challenge as a fixture."""
    return generate_pkce()


@pytest_asyncio.fixture
async def client(server, test_user: str) -> AsyncGenerator[httpx.AsyncClient, None]:
    """
    Create an async HTTP client that talks directly to the FastAPI app.

    Uses ASGI transport so we don't need an actual HTTP server running.
    Also overrides get_user_id dependency to return our test user.

    Depends on `server` to ensure the DB is connected and `test_user` to ensure
    the user exists in the database before running tests.
    """

    # Override get_user_id dependency to return our test user
    def override_get_user_id():
        return test_user

    # Store original override if any
    original_override = app.dependency_overrides.get(get_user_id)

    # Set our override
    app.dependency_overrides[get_user_id] = override_get_user_id

    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as http_client:
            yield http_client
    finally:
        # Restore original override
        if original_override is not None:
            app.dependency_overrides[get_user_id] = original_override
        else:
            app.dependency_overrides.pop(get_user_id, None)


# ============================================================================
# Authorization Endpoint Integration Tests
# ============================================================================


@pytest.mark.asyncio(loop_scope="session")
async def test_authorize_creates_code_in_database(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
    pkce_credentials: tuple[str, str],
):
    """Test that authorization endpoint creates a code in the database."""
    verifier, challenge = pkce_credentials

    response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH", "READ_GRAPH"],
            "state": "test_state_123",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    assert response.status_code == 200
    redirect_url = response.json()["redirect_url"]

    # Parse the redirect URL to get the authorization code
    parsed = urlparse(redirect_url)
    query_params = parse_qs(parsed.query)

    assert "code" in query_params, f"Expected 'code' in query params: {query_params}"
    auth_code = query_params["code"][0]
    assert query_params["state"][0] == "test_state_123"

    # Verify code exists in database
    db_code = await PrismaOAuthAuthorizationCode.prisma().find_unique(
        where={"code": auth_code}
    )

    assert db_code is not None
    assert db_code.userId == test_user
    assert db_code.applicationId == test_oauth_app["id"]
    assert db_code.redirectUri == test_oauth_app["redirect_uri"]
    assert APIKeyPermission.EXECUTE_GRAPH in db_code.scopes
    assert APIKeyPermission.READ_GRAPH in db_code.scopes
    assert db_code.usedAt is None  # Not yet consumed
    assert db_code.codeChallenge == challenge
    assert db_code.codeChallengeMethod == "S256"


@pytest.mark.asyncio(loop_scope="session")
async def test_authorize_with_pkce_stores_challenge(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
    pkce_credentials: tuple[str, str],
):
    """Test that PKCE code challenge is stored correctly."""
    verifier, challenge = pkce_credentials

    response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "pkce_test_state",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    assert response.status_code == 200

    auth_code = parse_qs(urlparse(response.json()["redirect_url"]).query)["code"][0]

    # Verify PKCE challenge is stored
    db_code = await PrismaOAuthAuthorizationCode.prisma().find_unique(
        where={"code": auth_code}
    )

    assert db_code is not None
    assert db_code.codeChallenge == challenge
    assert db_code.codeChallengeMethod == "S256"


@pytest.mark.asyncio(loop_scope="session")
async def test_authorize_invalid_client_returns_error(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """An unknown client_id is refused outright: redirecting to a URI no
    registered client vouches for would make the platform an open redirect."""
    _, challenge = generate_pkce()

    response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": "nonexistent_client_id",
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "error_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    assert response.status_code == 400
    assert "redirect_url" not in response.json()


@pytest_asyncio.fixture
async def inactive_oauth_app(test_user: str):
    """Create an inactive test OAuth application in the database."""
    app_id = str(uuid.uuid4())
    client_id = f"inactive_client_{secrets.token_urlsafe(8)}"
    client_secret_plaintext = f"agpt_secret_{secrets.token_urlsafe(16)}"
    client_secret_hash, client_secret_salt = keysmith.hash_key(client_secret_plaintext)

    await PrismaOAuthApplication.prisma().create(
        data={
            "id": app_id,
            "name": "Inactive OAuth App",
            "description": "Inactive test application",
            "clientId": client_id,
            "clientSecret": client_secret_hash,
            "clientSecretSalt": client_secret_salt,
            "redirectUris": ["https://example.com/callback"],
            "grantTypes": ["authorization_code", "refresh_token"],
            "scopes": [APIKeyPermission.EXECUTE_GRAPH],
            "ownerId": test_user,
            "isActive": False,  # Inactive!
        }
    )

    yield {
        "id": app_id,
        "client_id": client_id,
        "client_secret": client_secret_plaintext,
        "redirect_uri": "https://example.com/callback",
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_authorize_inactive_app(
    client: httpx.AsyncClient,
    test_user: str,
    inactive_oauth_app: dict,
):
    """An inactive app is refused outright, as an unknown one is."""
    _, challenge = generate_pkce()

    response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": inactive_oauth_app["client_id"],
            "redirect_uri": inactive_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "inactive_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    assert response.status_code == 400
    assert "redirect_url" not in response.json()


@pytest.mark.asyncio(loop_scope="session")
async def test_authorize_invalid_redirect_uri(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test authorization with unregistered redirect_uri returns HTTP error."""
    _, challenge = generate_pkce()

    response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": "https://malicious.com/callback",
            "scopes": ["EXECUTE_GRAPH"],
            "state": "invalid_redirect_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    # Invalid redirect_uri should return HTTP 400, not a redirect
    assert response.status_code == 400
    assert "redirect_uri" in response.json()["detail"].lower()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "redirect_uri",
    [
        "javascript:alert(document.domain)",
        "https://example.com/callback.evil.test",
    ],
)
async def test_authorize_never_redirects_to_unregistered_uri(
    client: httpx.AsyncClient,
    test_oauth_app: dict,
    redirect_uri: str,
):
    """Client-controlled error paths never redirect to an unregistered URI."""
    _, challenge = generate_pkce()

    response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": redirect_uri,
            "scopes": ["EXECUTE_GRAPH"],
            "state": "malicious_redirect_test",
            "response_type": "token",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    assert response.status_code == 400
    assert "redirect_url" not in response.json()


@pytest.mark.asyncio(loop_scope="session")
async def test_authorize_rejects_dangerous_registered_redirect_uri(
    client: httpx.AsyncClient,
    test_oauth_app: dict,
):
    dangerous_redirect = "javascript:alert(document.domain)"
    await PrismaOAuthApplication.prisma().update(
        where={"id": test_oauth_app["id"]},
        data={"redirectUris": [test_oauth_app["redirect_uri"], dangerous_redirect]},
    )
    _, challenge = generate_pkce()

    response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": dangerous_redirect,
            "scopes": ["EXECUTE_GRAPH"],
            "state": "registered-dangerous-redirect",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
    )

    assert response.status_code == 400
    assert "redirect_url" not in response.json()


@pytest.mark.asyncio(loop_scope="session")
async def test_deny_authorization_uses_only_registered_redirect(
    client: httpx.AsyncClient,
    test_oauth_app: dict,
):
    accepted = await client.post(
        "/api/oauth/authorize/deny",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "state": "deny-state",
        },
    )
    rejected = await client.post(
        "/api/oauth/authorize/deny",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": "javascript:alert(document.domain)",
            "state": "deny-state",
        },
    )

    assert accepted.status_code == 200
    query = parse_qs(urlparse(accepted.json()["redirect_url"]).query)
    assert query["error"] == ["access_denied"]
    assert query["state"] == ["deny-state"]
    assert rejected.status_code == 400
    assert "redirect_url" not in rejected.json()


@pytest.mark.asyncio(loop_scope="session")
async def test_deny_accepts_any_state_authorize_accepts(
    client: httpx.AsyncClient,
    test_oauth_app: dict,
    pkce_credentials: tuple[str, str],
):
    """The consent page sends the same state to Approve and Deny, so a long
    one could be approved but not denied: Deny refused it with a 422 instead
    of telling the client. Both take the same bound now."""
    _verifier, challenge = pkce_credentials
    state = "s" * MAX_STATE_LENGTH
    approve_body = {
        "client_id": test_oauth_app["client_id"],
        "redirect_uri": test_oauth_app["redirect_uri"],
        "scopes": ["EXECUTE_GRAPH"],
        "response_type": "code",
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    deny_body = {
        "client_id": test_oauth_app["client_id"],
        "redirect_uri": test_oauth_app["redirect_uri"],
    }

    approved = await client.post(
        "/api/oauth/authorize", json={**approve_body, "state": state}
    )
    denied = await client.post(
        "/api/oauth/authorize/deny", json={**deny_body, "state": state}
    )
    too_long = [
        await client.post(path, json={**body, "state": state + "s"})
        for path, body in (
            ("/api/oauth/authorize", approve_body),
            ("/api/oauth/authorize/deny", deny_body),
        )
    ]

    assert approved.status_code == 200
    assert denied.status_code == 200
    query = parse_qs(urlparse(denied.json()["redirect_url"]).query)
    assert query["error"] == ["access_denied"]
    assert query["state"] == [state]
    assert [response.status_code for response in too_long] == [422, 422]


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "field, length",
    [("client_id", 2049), ("redirect_uri", 2049), ("state", MAX_STATE_LENGTH + 1)],
)
async def test_deny_authorization_refuses_oversized_fields(
    client: httpx.AsyncClient,
    test_oauth_app: dict,
    field: str,
    length: int,
):
    body = {
        "client_id": test_oauth_app["client_id"],
        "redirect_uri": test_oauth_app["redirect_uri"],
        "state": "deny-state",
        field: "x" * length,
    }

    response = await client.post("/api/oauth/authorize/deny", json=body)

    assert response.status_code == 422


@pytest.mark.asyncio(loop_scope="session")
async def test_app_info_rejects_an_unregistered_redirect_uri(
    client: httpx.AsyncClient,
    test_oauth_app: dict,
):
    """The consent page sends the user back only to an address the app registered."""
    response = await client.get(
        f"/api/oauth/app/{test_oauth_app['client_id']}",
        params={"redirect_uri": "https://malicious.com/callback"},
    )

    assert response.status_code == 400
    assert "redirect_uri" in response.json()["detail"]
    assert "example.com" not in response.text


@pytest.mark.asyncio(loop_scope="session")
async def test_app_info_accepts_a_registered_redirect_uri(
    client: httpx.AsyncClient,
    test_oauth_app: dict,
):
    response = await client.get(
        f"/api/oauth/app/{test_oauth_app['client_id']}",
        params={"redirect_uri": test_oauth_app["redirect_uri"]},
    )

    assert response.status_code == 200
    assert sorted(response.json()["scopes"]) == ["EXECUTE_GRAPH", "READ_GRAPH"]


@pytest.mark.asyncio(loop_scope="session")
async def test_authorize_invalid_scope(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test authorization with invalid scope value."""
    _, challenge = generate_pkce()

    response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["INVALID_SCOPE_NAME"],
            "state": "invalid_scope_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    assert response.status_code == 200
    query_params = parse_qs(urlparse(response.json()["redirect_url"]).query)
    assert query_params["error"][0] == "invalid_scope"


@pytest.mark.asyncio(loop_scope="session")
async def test_authorize_unauthorized_scope(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test authorization requesting scope not authorized for app."""
    _, challenge = generate_pkce()

    # The test_oauth_app only has EXECUTE_GRAPH and READ_GRAPH scopes
    # DELETE_GRAPH is not in the app's allowed scopes
    response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["DELETE_GRAPH"],  # Not authorized for this app
            "state": "unauthorized_scope_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    assert response.status_code == 200
    query_params = parse_qs(urlparse(response.json()["redirect_url"]).query)
    assert query_params["error"][0] == "invalid_scope"


@pytest.mark.asyncio(loop_scope="session")
async def test_authorize_unsupported_response_type(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test authorization with unsupported response_type."""
    _, challenge = generate_pkce()

    response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "unsupported_response_test",
            "response_type": "token",  # Implicit flow not supported
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    assert response.status_code == 200
    query_params = parse_qs(urlparse(response.json()["redirect_url"]).query)
    assert query_params["error"][0] == "unsupported_response_type"


# ============================================================================
# Token Endpoint Integration Tests - Authorization Code Grant
# ============================================================================


@pytest.mark.asyncio(loop_scope="session")
async def test_token_exchange_creates_tokens_in_database(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test that token exchange creates access and refresh tokens in database."""
    verifier, challenge = generate_pkce()

    # First get an authorization code
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH", "READ_GRAPH"],
            "state": "token_test_state",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]

    # Exchange code for tokens
    token_response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": verifier,
        },
    )

    assert token_response.status_code == 200
    tokens = token_response.json()

    assert "access_token" in tokens
    assert "refresh_token" in tokens
    assert tokens["token_type"] == "Bearer"
    assert "EXECUTE_GRAPH" in tokens["scopes"]
    assert "READ_GRAPH" in tokens["scopes"]

    # Verify access token exists in database (hashed)
    access_token_hash = hashlib.sha256(tokens["access_token"].encode()).hexdigest()
    db_access_token = await PrismaOAuthAccessToken.prisma().find_unique(
        where={"token": access_token_hash}
    )

    assert db_access_token is not None
    assert db_access_token.userId == test_user
    assert db_access_token.applicationId == test_oauth_app["id"]
    assert db_access_token.revokedAt is None

    # Verify refresh token exists in database (hashed)
    refresh_token_hash = hashlib.sha256(tokens["refresh_token"].encode()).hexdigest()
    db_refresh_token = await PrismaOAuthRefreshToken.prisma().find_unique(
        where={"token": refresh_token_hash}
    )

    assert db_refresh_token is not None
    assert db_refresh_token.userId == test_user
    assert db_refresh_token.applicationId == test_oauth_app["id"]
    assert db_refresh_token.revokedAt is None
    assert db_access_token.refreshFamilyId == db_refresh_token.familyId

    # Verify authorization code is marked as used
    db_code = await PrismaOAuthAuthorizationCode.prisma().find_unique(
        where={"code": auth_code}
    )
    assert db_code is not None
    assert db_code.usedAt is not None


@pytest.mark.asyncio(loop_scope="session")
async def test_public_client_accepts_shim_form_pkce_and_refresh(
    client: httpx.AsyncClient,
    test_public_oauth_app: dict,
):
    """The desktop shim can exchange and refresh with standard form encoding."""
    verifier, challenge = generate_pkce()
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_public_oauth_app["client_id"],
            "redirect_uri": test_public_oauth_app["redirect_uri"],
            "scopes": ["USE_TOOLS"],
            "state": "public_form_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
    )
    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]

    token_response = await client.post(
        "/api/oauth/token",
        data={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_public_oauth_app["redirect_uri"],
            "client_id": test_public_oauth_app["client_id"],
            "code_verifier": verifier,
        },
    )

    assert token_response.status_code == 200
    tokens = token_response.json()
    refresh_response = await client.post(
        "/api/oauth/token",
        data={
            "grant_type": "refresh_token",
            "refresh_token": tokens["refresh_token"],
            "client_id": test_public_oauth_app["client_id"],
        },
    )
    assert refresh_response.status_code == 200
    assert refresh_response.json()["access_token"] != tokens["access_token"]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_client_registered_without_refresh_cannot_refresh(
    client: httpx.AsyncClient,
    test_public_oauth_app: dict,
):
    """The refresh branch never read the registered grant types, so a public
    client, which refreshes without a secret, could rotate a refresh token
    its registration doesn't allow."""
    verifier, challenge = generate_pkce()
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_public_oauth_app["client_id"],
            "redirect_uri": test_public_oauth_app["redirect_uri"],
            "scopes": ["USE_TOOLS"],
            "state": "grant_types_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
    )
    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]
    tokens = (
        await client.post(
            "/api/oauth/token",
            data={
                "grant_type": "authorization_code",
                "code": auth_code,
                "redirect_uri": test_public_oauth_app["redirect_uri"],
                "client_id": test_public_oauth_app["client_id"],
                "code_verifier": verifier,
            },
        )
    ).json()
    await PrismaOAuthApplication.prisma().update(
        where={"id": test_public_oauth_app["id"]},
        data={"grantTypes": ["authorization_code"]},
    )

    refresh_response = await client.post(
        "/api/oauth/token",
        data={
            "grant_type": "refresh_token",
            "refresh_token": tokens["refresh_token"],
            "client_id": test_public_oauth_app["client_id"],
        },
    )

    assert refresh_response.status_code == 400
    assert "unauthorized_client" in refresh_response.json()["detail"]
    unrotated = await PrismaOAuthRefreshToken.prisma().find_unique(
        where={"token": hashlib.sha256(tokens["refresh_token"].encode()).hexdigest()}
    )
    assert unrotated is not None and unrotated.revokedAt is None


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "body",
    [b'{"grant_type": "authorization_code", "code": "sentinel-code', b"\xff\xfe\x00"],
    ids=["truncated-json", "not-utf8"],
)
async def test_a_token_request_body_that_is_not_json_is_refused_with_422(
    client: httpx.AsyncClient, body: bytes
):
    """The JSON branch read the body without catching a parse error, so a
    malformed body, or one that isn't UTF-8, came back as a 500."""
    response = await client.post(
        "/api/oauth/token",
        content=body,
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422
    assert response.json()["detail"][0]["type"] == "json_invalid"
    assert "sentinel-code" not in response.text


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("encoding", ["form", "json"])
async def test_invalid_token_request_does_not_echo_or_log_secrets(
    client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
    encoding: str,
):
    sentinels = {
        "grant_type": "sentinel-grant-secret",
        "refresh_token": "sentinel-refresh-secret",
        "client_secret": "sentinel-client-secret",
        "code_verifier": "sentinel-verifier-secret",
        "client_id": "sentinel-client-id",
    }

    if encoding == "form":
        response = await client.post("/api/oauth/token", data=sentinels)
    else:
        response = await client.post("/api/oauth/token", json=sentinels)

    assert response.status_code == 422
    for sentinel in sentinels.values():
        assert sentinel not in response.text
        assert sentinel not in caplog.text


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    ("grant_type", "right_secret", "status_code"),
    [
        ("authorization_code", False, 401),
        ("authorization_code", True, 400),
        ("refresh_token", False, 401),
        ("refresh_token", True, 400),
    ],
)
async def test_failed_grants_do_not_echo_or_log_secrets(
    client: httpx.AsyncClient,
    caplog: pytest.LogCaptureFixture,
    test_oauth_app: dict,
    grant_type: str,
    right_secret: bool,
    status_code: int,
):
    """A request that parses reaches the grant itself, whose client and grant
    errors build their own details; none may carry what the client sent."""
    sentinels = {
        "code": "sentinel-code-secret",
        "refresh_token": "sentinel-refresh-secret",
        "code_verifier": "sentinel-verifier-secret",
    }
    client_secret = (
        test_oauth_app["client_secret"] if right_secret else "sentinel-client-secret"
    )
    data = {
        "grant_type": grant_type,
        "client_id": test_oauth_app["client_id"],
        "client_secret": client_secret,
        **(
            {
                "code": sentinels["code"],
                "redirect_uri": test_oauth_app["redirect_uri"],
                "code_verifier": sentinels["code_verifier"],
            }
            if grant_type == "authorization_code"
            else {"refresh_token": sentinels["refresh_token"]}
        ),
    }

    response = await client.post("/api/oauth/token", data=data)

    assert response.status_code == status_code
    for sentinel in [*sentinels.values(), client_secret]:
        assert sentinel not in response.text
        assert sentinel not in caplog.text


@pytest.mark.asyncio(loop_scope="session")
async def test_public_client_form_rejects_wrong_pkce_verifier(
    client: httpx.AsyncClient,
    test_public_oauth_app: dict,
):
    """A public client remains bound to the challenge from authorization."""
    _, challenge = generate_pkce()
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_public_oauth_app["client_id"],
            "redirect_uri": test_public_oauth_app["redirect_uri"],
            "scopes": ["USE_TOOLS"],
            "state": "public_bad_pkce_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
    )
    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]

    response = await client.post(
        "/api/oauth/token",
        data={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_public_oauth_app["redirect_uri"],
            "client_id": test_public_oauth_app["client_id"],
            "code_verifier": "b" * 43,
        },
    )

    assert response.status_code == 400
    assert "pkce" in response.json()["detail"].lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_confidential_client_form_requires_valid_secret(
    client: httpx.AsyncClient,
    test_oauth_app: dict,
):
    """Form compatibility does not weaken confidential-client authentication."""
    verifier, challenge = generate_pkce()
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "confidential_form_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
    )
    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]
    payload = {
        "grant_type": "authorization_code",
        "code": auth_code,
        "redirect_uri": test_oauth_app["redirect_uri"],
        "client_id": test_oauth_app["client_id"],
        "code_verifier": verifier,
    }

    missing_secret = await client.post("/api/oauth/token", data=payload)
    assert missing_secret.status_code == 401

    token_response = await client.post(
        "/api/oauth/token",
        data={**payload, "client_secret": test_oauth_app["client_secret"]},
    )
    assert token_response.status_code == 200


@pytest.mark.asyncio(loop_scope="session")
async def test_authorization_code_cannot_be_reused(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test that authorization code can only be used once."""
    verifier, challenge = generate_pkce()

    # Get authorization code
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "reuse_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]

    # First exchange - should succeed
    first_response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": verifier,
        },
    )
    assert first_response.status_code == 200

    # Second exchange - should fail
    second_response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": verifier,
        },
    )
    assert second_response.status_code == 400
    assert "already used" in second_response.json()["detail"]


@pytest.mark.asyncio(loop_scope="session")
async def test_authorization_code_concurrent_redeem_succeeds_once(
    test_user: str,
    test_oauth_app: dict,
):
    """Two concurrent redeems of one code must not both succeed (#15287).

    The check-then-write in consume_authorization_code let both callers read
    usedAt=NULL and both mint tokens. Runs against the real DB.
    """
    for _ in range(20):
        code_info = await create_authorization_code(
            application_id=test_oauth_app["id"],
            user_id=test_user,
            scopes=[APIKeyPermission.EXECUTE_GRAPH],
            redirect_uri=test_oauth_app["redirect_uri"],
        )
        results = await asyncio.gather(
            *(
                consume_authorization_code(
                    code=code_info.code,
                    application_id=test_oauth_app["id"],
                    redirect_uri=test_oauth_app["redirect_uri"],
                )
                for _ in range(2)
            ),
            return_exceptions=True,
        )
        successes = [r for r in results if isinstance(r, tuple)]
        failures = [r for r in results if isinstance(r, InvalidGrantError)]
        assert len(successes) == 1, results
        assert len(failures) == 1, results
        assert successes[0][0] == test_user


@pytest.mark.asyncio(loop_scope="session")
async def test_token_endpoint_concurrent_code_exchange_issues_one_token_pair(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Concurrent POST /api/oauth/token with one code mints exactly one pair.

    Drives the real token endpoint (client auth, PKCE, DB) rather than the data
    layer, and checks the database: a lost race must not leave extra tokens.
    """
    verifier, challenge = generate_pkce()
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "concurrent_exchange_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )
    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]
    exchange = {
        "grant_type": "authorization_code",
        "code": auth_code,
        "redirect_uri": test_oauth_app["redirect_uri"],
        "client_id": test_oauth_app["client_id"],
        "client_secret": test_oauth_app["client_secret"],
        "code_verifier": verifier,
    }

    responses = await asyncio.gather(
        *(client.post("/api/oauth/token", json=exchange) for _ in range(3))
    )

    statuses = sorted(r.status_code for r in responses)
    assert statuses == [200, 400, 400], [r.text for r in responses]
    app_tokens = {"applicationId": test_oauth_app["id"], "userId": test_user}
    assert await PrismaOAuthAccessToken.prisma().count(where=app_tokens) == 1
    assert await PrismaOAuthRefreshToken.prisma().count(where=app_tokens) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_token_exchange_with_invalid_client_secret(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test that token exchange fails with invalid client secret."""
    verifier, challenge = generate_pkce()

    # Get authorization code
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "bad_secret_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]

    # Try to exchange with wrong secret
    response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": "wrong_secret",
            "code_verifier": verifier,
        },
    )

    assert response.status_code == 401


@pytest.mark.asyncio(loop_scope="session")
async def test_token_authorization_code_invalid_code(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test token exchange with invalid/nonexistent authorization code."""
    response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": "nonexistent_invalid_code_xyz",
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": "",
        },
    )

    assert response.status_code == 400
    assert "not found" in response.json()["detail"].lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_token_authorization_code_expired(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test token exchange with expired authorization code."""
    # Create an expired authorization code directly in the database
    expired_code = f"expired_code_{secrets.token_urlsafe(16)}"
    now = datetime.now(timezone.utc)

    await PrismaOAuthAuthorizationCode.prisma().create(
        data={
            "code": expired_code,
            "applicationId": test_oauth_app["id"],
            "userId": test_user,
            "scopes": [APIKeyPermission.EXECUTE_GRAPH],
            "redirectUri": test_oauth_app["redirect_uri"],
            "expiresAt": now - timedelta(hours=1),  # Already expired
        }
    )

    response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": expired_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": "",
        },
    )

    assert response.status_code == 400
    assert "expired" in response.json()["detail"].lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_token_authorization_code_redirect_uri_mismatch(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test token exchange with mismatched redirect_uri."""
    verifier, challenge = generate_pkce()

    # Get authorization code with one redirect_uri
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "redirect_mismatch_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]

    # Try to exchange with different redirect_uri
    # Note: localhost:3000 is in the app's registered redirect_uris
    response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            # Different redirect_uri from authorization request
            "redirect_uri": "http://localhost:3000/callback",
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": verifier,
        },
    )

    assert response.status_code == 400
    assert "redirect_uri" in response.json()["detail"].lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_token_authorization_code_pkce_failure(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
    pkce_credentials: tuple[str, str],
):
    """Test token exchange with PKCE verification failure (wrong verifier)."""
    verifier, challenge = pkce_credentials

    # Get authorization code with PKCE challenge
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "pkce_failure_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]

    # Try to exchange with wrong verifier
    response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": "wrong_verifier_that_does_not_match",
        },
    )

    assert response.status_code == 400
    assert "pkce" in response.json()["detail"].lower()

    # A failed verification must not consume the code: otherwise anyone who
    # intercepts it could burn the legitimate client's grant.
    retry = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": verifier,
        },
    )
    assert retry.status_code == 200


def _s256_challenge(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")


async def _authorization_code(
    client: httpx.AsyncClient,
    oauth_app: dict,
    scope: str,
    challenge: str,
    method: str = "S256",
) -> str:
    response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": oauth_app["client_id"],
            "redirect_uri": oauth_app["redirect_uri"],
            "scopes": [scope],
            "state": "verifier_test_state",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": method,
        },
    )
    return parse_qs(urlparse(response.json()["redirect_url"]).query)["code"][0]


async def _exchange(
    client: httpx.AsyncClient, oauth_app: dict, code: str, verifier: str
) -> httpx.Response:
    return await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": oauth_app["redirect_uri"],
            "client_id": oauth_app["client_id"],
            "client_secret": oauth_app.get("client_secret", ""),
            "code_verifier": verifier,
        },
    )


_NOT_ASCII_VERIFIER = "\u00e9" * 43


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("method", ["S256", "plain"])
async def test_a_confidential_clients_verifier_that_is_not_ascii_fails_pkce(
    client: httpx.AsyncClient, test_oauth_app: dict, method: str
):
    """A confidential client's verifier reached the comparison unchecked, and
    one with a non-ASCII character made it raise: the answer was Python's
    codec error under S256, and a 500 under plain."""
    verifier, s256_challenge = generate_pkce()
    challenge = s256_challenge if method == "S256" else verifier
    code = await _authorization_code(
        client, test_oauth_app, "READ_GRAPH", challenge, method
    )

    response = await _exchange(client, test_oauth_app, code, _NOT_ASCII_VERIFIER)

    assert response.status_code == 400
    assert response.json() == {
        "error": "invalid_grant",
        "error_description": "Invalid grant: PKCE verification failed",
        "detail": "Invalid grant: PKCE verification failed",
    }
    # Refused like any other wrong verifier, which leaves the code usable.
    assert (await _exchange(client, test_oauth_app, code, verifier)).status_code == 200


@pytest.mark.asyncio(loop_scope="session")
async def test_a_public_clients_verifier_that_is_not_ascii_is_refused(
    client: httpx.AsyncClient, test_public_oauth_app: dict
):
    """A public client's verifier is held to RFC 7636's grammar before its
    code is read, so this one never reached the comparison."""
    verifier, challenge = generate_pkce()
    code = await _authorization_code(
        client, test_public_oauth_app, "USE_TOOLS", challenge
    )

    response = await _exchange(client, test_public_oauth_app, code, _NOT_ASCII_VERIFIER)

    assert response.status_code == 401
    assert "code_verifier" in response.json()["detail"]
    retry = await _exchange(client, test_public_oauth_app, code, verifier)
    assert retry.status_code == 200


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "verifier",
    ["short-verifier-20chr", "spaces +/= and.such " + "x" * 30],
    ids=["shorter-than-43", "outside-the-unreserved-set"],
)
async def test_a_confidential_client_keeps_a_verifier_rfc_7636_would_refuse(
    client: httpx.AsyncClient, test_oauth_app: dict, verifier: str
):
    """S256 hashes whatever the client sent, so a confidential client's
    verifier outside RFC 7636's grammar (43 to 128 unreserved characters) has
    always matched its challenge. Only a verifier that cannot match is
    refused."""
    code = await _authorization_code(
        client, test_oauth_app, "READ_GRAPH", _s256_challenge(verifier)
    )

    response = await _exchange(client, test_oauth_app, code, verifier)

    assert response.status_code == 200


# ============================================================================
# Token Endpoint Integration Tests - Refresh Token Grant
# ============================================================================


@pytest.mark.asyncio(loop_scope="session")
async def test_refresh_token_creates_new_tokens(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test that refresh token grant creates new access and refresh tokens."""
    verifier, challenge = generate_pkce()

    # Get initial tokens
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "refresh_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]

    initial_response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": verifier,
        },
    )
    initial_tokens = initial_response.json()

    # Use refresh token to get new tokens
    refresh_response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "refresh_token",
            "refresh_token": initial_tokens["refresh_token"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert refresh_response.status_code == 200
    new_tokens = refresh_response.json()

    # Tokens should be different
    assert new_tokens["access_token"] != initial_tokens["access_token"]
    assert new_tokens["refresh_token"] != initial_tokens["refresh_token"]

    # Old refresh token should be revoked in database
    old_refresh_hash = hashlib.sha256(
        initial_tokens["refresh_token"].encode()
    ).hexdigest()
    old_db_token = await PrismaOAuthRefreshToken.prisma().find_unique(
        where={"token": old_refresh_hash}
    )
    assert old_db_token is not None
    assert old_db_token.revokedAt is not None

    # New tokens should exist and be valid
    new_access_hash = hashlib.sha256(new_tokens["access_token"].encode()).hexdigest()
    new_db_access = await PrismaOAuthAccessToken.prisma().find_unique(
        where={"token": new_access_hash}
    )
    assert new_db_access is not None
    assert new_db_access.revokedAt is None


@pytest.mark.asyncio(loop_scope="session")
async def test_concurrent_refresh_replay_revokes_entire_family(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
    monkeypatch: pytest.MonkeyPatch,
):
    push_revocation = AsyncMock()
    monkeypatch.setattr(
        "backend.api.features.oauth._push_shim_revocation", push_revocation
    )
    verifier, challenge = generate_pkce()
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "concurrent-refresh-replay",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
    )
    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]
    initial_response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": verifier,
        },
    )
    initial_tokens = initial_response.json()
    refresh_payload = {
        "grant_type": "refresh_token",
        "refresh_token": initial_tokens["refresh_token"],
        "client_id": test_oauth_app["client_id"],
        "client_secret": test_oauth_app["client_secret"],
    }

    responses = await asyncio.gather(
        client.post("/api/oauth/token", json=refresh_payload),
        client.post("/api/oauth/token", json=refresh_payload),
    )

    statuses = sorted(response.status_code for response in responses)
    assert statuses in ([200, 400], [400, 400])
    successful_responses = [
        response for response in responses if response.status_code == 200
    ]
    if successful_responses:
        winner_tokens = successful_responses[0].json()
        replay_descendant = await client.post(
            "/api/oauth/token",
            json={
                **refresh_payload,
                "refresh_token": winner_tokens["refresh_token"],
            },
        )
        winner_access = await client.post(
            "/api/oauth/introspect",
            json={
                "token": winner_tokens["access_token"],
                "client_id": test_oauth_app["client_id"],
                "client_secret": test_oauth_app["client_secret"],
            },
        )
        assert replay_descendant.status_code == 400
        assert winner_access.json()["active"] is False

    initial_access = await client.post(
        "/api/oauth/introspect",
        json={
            "token": initial_tokens["access_token"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert initial_access.json()["active"] is False
    assert push_revocation.await_count == 2
    push_revocation.assert_awaited_with(test_user, test_oauth_app["client_id"])


@pytest.mark.asyncio(loop_scope="session")
async def test_a_banned_owners_tokens_neither_refresh_nor_introspect_active(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
    real_ban_lookup,
):
    """The external API refuses them anyway; the app hears it here too, and
    the refresh token survives for when the ban is lifted."""
    verifier, challenge = generate_pkce()
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "banned_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )
    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]
    tokens = (
        await client.post(
            "/api/oauth/token",
            json={
                "grant_type": "authorization_code",
                "code": auth_code,
                "redirect_uri": test_oauth_app["redirect_uri"],
                "client_id": test_oauth_app["client_id"],
                "client_secret": test_oauth_app["client_secret"],
                "code_verifier": verifier,
            },
        )
    ).json()
    app_credentials = {
        "client_id": test_oauth_app["client_id"],
        "client_secret": test_oauth_app["client_secret"],
    }

    await PrismaAuthUser.prisma().create(
        data={
            "id": test_user,
            "name": "Banned",
            "email": f"banned-{test_user}@example.com",
            "banned": True,
        }
    )
    is_user_banned.cache_delete(test_user)
    try:
        refresh = await client.post(
            "/api/oauth/token",
            json={
                "grant_type": "refresh_token",
                "refresh_token": tokens["refresh_token"],
                **app_credentials,
            },
        )
        introspected = [
            (
                await client.post(
                    "/api/oauth/introspect",
                    json={"token": tokens[kind], **app_credentials},
                )
            ).json()
            for kind in ("access_token", "refresh_token")
        ]
    finally:
        await PrismaAuthUser.prisma().delete(where={"id": test_user})
        is_user_banned.cache_delete(test_user)

    assert refresh.status_code == 400
    assert [result["active"] for result in introspected] == [False, False]
    refresh_hash = hashlib.sha256(tokens["refresh_token"].encode()).hexdigest()
    stored = await PrismaOAuthRefreshToken.prisma().find_unique(
        where={"token": refresh_hash}
    )
    assert stored is not None and stored.revokedAt is None


@pytest.mark.asyncio(loop_scope="session")
async def test_token_refresh_invalid_token(
    client: httpx.AsyncClient,
    test_oauth_app: dict,
):
    """Test token refresh with invalid/nonexistent refresh token."""
    response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "refresh_token",
            "refresh_token": "completely_invalid_refresh_token_xyz",
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert response.status_code == 400
    assert "not found" in response.json()["detail"].lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_token_refresh_expired(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test token refresh with expired refresh token."""
    # Create an expired refresh token directly in the database
    expired_token_value = f"expired_refresh_{secrets.token_urlsafe(16)}"
    expired_token_hash = hashlib.sha256(expired_token_value.encode()).hexdigest()
    now = datetime.now(timezone.utc)

    await PrismaOAuthRefreshToken.prisma().create(
        data={
            "token": expired_token_hash,
            "applicationId": test_oauth_app["id"],
            "userId": test_user,
            "scopes": [APIKeyPermission.EXECUTE_GRAPH],
            "expiresAt": now - timedelta(days=1),  # Already expired
        }
    )

    response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "refresh_token",
            "refresh_token": expired_token_value,
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert response.status_code == 400
    assert "expired" in response.json()["detail"].lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_token_refresh_revoked(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
    monkeypatch: pytest.MonkeyPatch,
):
    """Test token refresh with revoked refresh token."""
    push_revocation = AsyncMock()
    monkeypatch.setattr(
        "backend.api.features.oauth._push_shim_revocation", push_revocation
    )

    # Create a revoked refresh token directly in the database
    revoked_token_value = f"revoked_refresh_{secrets.token_urlsafe(16)}"
    revoked_token_hash = hashlib.sha256(revoked_token_value.encode()).hexdigest()
    now = datetime.now(timezone.utc)

    await PrismaOAuthRefreshToken.prisma().create(
        data={
            "token": revoked_token_hash,
            "applicationId": test_oauth_app["id"],
            "userId": test_user,
            "scopes": [APIKeyPermission.EXECUTE_GRAPH],
            "expiresAt": now + timedelta(days=30),  # Not expired
            "revokedAt": now - timedelta(hours=1),  # But revoked
        }
    )

    response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "refresh_token",
            "refresh_token": revoked_token_value,
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert response.status_code == 400
    assert "revoked" in response.json()["detail"].lower()
    push_revocation.assert_awaited_once_with(test_user, test_oauth_app["client_id"])


@pytest_asyncio.fixture
async def other_oauth_app(test_user: str):
    """Create a second OAuth application for cross-app tests."""
    app_id = str(uuid.uuid4())
    client_id = f"other_client_{secrets.token_urlsafe(8)}"
    client_secret_plaintext = f"agpt_other_{secrets.token_urlsafe(16)}"
    client_secret_hash, client_secret_salt = keysmith.hash_key(client_secret_plaintext)

    await PrismaOAuthApplication.prisma().create(
        data={
            "id": app_id,
            "name": "Other OAuth App",
            "description": "Second test application",
            "clientId": client_id,
            "clientSecret": client_secret_hash,
            "clientSecretSalt": client_secret_salt,
            "redirectUris": ["https://other.example.com/callback"],
            "grantTypes": ["authorization_code", "refresh_token"],
            "scopes": [APIKeyPermission.EXECUTE_GRAPH],
            "ownerId": test_user,
            "isActive": True,
        }
    )

    yield {
        "id": app_id,
        "client_id": client_id,
        "client_secret": client_secret_plaintext,
        "redirect_uri": "https://other.example.com/callback",
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_token_refresh_wrong_application(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
    other_oauth_app: dict,
):
    """Test token refresh with token from different application."""
    # Create a refresh token for `test_oauth_app`
    token_value = f"app1_refresh_{secrets.token_urlsafe(16)}"
    token_hash = hashlib.sha256(token_value.encode()).hexdigest()
    now = datetime.now(timezone.utc)

    await PrismaOAuthRefreshToken.prisma().create(
        data={
            "token": token_hash,
            "applicationId": test_oauth_app["id"],  # Belongs to test_oauth_app
            "userId": test_user,
            "scopes": [APIKeyPermission.EXECUTE_GRAPH],
            "expiresAt": now + timedelta(days=30),
        }
    )

    # Try to use it with `other_oauth_app`
    response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "refresh_token",
            "refresh_token": token_value,
            "client_id": other_oauth_app["client_id"],
            "client_secret": other_oauth_app["client_secret"],
        },
    )

    assert response.status_code == 400
    assert "does not belong" in response.json()["detail"].lower()


@pytest.mark.asyncio(loop_scope="session")
async def test_refresh_token_concurrent_refresh_mints_once_then_revokes_family(
    mocker: MockerFixture,
    test_user: str,
    test_oauth_app: dict,
):
    """Two refreshes of one token that both pass the checks before either
    revokes it must not both mint a token pair (#15288). The loser presented a
    rotated token, which the server can't tell apart from a replay, so the
    whole family ends revoked, including anything the winner was given."""
    refresh_token = await create_refresh_token(
        test_oauth_app["id"], test_user, [APIKeyPermission.EXECUTE_GRAPH]
    )
    _hold_refreshes_after_their_checks(mocker, parties=2)

    results = await asyncio.gather(
        *(
            refresh_tokens(refresh_token.token.get_secret_value(), test_oauth_app["id"])
            for _ in range(2)
        ),
        return_exceptions=True,
    )

    minted = [r for r in results if isinstance(r, tuple)]
    refused = [r for r in results if isinstance(r, InvalidGrantError)]
    assert len(minted) <= 1 and len(minted) + len(refused) == 2, results
    assert all("revoked" in str(error) for error in refused), refused
    live = {"applicationId": test_oauth_app["id"], "revokedAt": None}
    assert await PrismaOAuthRefreshToken.prisma().count(where=live) == 0
    assert await PrismaOAuthAccessToken.prisma().count(where=live) == 0


@pytest.mark.asyncio(loop_scope="session")
async def test_token_endpoint_concurrent_refresh_leaves_no_live_pair(
    client: httpx.AsyncClient,
    mocker: MockerFixture,
    test_user: str,
    test_oauth_app: dict,
):
    """Concurrent refresh grants with one token: at most one gets new tokens,
    the rest get invalid_grant, and reuse detection revokes the whole family."""
    refresh_token = await create_refresh_token(
        test_oauth_app["id"], test_user, [APIKeyPermission.EXECUTE_GRAPH]
    )
    _hold_refreshes_after_their_checks(mocker, parties=3)
    grant = {
        "grant_type": "refresh_token",
        "refresh_token": refresh_token.token.get_secret_value(),
        "client_id": test_oauth_app["client_id"],
        "client_secret": test_oauth_app["client_secret"],
    }

    responses = await asyncio.gather(
        *(client.post("/api/oauth/token", json=grant) for _ in range(3))
    )

    statuses = sorted(r.status_code for r in responses)
    assert statuses in ([200, 400, 400], [400, 400, 400]), [r.text for r in responses]
    refusals = [r.json()["detail"] for r in responses if r.status_code == 400]
    assert all("revoked" in detail for detail in refusals), refusals
    live = {"applicationId": test_oauth_app["id"], "revokedAt": None}
    assert await PrismaOAuthRefreshToken.prisma().count(where=live) == 0
    assert await PrismaOAuthAccessToken.prisma().count(where=live) == 0


def _hold_refreshes_after_their_checks(mocker: MockerFixture, parties: int) -> None:
    """Hold each refresh at its ban check, the last check before it revokes the
    old token, until `parties` refreshes have reached it. All of them then
    claim the token at once, which is the race in #15288."""
    checks_passed = asyncio.Barrier(parties)

    async def not_banned(user_id: str) -> bool:
        await asyncio.wait_for(checks_passed.wait(), timeout=10)
        return False

    mocker.patch("backend.data.auth.oauth.is_user_banned", new=not_banned)


# ============================================================================
# Token Introspection Integration Tests
# ============================================================================


@pytest.mark.asyncio(loop_scope="session")
async def test_introspect_valid_access_token(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test introspection returns correct info for valid access token."""
    verifier, challenge = generate_pkce()

    # Get tokens
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH", "READ_GRAPH"],
            "state": "introspect_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]

    token_response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": verifier,
        },
    )
    tokens = token_response.json()

    # Introspect the access token
    introspect_response = await client.post(
        "/api/oauth/introspect",
        json={
            "token": tokens["access_token"],
            "token_type_hint": "access_token",
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert introspect_response.status_code == 200
    data = introspect_response.json()

    assert data["active"] is True
    assert data["token_type"] == "access_token"
    assert data["user_id"] == test_user
    assert data["client_id"] == test_oauth_app["client_id"]
    assert "EXECUTE_GRAPH" in data["scopes"]
    assert "READ_GRAPH" in data["scopes"]


@pytest.mark.asyncio(loop_scope="session")
async def test_introspect_invalid_token_returns_inactive(
    client: httpx.AsyncClient,
    test_oauth_app: dict,
):
    """Test introspection returns inactive for non-existent token."""
    introspect_response = await client.post(
        "/api/oauth/introspect",
        json={
            "token": "completely_invalid_token_that_does_not_exist",
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert introspect_response.status_code == 200
    assert introspect_response.json()["active"] is False


@pytest.mark.asyncio(loop_scope="session")
async def test_introspect_active_refresh_token(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
):
    """Test introspection returns correct info for valid refresh token."""
    verifier, challenge = generate_pkce()

    # Get tokens via the full flow
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH", "READ_GRAPH"],
            "state": "introspect_refresh_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]

    token_response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": verifier,
        },
    )
    tokens = token_response.json()

    # Introspect the refresh token
    introspect_response = await client.post(
        "/api/oauth/introspect",
        json={
            "token": tokens["refresh_token"],
            "token_type_hint": "refresh_token",
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert introspect_response.status_code == 200
    data = introspect_response.json()

    assert data["active"] is True
    assert data["token_type"] == "refresh_token"
    assert data["user_id"] == test_user
    assert data["client_id"] == test_oauth_app["client_id"]


@pytest.mark.asyncio(loop_scope="session")
async def test_introspect_invalid_client(
    client: httpx.AsyncClient,
    test_oauth_app: dict,
):
    """Test introspection with invalid client credentials."""
    introspect_response = await client.post(
        "/api/oauth/introspect",
        json={
            "token": "some_token",
            "client_id": test_oauth_app["client_id"],
            "client_secret": "wrong_secret_value",
        },
    )

    assert introspect_response.status_code == 401


@pytest.mark.asyncio(loop_scope="session")
async def test_introspection_returns_inactive_when_token_app_is_disabled(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
    other_oauth_app: dict,
):
    family_id = str(uuid.uuid4())
    refresh_token = await create_refresh_token(
        test_oauth_app["id"],
        test_user,
        [APIKeyPermission.EXECUTE_GRAPH],
        family_id=family_id,
    )
    access_token = await create_access_token(
        test_oauth_app["id"],
        test_user,
        [APIKeyPermission.EXECUTE_GRAPH],
        refresh_family_id=family_id,
    )
    await PrismaOAuthApplication.prisma().update(
        where={"id": test_oauth_app["id"]},
        data={"isActive": False},
    )

    for plaintext_token, token_type in (
        (access_token.token.get_secret_value(), "access_token"),
        (refresh_token.token.get_secret_value(), "refresh_token"),
    ):
        response = await client.post(
            "/api/oauth/introspect",
            json={
                "token": plaintext_token,
                "token_type_hint": token_type,
                "client_id": other_oauth_app["client_id"],
                "client_secret": other_oauth_app["client_secret"],
            },
        )

        assert response.status_code == 200
        assert response.json()["active"] is False


@pytest.mark.asyncio(loop_scope="session")
async def test_validate_access_token_fails_when_app_disabled(
    test_user: str,
):
    """
    Test that validate_access_token raises InvalidClientError when the app is disabled.

    This tests the security feature where disabling an OAuth application
    immediately invalidates all its access tokens.
    """
    # Create an OAuth app
    app_id = str(uuid.uuid4())
    client_id = f"disable_test_{secrets.token_urlsafe(8)}"
    client_secret_plaintext = f"agpt_disable_{secrets.token_urlsafe(16)}"
    client_secret_hash, client_secret_salt = keysmith.hash_key(client_secret_plaintext)

    await PrismaOAuthApplication.prisma().create(
        data={
            "id": app_id,
            "name": "App To Be Disabled",
            "description": "Test app for disabled validation",
            "clientId": client_id,
            "clientSecret": client_secret_hash,
            "clientSecretSalt": client_secret_salt,
            "redirectUris": ["https://example.com/callback"],
            "grantTypes": ["authorization_code"],
            "scopes": [APIKeyPermission.EXECUTE_GRAPH],
            "ownerId": test_user,
            "isActive": True,
        }
    )

    # Create an access token directly in the database, in the format
    # create_access_token issues (validation refuses any other)
    token_plaintext = f"{ACCESS_TOKEN_PREFIX}{secrets.token_urlsafe(32)}"
    token_hash = hashlib.sha256(token_plaintext.encode()).hexdigest()
    now = datetime.now(timezone.utc)

    await PrismaOAuthAccessToken.prisma().create(
        data={
            "token": token_hash,
            "applicationId": app_id,
            "userId": test_user,
            "scopes": [APIKeyPermission.EXECUTE_GRAPH],
            "expiresAt": now + timedelta(hours=1),
        }
    )

    # Token should be valid while app is active
    token_info, _ = await validate_access_token(token_plaintext)
    assert token_info.user_id == test_user

    # Disable the app
    await PrismaOAuthApplication.prisma().update(
        where={"id": app_id},
        data={"isActive": False},
    )

    # Token should now fail validation with InvalidClientError
    with pytest.raises(InvalidClientError, match="disabled"):
        await validate_access_token(token_plaintext)

    # Cleanup
    await PrismaOAuthApplication.prisma().delete(where={"id": app_id})


# ============================================================================
# Token Revocation Integration Tests
# ============================================================================


@pytest.mark.asyncio(loop_scope="session")
async def test_revoke_access_token_updates_database(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
    monkeypatch: pytest.MonkeyPatch,
):
    """Test that revoking access token updates database."""
    push_revocation = AsyncMock()
    monkeypatch.setattr(
        "backend.api.features.oauth._push_shim_revocation", push_revocation
    )
    verifier, challenge = generate_pkce()

    # Get tokens
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "revoke_access_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]

    token_response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": verifier,
        },
    )
    tokens = token_response.json()

    # Verify token is not revoked in database
    access_hash = hashlib.sha256(tokens["access_token"].encode()).hexdigest()
    db_token_before = await PrismaOAuthAccessToken.prisma().find_unique(
        where={"token": access_hash}
    )
    assert db_token_before is not None
    assert db_token_before.revokedAt is None

    # Revoke the token
    revoke_response = await client.post(
        "/api/oauth/revoke",
        json={
            "token": tokens["access_token"],
            "token_type_hint": "access_token",
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert revoke_response.status_code == 200
    assert revoke_response.json()["status"] == "ok"

    # Verify token is now revoked in database
    db_token_after = await PrismaOAuthAccessToken.prisma().find_unique(
        where={"token": access_hash}
    )
    assert db_token_after is not None
    assert db_token_after.revokedAt is not None
    push_revocation.assert_awaited_once_with(test_user, test_oauth_app["client_id"])

    retry_response = await client.post(
        "/api/oauth/revoke",
        json={
            "token": tokens["access_token"],
            "token_type_hint": "access_token",
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )
    assert retry_response.status_code == 200
    assert push_revocation.await_count == 2


@pytest.mark.asyncio(loop_scope="session")
async def test_revoke_unknown_token_returns_ok(
    client: httpx.AsyncClient,
    test_oauth_app: dict,
):
    """Test that revoking unknown token returns 200 (per RFC 7009)."""
    revoke_response = await client.post(
        "/api/oauth/revoke",
        json={
            "token": "unknown_token_that_does_not_exist_anywhere",
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    # Per RFC 7009, should return 200 even for unknown tokens
    assert revoke_response.status_code == 200
    assert revoke_response.json()["status"] == "ok"


@pytest.mark.asyncio(loop_scope="session")
async def test_revoke_refresh_token_updates_database(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
    monkeypatch: pytest.MonkeyPatch,
):
    """Test that revoking refresh token updates database."""
    push_revocation = AsyncMock()
    monkeypatch.setattr(
        "backend.api.features.oauth._push_shim_revocation", push_revocation
    )
    verifier, challenge = generate_pkce()

    # Get tokens
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "revoke_refresh_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]

    token_response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": verifier,
        },
    )
    tokens = token_response.json()

    # Verify refresh token is not revoked in database
    refresh_hash = hashlib.sha256(tokens["refresh_token"].encode()).hexdigest()
    db_token_before = await PrismaOAuthRefreshToken.prisma().find_unique(
        where={"token": refresh_hash}
    )
    assert db_token_before is not None
    assert db_token_before.revokedAt is None

    # Revoke the refresh token
    revoke_response = await client.post(
        "/api/oauth/revoke",
        json={
            "token": tokens["refresh_token"],
            "token_type_hint": "refresh_token",
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert revoke_response.status_code == 200
    assert revoke_response.json()["status"] == "ok"

    # Verify refresh token is now revoked in database
    db_token_after = await PrismaOAuthRefreshToken.prisma().find_unique(
        where={"token": refresh_hash}
    )
    assert db_token_after is not None
    assert db_token_after.revokedAt is not None
    access_hash = hashlib.sha256(tokens["access_token"].encode()).hexdigest()
    db_access_after = await PrismaOAuthAccessToken.prisma().find_unique(
        where={"token": access_hash}
    )
    assert db_access_after is not None
    assert db_access_after.revokedAt is not None
    push_revocation.assert_awaited_once_with(test_user, test_oauth_app["client_id"])


@pytest.mark.asyncio(loop_scope="session")
async def test_revoke_invalid_client(
    client: httpx.AsyncClient,
    test_oauth_app: dict,
):
    """Test revocation with invalid client credentials."""
    revoke_response = await client.post(
        "/api/oauth/revoke",
        json={
            "token": "some_token",
            "client_id": test_oauth_app["client_id"],
            "client_secret": "wrong_secret_value",
        },
    )

    assert revoke_response.status_code == 401


@pytest.mark.asyncio(loop_scope="session")
async def test_revoke_token_from_different_app_fails_silently(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Test that an app cannot revoke tokens belonging to a different app.

    Per RFC 7009, the endpoint still returns 200 OK (to prevent token scanning),
    but the token should remain valid in the database.
    """
    monkeypatch.setattr("backend.api.features.oauth._push_shim_revocation", AsyncMock())
    verifier, challenge = generate_pkce()

    # Get tokens for app 1
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH"],
            "state": "cross_app_revoke_test",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    auth_code = parse_qs(urlparse(auth_response.json()["redirect_url"]).query)["code"][
        0
    ]

    token_response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": verifier,
        },
    )
    tokens = token_response.json()

    # Create a second OAuth app
    app2_id = str(uuid.uuid4())
    app2_client_id = f"test_client_app2_{secrets.token_urlsafe(8)}"
    app2_client_secret_plaintext = f"agpt_secret_app2_{secrets.token_urlsafe(16)}"
    app2_client_secret_hash, app2_client_secret_salt = keysmith.hash_key(
        app2_client_secret_plaintext
    )

    await PrismaOAuthApplication.prisma().create(
        data={
            "id": app2_id,
            "name": "Second Test OAuth App",
            "description": "Second test application for cross-app revocation test",
            "clientId": app2_client_id,
            "clientSecret": app2_client_secret_hash,
            "clientSecretSalt": app2_client_secret_salt,
            "redirectUris": ["https://other-app.com/callback"],
            "grantTypes": ["authorization_code", "refresh_token"],
            "scopes": [APIKeyPermission.EXECUTE_GRAPH, APIKeyPermission.READ_GRAPH],
            "ownerId": test_user,
            "isActive": True,
        }
    )

    # App 2 tries to revoke App 1's access token
    revoke_response = await client.post(
        "/api/oauth/revoke",
        json={
            "token": tokens["access_token"],
            "token_type_hint": "access_token",
            "client_id": app2_client_id,
            "client_secret": app2_client_secret_plaintext,
        },
    )

    # Per RFC 7009, returns 200 OK even if token not found/not owned
    assert revoke_response.status_code == 200
    assert revoke_response.json()["status"] == "ok"

    # But the token should NOT be revoked in the database
    access_hash = hashlib.sha256(tokens["access_token"].encode()).hexdigest()
    db_token = await PrismaOAuthAccessToken.prisma().find_unique(
        where={"token": access_hash}
    )
    assert db_token is not None
    assert db_token.revokedAt is None, "Token should NOT be revoked by different app"

    # Now app 1 revokes its own token - should work
    revoke_response2 = await client.post(
        "/api/oauth/revoke",
        json={
            "token": tokens["access_token"],
            "token_type_hint": "access_token",
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert revoke_response2.status_code == 200

    # Token should now be revoked
    db_token_after = await PrismaOAuthAccessToken.prisma().find_unique(
        where={"token": access_hash}
    )
    assert db_token_after is not None
    assert db_token_after.revokedAt is not None, "Token should be revoked by own app"

    # Cleanup second app
    await PrismaOAuthApplication.prisma().delete(where={"id": app2_id})


# ============================================================================
# Complete End-to-End OAuth Flow Test
# ============================================================================


@pytest.mark.asyncio(loop_scope="session")
async def test_complete_oauth_flow_end_to_end(
    client: httpx.AsyncClient,
    test_user: str,
    test_oauth_app: dict,
    pkce_credentials: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
):
    """
    Test the complete OAuth 2.0 flow from authorization to token refresh.

    This is a comprehensive integration test that verifies the entire
    OAuth flow works correctly with real API calls and database operations.
    """
    monkeypatch.setattr("backend.api.features.oauth._push_shim_revocation", AsyncMock())
    verifier, challenge = pkce_credentials

    # Step 1: Authorization request with PKCE
    auth_response = await client.post(
        "/api/oauth/authorize",
        json={
            "client_id": test_oauth_app["client_id"],
            "redirect_uri": test_oauth_app["redirect_uri"],
            "scopes": ["EXECUTE_GRAPH", "READ_GRAPH"],
            "state": "e2e_test_state",
            "response_type": "code",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        },
        follow_redirects=False,
    )

    assert auth_response.status_code == 200

    redirect_url = auth_response.json()["redirect_url"]
    query = parse_qs(urlparse(redirect_url).query)

    assert query["state"][0] == "e2e_test_state"
    auth_code = query["code"][0]

    # Verify authorization code in database
    db_code = await PrismaOAuthAuthorizationCode.prisma().find_unique(
        where={"code": auth_code}
    )
    assert db_code is not None
    assert db_code.codeChallenge == challenge

    # Step 2: Exchange code for tokens
    token_response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "authorization_code",
            "code": auth_code,
            "redirect_uri": test_oauth_app["redirect_uri"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
            "code_verifier": verifier,
        },
    )

    assert token_response.status_code == 200
    tokens = token_response.json()
    assert "access_token" in tokens
    assert "refresh_token" in tokens

    # Verify code is marked as used
    db_code_used = await PrismaOAuthAuthorizationCode.prisma().find_unique_or_raise(
        where={"code": auth_code}
    )
    assert db_code_used.usedAt is not None

    # Step 3: Introspect access token
    introspect_response = await client.post(
        "/api/oauth/introspect",
        json={
            "token": tokens["access_token"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert introspect_response.status_code == 200
    introspect_data = introspect_response.json()
    assert introspect_data["active"] is True
    assert introspect_data["user_id"] == test_user

    # Step 4: Refresh tokens
    refresh_response = await client.post(
        "/api/oauth/token",
        json={
            "grant_type": "refresh_token",
            "refresh_token": tokens["refresh_token"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert refresh_response.status_code == 200
    new_tokens = refresh_response.json()
    assert new_tokens["access_token"] != tokens["access_token"]
    assert new_tokens["refresh_token"] != tokens["refresh_token"]

    # Verify old refresh token is revoked
    old_refresh_hash = hashlib.sha256(tokens["refresh_token"].encode()).hexdigest()
    old_db_refresh = await PrismaOAuthRefreshToken.prisma().find_unique_or_raise(
        where={"token": old_refresh_hash}
    )
    assert old_db_refresh.revokedAt is not None

    # Step 5: Verify new access token works
    new_introspect = await client.post(
        "/api/oauth/introspect",
        json={
            "token": new_tokens["access_token"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert new_introspect.status_code == 200
    assert new_introspect.json()["active"] is True

    # Step 6: Revoke new access token
    revoke_response = await client.post(
        "/api/oauth/revoke",
        json={
            "token": new_tokens["access_token"],
            "token_type_hint": "access_token",
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert revoke_response.status_code == 200

    # Step 7: Verify revoked token is inactive
    final_introspect = await client.post(
        "/api/oauth/introspect",
        json={
            "token": new_tokens["access_token"],
            "client_id": test_oauth_app["client_id"],
            "client_secret": test_oauth_app["client_secret"],
        },
    )

    assert final_introspect.status_code == 200
    assert final_introspect.json()["active"] is False

    # Verify in database
    new_access_hash = hashlib.sha256(new_tokens["access_token"].encode()).hexdigest()
    db_revoked = await PrismaOAuthAccessToken.prisma().find_unique_or_raise(
        where={"token": new_access_hash}
    )
    assert db_revoked.revokedAt is not None
