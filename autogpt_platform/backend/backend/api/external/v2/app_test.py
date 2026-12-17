"""
Tests for the v2 API error envelope.

The v2 app registers its own exception handlers (since mounted sub-apps don't
inherit handlers from the parent app). These tests verify that exceptions from
the DB/service layer are correctly mapped to HTTP status codes.

We construct a lightweight test app rather than importing the full v2_app,
because the latter eagerly loads the MCP server, block registry, and other
heavy dependencies that are irrelevant for error handling tests.
"""

import json
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import aiohttp
import fastapi
import fastapi.testclient
import pytest
import pytest_mock
from prisma.enums import APIKeyPermission
from pytest_snapshot.plugin import Snapshot

from backend.data.workspace import WorkspaceFile
from backend.util.exceptions import DatabaseError, NotFoundError

from .errors import add_v2_exception_handlers
from .files import file_workspace_router
from .library.agents import agents_router
from .marketplace import marketplace_router
from .tenancy import TenantContext, require_auth

TEST_USER_ID = "test-user-id"
TEST_ORG_ID = "test-org-id"

_mock_auth = TenantContext(
    user_id=TEST_USER_ID,
    scopes=list(APIKeyPermission),
    type="api_key",
    organization_id=TEST_ORG_ID,
)

# ---------------------------------------------------------------------------
# Build a lightweight test app with the shared exception handlers
# but only the routers we need for testing.
# ---------------------------------------------------------------------------

app = fastapi.FastAPI()
app.include_router(agents_router, prefix="/library")
app.include_router(marketplace_router, prefix="/marketplace")
app.include_router(file_workspace_router, prefix="/files")
add_v2_exception_handlers(app)


@pytest.fixture(autouse=True)
def _override_auth():
    """Bypass API key / OAuth auth for all tests in this module."""

    async def fake_auth() -> TenantContext:
        return _mock_auth

    app.dependency_overrides[require_auth] = fake_auth
    yield
    app.dependency_overrides.clear()


client = fastapi.testclient.TestClient(app, raise_server_exceptions=False)


# ============================================================================
# NotFoundError → 404
# ============================================================================


def test_not_found_error_returns_404(
    mocker: pytest_mock.MockFixture,
    snapshot: Snapshot,
) -> None:
    """NotFoundError raised by the DB layer should become a 404 response, in
    the words the route uses for an entry it can't reach."""
    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new_callable=AsyncMock,
        side_effect=NotFoundError("Library agent #nonexistent not found"),
    )

    response = client.get("/library/agents/nonexistent")

    assert response.status_code == 404
    body = response.json()
    assert body["error"]["code"] == "not_found"
    assert body["error"]["message"] == "Library entry #nonexistent not found"

    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(body, indent=2, sort_keys=True),
        "v2_not_found_error_404",
    )


def test_not_found_error_on_delete_returns_404(
    mocker: pytest_mock.MockFixture,
) -> None:
    """NotFoundError on DELETE should return 404, not 204 or 500."""
    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new_callable=AsyncMock,
        return_value=Mock(organization_id=TEST_ORG_ID),
    )
    mocker.patch(
        "backend.api.features.library.db.delete_library_agent",
        new_callable=AsyncMock,
        side_effect=NotFoundError("Agent #gone not found"),
    )

    response = client.delete("/library/agents/gone")

    assert response.status_code == 404
    assert response.json()["error"]["message"] == "Agent #gone not found"


def test_not_found_error_on_marketplace_returns_404(
    mocker: pytest_mock.MockFixture,
) -> None:
    """NotFoundError from store DB layer should become a 404."""
    mocker.patch(
        "backend.api.features.store.db.get_store_agent_by_version_id",
        new_callable=AsyncMock,
        side_effect=NotFoundError("Store listing not found"),
    )

    response = client.get("/marketplace/agents/by-version/nonexistent")

    assert response.status_code == 404
    assert response.json()["error"]["message"] == "Store listing not found"


# ============================================================================
# ValueError → 400
# ============================================================================


def test_value_error_returns_400(
    mocker: pytest_mock.MockFixture,
    snapshot: Snapshot,
) -> None:
    """ValueError raised by the service layer should become a 400 response."""
    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new_callable=AsyncMock,
        return_value=Mock(organization_id=TEST_ORG_ID),
    )
    mocker.patch(
        "backend.api.external.v2.library.agents.writable_organization_ids",
        new_callable=AsyncMock,
        return_value=frozenset({TEST_ORG_ID}),
    )
    mocker.patch(
        "backend.api.features.library.db.update_library_agent",
        new_callable=AsyncMock,
        side_effect=ValueError("Invalid graph version: -1"),
    )

    response = client.patch(
        "/library/agents/some-id",
        json={"graph_version": -1},
    )

    assert response.status_code == 400
    body = response.json()
    assert body["error"]["code"] == "bad_request"
    assert body["error"]["message"] == "Invalid graph version: -1"

    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(body, indent=2, sort_keys=True),
        "v2_value_error_400",
    )


# ============================================================================
# NotFoundError is a ValueError subclass — verify specificity wins
# ============================================================================


def test_not_found_error_takes_precedence_over_value_error(
    mocker: pytest_mock.MockFixture,
) -> None:
    """
    NotFoundError(ValueError) should match the NotFoundError handler (404),
    not the ValueError handler (400).
    """
    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new_callable=AsyncMock,
        side_effect=NotFoundError("Specific not found"),
    )

    response = client.get("/library/agents/test-id")

    # Must be 404, not 400
    assert response.status_code == 404


# ============================================================================
# Unhandled Exception → 500
# ============================================================================


def test_unhandled_exception_returns_500(
    mocker: pytest_mock.MockFixture,
    snapshot: Snapshot,
) -> None:
    """
    Unexpected exceptions should return a generic 500 without leaking
    internal details.
    """
    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new_callable=AsyncMock,
        side_effect=DatabaseError("connection refused"),
    )

    response = client.get("/library/agents/some-id")

    assert response.status_code == 500
    body = response.json()
    assert body["error"]["code"] == "internal_error"
    assert "connection refused" not in json.dumps(body)

    snapshot.snapshot_dir = "snapshots"
    snapshot.assert_match(
        json.dumps(body, indent=2, sort_keys=True),
        "v2_unhandled_exception_500",
    )


def test_runtime_error_returns_500(
    mocker: pytest_mock.MockFixture,
) -> None:
    """RuntimeError (not ValueError) should hit the catch-all 500 handler."""
    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new_callable=AsyncMock,
        return_value=Mock(organization_id=TEST_ORG_ID),
    )
    mocker.patch(
        "backend.api.features.library.db.delete_library_agent",
        new_callable=AsyncMock,
        side_effect=RuntimeError("something broke"),
    )

    response = client.delete("/library/agents/some-id")

    assert response.status_code == 500
    assert response.json()["error"]["code"] == "internal_error"


# ============================================================================
# Response format consistency
# ============================================================================


def test_all_error_responses_have_consistent_format(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Every error response is `{"error": {"code", "message", "details"}}`."""
    cases = [
        (NotFoundError("not found"), 404),
        (ValueError("bad value"), 400),
        (RuntimeError("boom"), 500),
    ]

    for exc, expected_status in cases:
        mocker.patch(
            "backend.api.features.library.db.get_library_agent",
            new_callable=AsyncMock,
            side_effect=exc,
        )

        response = client.get("/library/agents/test-id")

        assert response.status_code == expected_status, (
            f"Expected {expected_status} for {type(exc).__name__}, "
            f"got {response.status_code}"
        )
        body = response.json()
        assert set(body) == {
            "error"
        }, f"Extra top-level keys for {type(exc).__name__}: {body}"
        assert set(body["error"]) == {
            "code",
            "message",
            "details",
        }, f"Wrong error keys for {type(exc).__name__}: {body}"


# ============================================================================
# A file download whose content cannot be read
# ============================================================================


@pytest.mark.parametrize(
    "storage_error, expected_status",
    [
        (FileNotFoundError("blob missing"), 404),
        (aiohttp.ClientError("connection reset"), 502),
    ],
    ids=["missing-blob", "storage-failure"],
)
def test_a_download_that_cannot_read_its_content(
    mocker: pytest_mock.MockFixture,
    storage_error: Exception,
    expected_status: int,
) -> None:
    now = datetime.now(timezone.utc)
    mocker.patch(
        "backend.api.external.v2.files.get_workspace",
        new_callable=AsyncMock,
        return_value=Mock(id="ws-1"),
    )
    mocker.patch(
        "backend.api.external.v2.files.get_workspace_file",
        new_callable=AsyncMock,
        return_value=WorkspaceFile(
            id="file-1",
            workspace_id="ws-1",
            created_at=now,
            updated_at=now,
            name="report.pdf",
            path="/report.pdf",
            storage_path="local://ws-1/report.pdf",
            mime_type="application/pdf",
            size_bytes=3,
        ),
    )
    mocker.patch(
        "backend.api.features.workspace.routes.get_workspace_storage",
        new_callable=AsyncMock,
        return_value=Mock(
            retrieve_stream=Mock(
                side_effect=lambda _: _stream_failing_with(storage_error)
            )
        ),
    )

    response = client.get("/files/file-1/download")

    assert response.status_code == expected_status
    assert set(response.json()) == {"error"}


async def _stream_failing_with(error: Exception) -> AsyncIterator[bytes]:
    for chunk in ():
        yield chunk
    raise error
