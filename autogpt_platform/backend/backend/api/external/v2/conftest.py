"""Fixtures shared by the v2 tests."""

from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
import pytest_mock

from backend.data.user import get_or_create_user_with_status


@pytest.fixture(autouse=True)
def roles_cover_resources(mocker: pytest_mock.MockFixture) -> AsyncMock:
    """The caller's role covers the organization's workflows, runs, library and
    schedules unless a test says otherwise, as the paywall is off unless one
    does (`backend/api/conftest.py`): a mocked database holds no membership
    rows. `resource_roles_test.py` tests the check itself, and
    `../resource_roles_db_test.py` all of it against Postgres."""
    return mocker.patch(
        "backend.api.external.v2.tenancy.resource_role_refusal",
        new_callable=AsyncMock,
        return_value=None,
    )


@pytest_asyncio.fixture(loop_scope="session")
async def mcp_user(server) -> str:
    """The user the MCP sign-in tests sign in as. Fixed, so reruns reuse one
    user instead of adding one per run."""
    user_id = "3c1a6c0e-6b51-4f0e-9a51-7d1c2f9e4a10"
    await get_or_create_user_with_status(
        {"sub": user_id, "email": "mcp-oauth-test@example.com"}
    )
    return user_id
