"""Fixtures shared by the v2 tests."""

import pytest_asyncio

from backend.data.user import get_or_create_user_with_status


@pytest_asyncio.fixture(loop_scope="session")
async def mcp_user(server) -> str:
    """The user the MCP sign-in tests sign in as. Fixed, so reruns reuse one
    user instead of adding one per run."""
    user_id = "3c1a6c0e-6b51-4f0e-9a51-7d1c2f9e4a10"
    await get_or_create_user_with_status(
        {"sub": user_id, "email": "mcp-oauth-test@example.com"}
    )
    return user_id
