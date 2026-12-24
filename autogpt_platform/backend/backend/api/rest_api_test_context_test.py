"""The request context AgentServer's test helpers build stands for the one the
app resolves for a signed-in person with no headers: their personal
organization's default team, which is their own personal scope, so the
helpers take the same locks and gate path as a real request there."""

import uuid
from collections.abc import AsyncIterator

import prisma.models
import pytest
import pytest_asyncio
from autogpt_libs.auth.dependencies import get_request_context
from starlette.requests import Request

from backend.api.rest_api import _test_request_context
from backend.data.db import prisma as db_client
from backend.data.user import get_or_create_user

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def person() -> AsyncIterator[str]:
    connected_here = not db_client.is_connected()
    if connected_here:
        await db_client.connect()
    user = await get_or_create_user(
        {
            "sub": str(uuid.uuid4()),
            "email": f"test-context-{uuid.uuid4().hex[:8]}@example.com",
        }
    )
    try:
        yield user.id
    finally:
        try:
            await prisma.models.Organization.prisma().delete_many(
                where={"Members": {"some": {"userId": user.id}}}
            )
            await prisma.models.User.prisma().delete_many(where={"id": user.id})
        finally:
            if connected_here and db_client.is_connected():
                await db_client.disconnect()


def _facts(ctx) -> tuple:
    return (
        ctx.org_id,
        ctx.team_id,
        ctx.is_org_owner,
        ctx.org_is_personal,
        ctx.team_is_default,
        ctx.in_own_personal_scope(),
    )


async def test_the_test_helpers_context_is_the_one_a_request_resolves(
    person: str,
) -> None:
    request = Request(
        {
            "type": "http",
            "method": "GET",
            "path": "/",
            "headers": [],
            "query_string": b"",
        }
    )
    resolved = await get_request_context(
        request, {"sub": person, "role": "authenticated"}
    )

    built = await _test_request_context(person)

    assert _facts(built) == _facts(resolved)
    assert built.in_own_personal_scope()
