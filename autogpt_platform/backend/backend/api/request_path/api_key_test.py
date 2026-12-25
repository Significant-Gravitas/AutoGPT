"""An API key used through the External API is stamped as used, which is how
Settings shows that it has been: against Postgres, through the real v2 app."""

from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from prisma.enums import APIKeyPermission

from backend.api.external.v2.app import v2_app
from backend.api.request_path.conftest import Accounts
from backend.data.auth import api_key
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def v2(accounts: Accounts) -> AsyncIterator[httpx.AsyncClient]:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=v2_app), base_url="http://test"
    ) as client:
        yield client


async def test_a_key_used_through_the_api_is_stamped_as_used(
    accounts: Accounts, v2: httpx.AsyncClient
):
    me = await accounts.personal()
    await accounts.workflow(me)
    key, plaintext = await api_key.create_api_key(
        name="request path",
        user_id=me.user_id,
        permissions=list(APIKeyPermission),
        organization_id=me.org_id,
    )

    response = await v2.get("/library/agents", headers={"X-API-Key": plaintext})

    assert response.status_code == 200, response.text
    stored = await prisma.apikey.find_unique(where={"id": key.id})
    assert stored is not None and stored.lastUsedAt is not None
