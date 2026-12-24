"""At a team organization's home, the API keys page lists the caller's keys
pinned to each team they are in, and can suspend, change and revoke them
there: each change acts in the key's own team, checked live as the read is.
End to end through the app's own routes and Postgres."""

import uuid
from collections.abc import AsyncIterator

import fastapi
import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth.jwt_utils import get_jwt_payload

from backend.api.features.api_keys.routes import router as api_keys_router
from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import team_db
from backend.data.auth.api_key import APIKeyPermission, create_api_key
from backend.data.db import prisma
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")

app = fastapi.FastAPI()
app.include_router(api_keys_router, prefix="/api/api-keys")


@pytest_asyncio.fixture(loop_scope="session")
async def owner(server: SpinTestServer) -> AsyncIterator[str]:
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"keys-{uuid.uuid4().hex[:8]}@example.com"}
    )
    try:
        yield user.id
    finally:
        await prisma.organization.delete_many(
            where={"Members": {"some": {"userId": user.id}}}
        )
        await prisma.user.delete_many(where={"id": user.id})


async def test_a_team_key_is_managed_from_the_organizations_home(owner: str):
    org = await orgs_db.create_org(
        "Keys at home", f"keys-at-home-{uuid.uuid4().hex[:8]}", owner
    )
    team = await team_db.create_team(org.id, "Squad", owner)
    key, _ = await create_api_key(
        name="Squad key",
        user_id=owner,
        permissions=[APIKeyPermission.READ_GRAPH],
        organization_id=org.id,
        team_id_restriction=team.id,
    )
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": owner,
        "role": "user",
        "email": "owner@example.com",
    }
    at_home = {"X-Org-Id": org.id}
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            listed = await client.get("/api/api-keys", headers=at_home)
            changed = await client.put(
                f"/api/api-keys/{key.id}/permissions",
                headers=at_home,
                json={"permissions": [APIKeyPermission.READ_GRAPH.value]},
            )
            suspended = await client.post(
                f"/api/api-keys/{key.id}/suspend", headers=at_home
            )
            revoked = await client.delete(f"/api/api-keys/{key.id}", headers=at_home)
    finally:
        app.dependency_overrides.clear()

    assert listed.status_code == 200, listed.text
    assert key.id in {row["id"] for row in listed.json()}
    for answer in (changed, suspended, revoked):
        assert answer.status_code == 200, answer.text
        assert answer.json()["id"] == key.id
    assert revoked.json()["status"] == "REVOKED"
