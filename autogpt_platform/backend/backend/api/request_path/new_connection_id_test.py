"""A person's new connection gets its id from the server, whatever the request says,
and is found under the id that comes back. Through the real app and Postgres."""

import uuid
from collections.abc import AsyncIterator
from typing import Any

import pytest
import pytest_asyncio
from httpx import AsyncClient

from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

CONNECTIONS = "/api/integrations/openai/credentials"
SECRETS: dict[str, dict[str, Any]] = {
    "api_key": {"api_key": "sk-mine"},
    "user_password": {"username": "me", "password": "mine-too"},
}


@pytest_asyncio.fixture(loop_scope="session")
async def person(accounts: Accounts) -> AsyncIterator[Account]:
    made = await accounts.personal()
    yield made
    await prisma.integrationcredential.delete_many(
        where={"organizationId": made.org_id}
    )


@pytest.mark.parametrize("kind", list(SECRETS))
async def test_the_server_makes_the_id_and_sends_it_back(
    api: AsyncClient, person: Account, kind: str
) -> None:
    asked = str(uuid.uuid4())

    async def added(**more: str) -> str:
        answer = await api.post(
            CONNECTIONS,
            json={"provider": "openai", "type": kind, "title": "Mine"}
            | SECRETS[kind]
            | more,
            headers=person.headers(),
        )
        assert answer.status_code == 201, answer.text
        return answer.json()["id"]

    # Asked for twice, it is two connections.
    ids = [await added(id=asked), await added(id=asked), await added()]

    assert len({asked, *ids}) == 4
    for made in ids:
        found = await api.get(f"{CONNECTIONS}/{made}", headers=person.headers())
        assert (found.status_code, found.json()["id"]) == (200, made)
    missing = await api.get(f"{CONNECTIONS}/{asked}", headers=person.headers())
    assert missing.status_code == 404
    listed = await api.get(CONNECTIONS, headers=person.headers())
    assert {one["id"] for one in listed.json() if one["title"] == "Mine"} == set(ids)
