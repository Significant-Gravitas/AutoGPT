"""A v2 key reads and changes the connections its owner keeps in the
organization it acts in, end to end through the real app: a company's key
neither lists nor deletes its owner's personal connections, and one it adds
lands in the company's, where the personal key doesn't see it.
"""

import httpx
import pytest
from prisma.enums import APIKeyPermission

from backend.api.request_path.conftest import Account, Accounts
from backend.data.auth import api_key

pytestmark = pytest.mark.asyncio(loop_scope="session")

CREDENTIALS = "/api/v2/integrations/credentials"
TITLES = {"personal", "company"}


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


async def _key(person: Account, organization_id: str) -> dict[str, str]:
    _, plaintext = await api_key.create_api_key(
        name="credential scope",
        user_id=person.user_id,
        permissions=list(APIKeyPermission),
        organization_id=organization_id,
    )
    return {"X-API-Key": plaintext}


def _connection(title: str) -> dict:
    return {
        "type": "api_key",
        "provider": "openai",
        "title": title,
        "api_key": f"sk-{title}-key",
    }


async def _titles(api: httpx.AsyncClient, key: dict[str, str]) -> set[str]:
    listed = await api.get(CREDENTIALS, headers=key)
    assert listed.status_code == 200, listed.text
    return {item["title"] for item in listed.json()["items"]} & TITLES


async def test_a_companys_key_works_on_the_companys_connections_only(
    api: httpx.AsyncClient, accounts: Accounts
):
    # The connections go with their organizations when the accounts do.
    person = await accounts.personal()
    company, _ = await accounts.team_org(person)
    personal_key = await _key(person, person.org_id)
    company_key = await _key(person, company)
    made = await api.post(
        CREDENTIALS, headers=personal_key, json=_connection("personal")
    )
    assert made.status_code == 201, made.text
    added = await api.post(
        CREDENTIALS, headers=company_key, json=_connection("company")
    )
    assert added.status_code == 201, added.text

    deleted = await api.delete(
        f"{CREDENTIALS}/{made.json()['id']}", headers=company_key
    )

    assert {
        "the personal key sees": await _titles(api, personal_key),
        "the company's key sees": await _titles(api, company_key),
        "the company's key deletes the personal one": deleted.status_code,
    } == {
        "the personal key sees": {"personal"},
        "the company's key sees": {"company"},
        "the company's key deletes the personal one": 404,
    }
