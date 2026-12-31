"""The list of only an organization's own workflows, those in none of its teams, end to
end through the real app: everyone in the organization reads the same list, whichever team
they have open, and nothing else is in it."""

from typing import Any

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.data import graph as graph_db
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

COMPANY_WIDE = {"company_wide": "true"}


class Company(BaseModel):
    owner: Account
    member: Account
    outsider: Account
    org_id: str
    general: str
    sales: str


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def company(accounts: Accounts) -> Company:
    owner, member, outsider = [await accounts.personal() for _ in range(3)]
    org_id, general = await accounts.team_org(owner)
    await accounts.join(member, org_id, general)
    return Company(
        owner=owner,
        member=member,
        outsider=outsider,
        org_id=org_id,
        general=general,
        sales=await accounts.team(org_id, owner),
    )


async def test_everyone_lists_the_same_whichever_team_they_have_open(
    api: httpx.AsyncClient, company: Company
) -> None:
    owner, member = company.owner, company.member
    at_home = {"X-Org-Id": company.org_id}
    await _make(api, "Holiday list", {**owner.signed_in(), **at_home})
    await _make(api, "Expenses", {**owner.signed_in(), **at_home})
    await _make(api, "General's", member.headers(company.org_id, company.general))
    await _make(api, "Sales's", owner.headers(company.org_id, company.sales))
    await _make(api, "My own", member.headers())

    for person, headers in (
        (member, at_home),
        (member, member.headers(company.org_id, company.general)),
        (owner, at_home),
        (owner, owner.headers(company.org_id, company.sales)),
    ):
        listed = await _list(api, {**person.signed_in(), **headers}, COMPANY_WIDE)
        assert _names(listed) == {"Holiday list", "Expenses"}
        assert listed["pagination"]["total_items"] == 2

    # Without it the list stays what it was: a team's alone, or all they see.
    in_sales = await _list(api, owner.headers(company.org_id, company.sales), {})
    assert _names(in_sales) == {"Sales's"}
    everything = await _list(api, {**member.signed_in(), **at_home}, {})
    assert _names(everything) == {"Holiday list", "Expenses", "General's"}


async def test_it_pages_and_searches_as_the_whole_list_does(
    api: httpx.AsyncClient, company: Company
) -> None:
    headers = {**company.member.signed_in(), "X-Org-Id": company.org_id}
    owners = {**company.owner.signed_in(), "X-Org-Id": company.org_id}
    for name in ("Holiday list", "Expenses", "Weekly expenses"):
        await _make(api, name, owners)
    in_general = company.member.headers(company.org_id, company.general)
    await _make(api, "General's expenses", in_general)

    pages = [
        await _list(api, headers, {**COMPANY_WIDE, "page_size": "2", "page": page})
        for page in ("1", "2")
    ]
    assert [len(page["agents"]) for page in pages] == [2, 1]
    assert _names(pages[0]) | _names(pages[1]) == {
        "Holiday list",
        "Expenses",
        "Weekly expenses",
    }
    found = await _list(api, headers, {**COMPANY_WIDE, "search_term": "expenses"})
    assert _names(found) == {"Expenses", "Weekly expenses"}


async def test_only_who_is_in_the_organization_lists_them(
    api: httpx.AsyncClient, company: Company
) -> None:
    at_home = {"X-Org-Id": company.org_id}
    await _make(api, "Holiday list", {**company.owner.signed_in(), **at_home})

    async def refused(person: Account) -> None:
        for headers in (at_home, person.headers(company.org_id, company.general)):
            answered = await api.get(
                "/api/library/agents",
                params=COMPANY_WIDE,
                headers={**person.signed_in(), **headers},
            )
            assert answered.status_code == 403, answered.text

    await refused(company.outsider)
    # In their own organization, nobody else's.
    assert not _names(await _list(api, company.outsider.headers(), COMPANY_WIDE))
    removed = await api.delete(
        f"/api/orgs/{company.org_id}/members/{company.member.user_id}",
        headers=company.owner.headers(company.org_id, company.general),
    )
    assert removed.is_success, removed.text
    await refused(company.member)


async def _make(api: httpx.AsyncClient, name: str, headers: dict[str, str]) -> None:
    graph = graph_db.Graph(name=name, description="")
    made = await api.post(
        "/api/graphs",
        json={"graph": graph.model_dump(mode="json"), "source": "upload"},
        headers=headers,
    )
    assert made.status_code == 200, made.text
    assert await prisma.libraryagent.count(where={"agentGraphId": made.json()["id"]})


async def _list(
    api: httpx.AsyncClient, headers: dict[str, str], params: dict[str, str]
) -> dict[str, Any]:
    listed = await api.get("/api/library/agents", params=params, headers=headers)
    assert listed.status_code == 200, listed.text
    return listed.json()


def _names(listed: dict[str, Any]) -> set[str]:
    return {agent["name"] for agent in listed["agents"]}
