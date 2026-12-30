"""``GET /api/orgs/{org_id}/spend`` says which of the teams it names are private, end to
end through the real app and Postgres, and names no team to anyone it didn't name it to."""

import uuid
from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio
from prisma.enums import CreditTransactionType
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Acme(BaseModel):
    owner: Account
    admin: Account
    billing: Account
    # Manages Board, which is private, and has worked in Sales, which is open.
    lead: Account
    # Has worked in Board, and is in it no more.
    former: Account
    member: Account
    org_id: str
    general: str
    board: str
    sales: str


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def acme(accounts: Accounts) -> AsyncIterator[Acme]:
    people = [await accounts.personal() for _ in range(6)]
    owner, admin, billing, lead, former, member = people
    org_id, general = await accounts.team_org(owner)
    for person in people[1:]:
        await accounts.join(person, org_id, general)
    for person, role in ((admin, "isAdmin"), (billing, "isBillingManager")):
        await prisma.orgmember.update_many(
            where={"orgId": org_id, "userId": person.user_id}, data={role: True}
        )
    board = await accounts.team(org_id, lead)
    await prisma.team.update(where={"id": board}, data={"joinPolicy": "PRIVATE"})
    await prisma.teammember.update_many(where={"teamId": board}, data={"isAdmin": True})
    sales = await accounts.team(org_id, member)
    for person, team in (
        (lead, board),
        (former, board),
        (lead, sales),
        (member, sales),
        (owner, None),
    ):
        await prisma.orgcredittransaction.create(
            data={
                "orgId": org_id,
                "teamId": team,
                "initiatedByUserId": person.user_id,
                "transactionKey": f"spend-{uuid.uuid4().hex}",
                "amount": -10,
                "type": CreditTransactionType.USAGE,
            }
        )
    yield Acme(
        owner=owner,
        admin=admin,
        billing=billing,
        lead=lead,
        former=former,
        member=member,
        org_id=org_id,
        general=general,
        board=board,
        sales=sales,
    )
    await prisma.orgcredittransaction.delete_many(where={"orgId": org_id})


async def test_each_reader_learns_it_of_the_teams_they_are_named(
    api: httpx.AsyncClient, acme: Acme
) -> None:
    everything = {acme.board: True, acme.sales: False, None: False}
    told: list[tuple[Account, dict[str | None, bool]]] = [
        (acme.owner, everything),
        (acme.admin, everything),
        # In neither team: Board is in no list of teams they get.
        (acme.billing, everything),
        (acme.lead, {acme.board: True, acme.sales: False}),
        (acme.former, {acme.board: True}),
        (acme.member, {acme.sales: False}),
    ]
    for person, teams in told:
        assert await _teams(api, acme, person) == teams

    await prisma.team.update(where={"id": acme.board}, data={"joinPolicy": "OPEN"})
    assert await _teams(api, acme, acme.billing) == {**everything, acme.board: False}


async def _teams(
    api: httpx.AsyncClient, acme: Acme, person: Account
) -> dict[str | None, bool]:
    answered = await api.get(
        f"/api/orgs/{acme.org_id}/spend",
        headers=person.headers(acme.org_id, acme.general),
    )
    assert answered.status_code == 200, answered.text
    teams = answered.json()["teams"]
    assert all(
        (team["team_id"] is None) == (team["team_name"] is None) for team in teams
    )
    return {team["team_id"]: team["team_is_private"] for team in teams}
