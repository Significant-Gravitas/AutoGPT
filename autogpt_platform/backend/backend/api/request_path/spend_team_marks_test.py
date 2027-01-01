"""The spend of an organization, and the list of its charges, say which teams are
private, and name a private team only to those who can see it. End to end through the
real app and Postgres."""

import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Literal

import httpx
import pytest
import pytest_asyncio
from prisma.enums import CreditTransactionType
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.data import credit
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Acme(BaseModel):
    owner: Account
    admin: Account
    billing: Account
    # Manages Board, which is private, and has worked in Sales, which is open.
    lead: Account
    # Has worked in Board, and is in it no more. It was open then, and called Offsite.
    former: Account
    member: Account
    org_id: str
    general: str
    board: str
    sales: str


@pytest.fixture(autouse=True)
def organizations_and_credits_on(
    monkeypatch: pytest.MonkeyPatch, no_schedules: None
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(credit.settings.config, "enable_credit", True)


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
    await prisma.team.update(
        where={"id": board}, data={"joinPolicy": "PRIVATE", "name": "Board"}
    )
    await prisma.teammember.update_many(where={"teamId": board}, data={"isAdmin": True})
    sales = await accounts.team(org_id, member)
    await prisma.team.update(where={"id": sales}, data={"name": "Sales"})
    await prisma.teammember.create(data={"teamId": sales, "userId": lead.user_id})
    try:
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
    finally:
        await prisma.orgcredittransaction.delete_many(where={"orgId": org_id})


@pytest.mark.parametrize("read", ["spend", "charges"])
async def test_a_private_teams_name_shows_only_to_those_who_can_see_the_team(
    api: httpx.AsyncClient, acme: Acme, read: Literal["spend", "charges"]
) -> None:
    board, sales = ("Board", True), ("Sales", False)
    everything = {acme.board: board, acme.sales: sales, None: (None, False)}
    told: list[tuple[Account, dict[str | None, Told]]] = [
        (acme.owner, everything),
        (acme.admin, everything),
        # In neither team: Board is in no list of teams they get.
        (acme.billing, everything),
        (acme.lead, {acme.board: board, acme.sales: sales}),
        # Their charge stays theirs, with what it cost.
        (acme.former, {acme.board: (None, True)}),
        (acme.member, {acme.sales: sales}),
    ]
    for person, teams in told:
        assert await _teams(api, acme, person, read) == teams

    # Back in it, or once it is open, they can see it.
    back = {"teamId": acme.board, "userId": acme.former.user_id}
    await prisma.teammember.create(data=back)
    assert await _teams(api, acme, acme.former, read) == {acme.board: board}
    await prisma.teammember.update_many(where=back, data={"status": "SUSPENDED"})
    assert await _teams(api, acme, acme.former, read) == {acme.board: (None, True)}
    await prisma.team.update(where={"id": acme.board}, data={"joinPolicy": "OPEN"})
    assert await _teams(api, acme, acme.former, read) == {acme.board: ("Board", False)}

    # Deleted while private: nobody is in it any more, its admin included.
    await prisma.team.update(
        where={"id": acme.board},
        data={"joinPolicy": "PRIVATE", "archivedAt": datetime.now(UTC)},
    )
    assert await _teams(api, acme, acme.lead, read) == {
        acme.board: (None, True),
        acme.sales: sales,
    }
    assert await _teams(api, acme, acme.billing, read) == everything


# A team's name, if it is told, and whether it is private.
Told = tuple[str | None, bool]


async def _teams(
    api: httpx.AsyncClient,
    acme: Acme,
    person: Account,
    read: Literal["spend", "charges"],
) -> dict[str | None, Told]:
    path, rows, cost = {
        "spend": (f"/api/orgs/{acme.org_id}/spend", "teams", "total_spent"),
        "charges": ("/api/credits/transactions", "transactions", "amount"),
    }[read]
    answered = await api.get(path, headers=person.headers(acme.org_id, acme.general))
    assert answered.status_code == 200, answered.text
    listed = answered.json()[rows]
    assert all(row[cost] for row in listed)
    return {
        row["team_id"]: (row["team_name"], row["team_is_private"]) for row in listed
    }
