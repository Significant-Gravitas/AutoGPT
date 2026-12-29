"""``GET /api/credits/transactions`` narrowed by team, by person and from a
first day, end to end through the real app and Postgres.

Whoever reads it, a filter leaves charges out of the list they get without one
and changes nothing in those that stay: it never shows a charge, or anything of
one, that the list without it doesn't.

Acme has two teams, Sales and Support. Its owner, admin, billing manager,
Sales' admin and a member of each team ran something: in their teams, in the
other one they are also in, or in no team.
"""

import itertools
import uuid
from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
import pytest_asyncio
from prisma.enums import CreditTransactionType
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.data import credit
from backend.data.db import prisma
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")

URL = "/api/credits/transactions"
MIDNIGHT = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
FIRST_DAY = MIDNIGHT - timedelta(days=5)

Charge = dict[str, Any]


class Acme(BaseModel):
    people: dict[str, Account]
    stranger: Account
    org_id: str
    general: str
    sales: str
    support: str

    def id_of(self, name: str) -> str:
        return self.people[name].user_id


@pytest.fixture(autouse=True)
def organizations_and_credits_on(
    monkeypatch: pytest.MonkeyPatch, no_schedules: None
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(credit.settings.config, "enable_credit", True)


@pytest_asyncio.fixture(loop_scope="session")
async def acme(accounts: Accounts) -> AsyncIterator[Acme]:
    names = ("owner", "admin", "billing", "sales admin", "seller", "supporter")
    people = {name: await accounts.personal() for name in names}
    org_id, general = await accounts.team_org(people["owner"])
    for name in names[1:]:
        await accounts.join(people[name], org_id, general)
    for name, role in (("admin", "isAdmin"), ("billing", "isBillingManager")):
        await prisma.orgmember.update_many(
            where={"orgId": org_id, "userId": people[name].user_id}, data={role: True}
        )
    sales = await accounts.team(org_id, people["sales admin"])
    await prisma.teammember.update_many(where={"teamId": sales}, data={"isAdmin": True})
    support = await accounts.team(org_id, people["supporter"])
    for team, name in ((sales, "seller"), (support, "seller")):
        await prisma.teammember.create(
            data={"teamId": team, "userId": people[name].user_id}
        )
    made = Acme(
        people=people,
        stranger=await accounts.personal(),
        org_id=org_id,
        general=general,
        sales=sales,
        support=support,
    )
    try:
        await _charge_everyone(made)
        yield made
    finally:
        await prisma.orgcredittransaction.delete_many(where={"orgId": org_id})


READERS = {
    # Who reads, and how many of the twelve entries of the ledger they see.
    "owner": 12,
    "admin": 12,
    "billing": 12,
    "sales admin": 5,
    "seller": 4,
    "supporter": 1,
}


@pytest.mark.parametrize("reader", READERS)
async def test_a_filter_only_leaves_charges_out(
    api: httpx.AsyncClient, acme: Acme, reader: str
) -> None:
    """Every team, person and first day there is, one by one and together,
    also those the reader may not see and ones that don't exist."""
    everything = await _list(api, acme, reader)
    assert len(everything) == READERS[reader]
    teams: list[tuple[dict[str, Any], Callable[[Charge], bool]]] = [
        ({}, lambda _: True),
        ({"in_no_team": True}, lambda c: _is_usage(c) and c["team_id"] is None),
        *[
            ({"team_id": id}, lambda c, id=id: _is_usage(c) and c["team_id"] == id)
            for id in (acme.sales, acme.support, acme.general, "no-such-team")
        ],
    ]
    persons = [
        ({}, lambda _: True),
        *[
            (
                {"initiated_by_user_id": id},
                lambda c, id=id: _is_usage(c) and c["initiated_by_user_id"] == id,
            )
            for id in (
                *(person.user_id for person in acme.people.values()),
                acme.stranger.user_id,
                "nobody",
            )
        ],
    ]
    days = [
        ({}, lambda _: True),
        *[
            ({"from": day.isoformat()}, lambda c, day=day: _latest(c) >= day)
            for day in (FIRST_DAY, MIDNIGHT + timedelta(days=1))
        ],
    ]

    kept = set()
    for team, person, day in itertools.product(teams, persons, days):
        asked = {**team[0], **person[0], **day[0]}
        expected = [c for c in everything if team[1](c) and person[1](c) and day[1](c)]
        assert await _list(api, acme, reader, **asked) == expected, asked
        kept.add(len(expected))
    # The filters did leave some out and some in.
    assert len(kept) > 1


async def test_what_the_owner_gets_for_a_team_a_person_and_a_first_day(
    api: httpx.AsyncClient, acme: Acme
) -> None:
    async def amounts(**asked: Any) -> list[int]:
        return [-c["amount"] for c in await _list(api, acme, "owner", **asked)]

    first_day = FIRST_DAY.isoformat()
    seller = acme.id_of("seller")

    assert await amounts(team_id=acme.sales) == [11, 31, 20, 30]
    assert await amounts(in_no_team=True) == [33, 50, 10, 21]
    assert sorted(await amounts(initiated_by_user_id=seller)) == [30, 31, 32, 33]
    assert await amounts(initiated_by_user_id=seller, team_id=acme.sales) == [31, 30]
    assert await amounts(team_id=acme.sales, **{"from": first_day}) == [11, 31, 20]
    # A run counts by its last entry, and whole: its cost isn't cut at midnight.
    assert await amounts(team_id=acme.support, **{"from": first_day}) == [32, 40, 65]


async def test_the_ones_whose_role_covers_less_find_no_more_with_a_filter(
    api: httpx.AsyncClient, acme: Acme
) -> None:
    async def told(reader: str, **asked: Any) -> list[tuple[int, bool]]:
        listed = await _list(api, acme, reader, **asked)
        return [(-c["amount"], c["details_hidden"]) for c in listed]

    # Sales' admin sees nothing of Support's, nor of what its seller did there.
    assert await told("sales admin", team_id=acme.support) == []
    seller = acme.id_of("seller")
    assert await told("sales admin", initiated_by_user_id=seller) == [
        (31, False),
        (30, False),
    ]
    # A member finds only their own, whatever team or person they name.
    assert await told("seller", initiated_by_user_id=acme.id_of("owner")) == []
    assert await told("supporter", team_id=acme.sales) == []
    # A billing manager gets the money, and not what it was for.
    assert await told("billing", initiated_by_user_id=seller, team_id=acme.sales) == [
        (31, True),
        (30, True),
    ]
    assert await told("billing", initiated_by_user_id=acme.id_of("billing")) == [
        (50, False)
    ]


async def test_pages_of_a_narrowed_list_hold_all_of_it_once(
    api: httpx.AsyncClient, acme: Acme
) -> None:
    asked = {"team_id": acme.sales, "from": (FIRST_DAY - timedelta(days=5)).isoformat()}
    whole = await _list(api, acme, "owner", **asked)
    paged: list[Charge] = []
    cursor = None
    for _ in whole:
        page = await _get(
            api,
            acme,
            "owner",
            transaction_count_limit=1,
            **asked,
            **({"cursor": cursor} if cursor else {}),
        )
        assert page.status_code == 200, page.text
        paged += page.json()["transactions"]
        cursor = page.json()["next_cursor"]
    assert (len(whole), paged, cursor) == (4, whole, None)

    # A page's place in one list is none in another, narrowed or not.
    first = await _get(api, acme, "owner", transaction_count_limit=1, **asked)
    cursor = first.json()["next_cursor"]
    for other in ({}, {"team_id": acme.support}, {**asked, "team_id": acme.support}):
        refused = await _get(api, acme, "owner", cursor=cursor, **other)
        assert refused.status_code == 400, refused.text


async def test_nobody_outside_the_organization_narrows_its_charges(
    api: httpx.AsyncClient, acme: Acme
) -> None:
    """Someone in another one, naming this one or theirs, and a member removed
    a moment ago."""
    removed = await api.delete(
        f"/api/orgs/{acme.org_id}/members/{acme.id_of('supporter')}",
        headers=acme.people["owner"].headers(acme.org_id, acme.general),
    )
    assert removed.status_code == 204, removed.text
    asked = {"team_id": acme.support}
    for person in (acme.stranger, acme.people["supporter"]):
        refused = await api.get(
            URL, params=asked, headers=person.headers(acme.org_id, acme.general)
        )
        assert refused.status_code == 403, refused.text

    # A personal wallet's charges are its owner's, in no team: it takes a day.
    own = acme.stranger.headers()
    for params in (asked, {"initiated_by_user_id": acme.id_of("owner")}):
        refused = await api.get(URL, params=params, headers=own)
        assert refused.status_code == 400, refused.text
        assert "Only an organization's charges" in refused.text
    for days, amount in ((6, 7), (4, 9)):
        await prisma.credittransaction.create(
            data={
                "userId": acme.stranger.user_id,
                "transactionKey": f"own-{uuid.uuid4()}",
                "createdAt": MIDNIGHT - timedelta(days=days),
                "amount": -amount,
                "type": CreditTransactionType.USAGE,
            }
        )
    listed = await api.get(URL, params={"from": FIRST_DAY.isoformat()}, headers=own)
    assert [c["amount"] for c in listed.json()["transactions"]] == [-9]


@pytest.mark.parametrize(
    "asked",
    [
        {"team_id": "a-team", "in_no_team": True},
        {"team_id": "a\x00team"},
        {"initiated_by_user_id": "a\x00person"},
        {"from": "0001-01-01T00:00:00+01:00"},
        {"from": "9999-12-31T23:59:59-01:00"},
    ],
    ids=["one team and none", "team", "person", "before all dates", "after them"],
)
async def test_what_cannot_be_asked_is_refused_and_is_no_failure_of_ours(
    api: httpx.AsyncClient, acme: Acme, asked: dict[str, Any]
) -> None:
    refused = await _get(api, acme, "owner", **asked)

    assert refused.status_code == 422, refused.text


async def _charge_everyone(made: Acme) -> None:
    for name, team, days, amount in (
        ("seller", made.sales, 9, 30),
        ("seller", made.sales, 2, 31),
        ("seller", made.support, 2, 32),
        ("seller", None, 1, 33),
        ("sales admin", made.sales, 3, 20),
        ("sales admin", None, 8, 21),
        ("supporter", made.support, 4, 40),
        ("owner", None, 7, 10),
        ("owner", made.sales, 1, 11),
        ("billing", None, 2, 50),
    ):
        await _run(made, name, team, MIDNIGHT - timedelta(days=days), amount)
    # One run whose first step was before the first day, and its last after it.
    await _run(
        made, "admin", made.support, FIRST_DAY - timedelta(hours=1), 60, FIRST_DAY, 5
    )
    await _add_row(
        made, "owner", None, FIRST_DAY, 1000, CreditTransactionType.TOP_UP, {}
    )


async def _list(
    api: httpx.AsyncClient, acme: Acme, reader: str, **asked: Any
) -> list[Charge]:
    listed = await _get(api, acme, reader, **asked)
    assert listed.status_code == 200, listed.text
    return listed.json()["transactions"]


async def _get(
    api: httpx.AsyncClient, acme: Acme, reader: str, **asked: Any
) -> httpx.Response:
    headers = acme.people[reader].headers(acme.org_id, acme.general)
    return await api.get(URL, params=asked, headers=headers)


def _is_usage(charge: Charge) -> bool:
    return charge["transaction_type"] == "USAGE"


def _latest(charge: Charge) -> datetime:
    return datetime.fromisoformat(charge["transaction_time"])


async def _run(
    acme: Acme,
    name: str,
    team: str | None,
    at: datetime,
    amount: int,
    fee_at: datetime | None = None,
    fee: int = 0,
) -> None:
    """A run's step, and its fee if it had one, later on."""
    run = {"graph_exec_id": str(uuid.uuid4()), "graph_id": str(uuid.uuid4())}
    step = {**run, "node_exec_id": str(uuid.uuid4()), "block": "AITextGeneratorBlock"}
    usage = CreditTransactionType.USAGE
    await _add_row(acme, name, team, at, -amount, usage, step)
    if fee_at is not None:
        charged = {**run, "input": {"charge": "Execution Cost"}}
        await _add_row(acme, name, team, fee_at, -fee, usage, charged)


async def _add_row(
    acme: Acme,
    name: str,
    team: str | None,
    at: datetime,
    amount: int,
    kind: CreditTransactionType,
    metadata: dict[str, Any],
) -> None:
    await prisma.orgcredittransaction.create(
        data={
            "orgId": acme.org_id,
            "transactionKey": f"charge-{uuid.uuid4()}",
            "initiatedByUserId": acme.id_of(name),
            "teamId": team,
            "createdAt": at,
            "amount": amount,
            "type": kind,
            "metadata": SafeJson(metadata),
        }
    )
