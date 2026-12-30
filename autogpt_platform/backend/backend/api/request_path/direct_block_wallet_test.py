"""A block run directly is paid for by the wallet of the place it runs in,
end to end through the real app, from the builder and with a v1 API key.

The run is charged in the request that admits it, before the block starts:
in someone's personal organization to their own wallet, in a team
organization to the organization's, never to a member's own. A wallet that
can't pay refuses the run with a 402, the block doesn't run, and the other
wallet is left as it was.
"""

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
import pytest_asyncio
from prisma.enums import APIKeyPermission
from prisma.models import CreditTransaction, OrgBalance, OrgCreditTransaction

from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.basic import StoreValueBlock
from backend.data import credit
from backend.data.auth import api_key
from backend.data.db import prisma
from backend.data.org_credit import get_org_credits
from backend.executor import utils as execution_utils

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("blocks_run_in_process"),
]

PRICE = 5
PLENTY = 100
BLOCK_ID = StoreValueBlock().id


@pytest.fixture(autouse=True)
def priced_and_paid_for(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Credits on, the block at a fixed price, and a record of its runs."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(credit.settings.config, "enable_credit", True)
    monkeypatch.setattr(
        execution_utils, "block_usage_cost", lambda *_args, **_kwargs: (PRICE, {})
    )
    ran: list[Any] = []

    async def run(self, input_data, **_kwargs):
        ran.append(input_data.input)
        yield "output", input_data.input

    monkeypatch.setattr(StoreValueBlock, "run", run)
    return ran


class Place:
    """Someone running a block, and the two wallets that could pay for it."""

    def __init__(self, person: Account, org_id: str, team_id: str, team_org: bool):
        self.person = person
        self.org_id = org_id
        self.team_id = team_id
        self.team_org = team_org

    async def fund(self, own: int, organization: int) -> None:
        await prisma.userbalance.upsert(
            where={"userId": self.person.user_id},
            data={
                "create": {"userId": self.person.user_id, "balance": own},
                "update": {"balance": own},
            },
        )
        if self.team_org:
            await OrgBalance.prisma().upsert(
                where={"orgId": self.org_id},
                data={
                    "create": {"orgId": self.org_id, "balance": organization},
                    "update": {"balance": organization},
                },
            )

    async def wallets(self) -> dict[str, int]:
        own = await prisma.userbalance.find_unique_or_raise(
            where={"userId": self.person.user_id}
        )
        if not self.team_org:
            return {"own": own.balance}
        return {"own": own.balance, "organization": await get_org_credits(self.org_id)}


@pytest_asyncio.fixture(loop_scope="session", params=["personal", "team org"])
async def place(
    request: pytest.FixtureRequest, accounts: Accounts
) -> AsyncIterator[Place]:
    person = await accounts.personal()
    if request.param == "personal":
        made = Place(person, person.org_id, person.team_id, team_org=False)
    else:
        owner = await accounts.personal()
        org_id, team_id = await accounts.team_org(owner)
        await accounts.join(person, org_id, team_id)
        made = Place(person, org_id, team_id, team_org=True)
    try:
        yield made
    finally:
        await CreditTransaction.prisma().delete_many(where={"userId": person.user_id})
        await prisma.userbalance.delete_many(where={"userId": person.user_id})
        await OrgCreditTransaction.prisma().delete_many(where={"orgId": made.org_id})
        await OrgBalance.prisma().delete_many(where={"orgId": made.org_id})


@pytest_asyncio.fixture(loop_scope="session", params=["builder", "v1 key"])
async def run_block(
    request: pytest.FixtureRequest, api: httpx.AsyncClient, place: Place
) -> AsyncIterator[Any]:
    """How the block is run: from the builder in the place's organization
    and team, or with a v1 key made there."""
    plaintext = ""
    if request.param == "v1 key":
        _, plaintext = await api_key.create_api_key(
            name="direct block wallet",
            user_id=place.person.user_id,
            permissions=list(APIKeyPermission),
            organization_id=place.org_id,
            team_id_restriction=place.team_id,
        )

    async def run(value: str) -> httpx.Response:
        if plaintext:
            return await api.post(
                f"/external-api/v1/blocks/{BLOCK_ID}/execute",
                json={"input": value},
                headers={"X-API-Key": plaintext},
            )
        return await api.post(
            f"/api/blocks/{BLOCK_ID}/execute",
            json={"input": value},
            headers=place.person.headers(place.org_id, place.team_id),
        )

    try:
        yield run
    finally:
        await prisma.apikey.delete_many(where={"userId": place.person.user_id})


async def test_the_place_the_block_runs_in_pays_for_it(
    place: Place, run_block: Any, priced_and_paid_for: list[Any]
):
    await place.fund(own=PLENTY, organization=PLENTY)

    response = await run_block("kept")

    assert response.status_code == 200, response.text
    assert response.json() == {"output": ["kept"]}
    assert priced_and_paid_for == ["kept"]
    if place.team_org:
        assert await place.wallets() == {"own": PLENTY, "organization": PLENTY - PRICE}
    else:
        assert await place.wallets() == {"own": PLENTY - PRICE}


async def test_a_wallet_that_cant_pay_refuses_the_run_before_it_starts(
    place: Place, run_block: Any, priced_and_paid_for: list[Any]
):
    # The wallet that pays is short; the other one could pay, and isn't used.
    if place.team_org:
        await place.fund(own=PLENTY, organization=PRICE - 1)
    else:
        await place.fund(own=PRICE - 1, organization=PLENTY)
    before = await place.wallets()

    response = await run_block("never")

    assert response.status_code == 402, response.text
    assert priced_and_paid_for == []
    assert await place.wallets() == before
