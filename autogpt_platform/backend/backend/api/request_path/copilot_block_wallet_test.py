"""A block Otto runs in a chat is paid for by the wallet of the organization
the chat is in, end to end through the copilot's run_block tool and the
database.

The run is debited before the block starts and settled to what it cost once
it ends, or given back whole when it stopped before doing any work. In
someone's personal organization that is their own wallet; in a team
organization it is the organization's, never a member's own, so a member
with nothing in their own wallet runs blocks the organization pays for. A
wallet that can't pay refuses the run before the block starts, and the
other wallet is left as it was.
"""

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

import pytest
import pytest_asyncio
from prisma.models import CreditTransaction, OrgBalance, OrgCreditTransaction

from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.basic import StoreValueBlock
from backend.blocks.helpers.review import ReviewReadError
from backend.copilot.tools import helpers
from backend.copilot.tools._test_data import make_session
from backend.copilot.tools.models import (
    BlockOutputResponse,
    ErrorResponse,
    ToolResponseBase,
)
from backend.copilot.tools.run_block import RunBlockTool
from backend.data import credit
from backend.data.db import prisma
from backend.data.org_credit import get_org_credits

pytestmark = pytest.mark.asyncio(loop_scope="session")

PRICE = 5
PLENTY = 100
UNREADABLE_REVIEW = "a step whose saved review can't be read"


class Prices:
    """What a run turns out to have cost once it ends; it is debited PRICE
    before it starts."""

    def __init__(self) -> None:
        self.settled = PRICE


@pytest.fixture(autouse=True)
def prices(monkeypatch: pytest.MonkeyPatch) -> Prices:
    """Organizations and credits on, and the block at a price."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(credit.settings.config, "enable_credit", True)
    made = Prices()

    def priced(block, input_data, stats=None, **_kwargs):
        return (PRICE if stats is None else made.settled), {}

    monkeypatch.setattr(helpers, "block_usage_cost", priced)
    return made


class WhileItRuns:
    """What happens while the block runs, if anything."""

    def __init__(self) -> None:
        self.action: Callable[[], Awaitable[None]] | None = None


@pytest.fixture(autouse=True)
def while_it_runs() -> WhileItRuns:
    return WhileItRuns()


@pytest.fixture(autouse=True)
def ran(monkeypatch: pytest.MonkeyPatch, while_it_runs: WhileItRuns) -> list[Any]:
    """The values the block stored. A step whose saved review can't be read
    stops before it does anything, so its run is given back whole."""
    values: list[Any] = []

    async def run(self, input_data, **_kwargs):
        if input_data.input == UNREADABLE_REVIEW:
            raise ReviewReadError("The review saved for this step could not be read")
        if while_it_runs.action is not None:
            await while_it_runs.action()
        values.append(input_data.input)
        yield "output", input_data.input

    monkeypatch.setattr(StoreValueBlock, "run", run)
    return values


class Place:
    """Someone chatting with Otto, the organization and team the chat is in,
    and the two wallets that could pay for a block Otto runs there."""

    def __init__(self, person: Account, org_id: str, team_id: str, team_org: bool):
        self.person = person
        self.org_id = org_id
        self.team_id = team_id
        self.team_org = team_org

    async def run(self, value: str) -> ToolResponseBase:
        """Otto's run_block call, in a chat in this organization and team."""
        return await RunBlockTool()._execute(
            user_id=self.person.user_id,
            session=make_session(
                self.person.user_id,
                organization_id=self.org_id,
                team_id=self.team_id,
            ),
            block_id=StoreValueBlock().id,
            input_data={"input": value},
        )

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

    async def ledgers(self) -> dict[str, list[int]]:
        """The amounts each wallet's ledger recorded, smallest first."""
        own = await CreditTransaction.prisma().find_many(
            where={"userId": self.person.user_id}
        )
        if not self.team_org:
            return {"own": sorted(row.amount for row in own)}
        organization = await OrgCreditTransaction.prisma().find_many(
            where={"orgId": self.org_id}
        )
        return {
            "own": sorted(row.amount for row in own),
            "organization": sorted(row.amount for row in organization),
        }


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


async def test_the_place_the_chat_is_in_pays_for_the_block(
    place: Place, ran: list[Any]
):
    await place.fund(own=PLENTY, organization=PLENTY)

    reply = await place.run("kept")

    assert isinstance(reply, BlockOutputResponse), reply
    assert reply.outputs == {"output": ["kept"]}
    assert ran == ["kept"]
    if not place.team_org:
        assert await place.wallets() == {"own": PLENTY - PRICE}
        return
    assert await place.wallets() == {"own": PLENTY, "organization": PLENTY - PRICE}
    # The organization's ledger says who spent it, and in which team.
    [debit] = await OrgCreditTransaction.prisma().find_many(
        where={"orgId": place.org_id}
    )
    assert (debit.amount, debit.initiatedByUserId, debit.teamId) == (
        -PRICE,
        place.person.user_id,
        place.team_id,
    )


@pytest.mark.parametrize("place", ["team org"], indirect=True)
async def test_a_member_with_an_empty_wallet_runs_blocks_the_team_pays_for(
    place: Place, ran: list[Any]
):
    await place.fund(own=0, organization=PLENTY)

    reply = await place.run("kept")

    assert isinstance(reply, BlockOutputResponse), reply
    assert ran == ["kept"]
    assert await place.wallets() == {"own": 0, "organization": PLENTY - PRICE}


async def test_a_wallet_that_cant_pay_refuses_the_run_before_it_starts(
    place: Place, ran: list[Any]
):
    # The wallet that pays is short; the other one could pay, and isn't used.
    if place.team_org:
        await place.fund(own=PLENTY, organization=PRICE - 1)
    else:
        await place.fund(own=PRICE - 1, organization=PLENTY)
    before = await place.wallets()

    reply = await place.run("never")

    assert isinstance(reply, ErrorResponse), reply
    assert "Insufficient credits" in reply.message
    assert ran == []
    assert await place.wallets() == before


@pytest.mark.parametrize(
    "settled", [PRICE + 3, PRICE - 3], ids=["cost more", "cost less"]
)
async def test_a_run_settles_on_the_wallet_its_debit_came_from(
    place: Place, prices: Prices, settled: int
):
    prices.settled = settled
    await place.fund(own=PLENTY, organization=PLENTY)

    reply = await place.run("kept")

    assert isinstance(reply, BlockOutputResponse), reply
    if place.team_org:
        assert await place.wallets() == {
            "own": PLENTY,
            "organization": PLENTY - settled,
        }
    else:
        assert await place.wallets() == {"own": PLENTY - settled}


@pytest.mark.parametrize("place", ["personal"], indirect=True)
async def test_a_run_settles_where_it_began_when_its_organization_changes_meanwhile(
    place: Place, prices: Prices, accounts: Accounts, while_it_runs: WhileItRuns
):
    """The person turns their personal organization into a team organization
    while the block runs. The wallet was decided as the run began, so it
    settles on their own wallet, where it was debited, and the team
    organization, which starts at nothing, pays none of it."""
    prices.settled = PRICE + 3
    await place.fund(own=PLENTY, organization=0)
    while_it_runs.action = lambda: accounts.convert(place.person)

    reply = await place.run("kept")

    assert isinstance(reply, BlockOutputResponse), reply
    assert await place.wallets() == {"own": PLENTY - PRICE - 3}
    assert await get_org_credits(place.org_id) == 0


async def test_a_run_given_back_returns_to_the_wallet_its_debit_came_from(
    place: Place, ran: list[Any]
):
    await place.fund(own=PLENTY, organization=PLENTY)

    reply = await place.run(UNREADABLE_REVIEW)

    assert isinstance(reply, ErrorResponse), reply
    assert ran == []
    # Debited before the step started, then given back, on the paying wallet.
    if place.team_org:
        assert await place.wallets() == {"own": PLENTY, "organization": PLENTY}
        assert await place.ledgers() == {"own": [], "organization": [-PRICE, PRICE]}
    else:
        assert await place.wallets() == {"own": PLENTY}
        assert await place.ledgers() == {"own": [-PRICE, PRICE]}
