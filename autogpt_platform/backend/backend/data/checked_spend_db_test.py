"""A run's charge, checked in its call, against Postgres, through the
database manager's own app and the retrying client the executor uses.

The executor names the run's scope on a node's pre-flight charge
(`backend.executor.manager`), so the database manager checks the spend in
the call that debits (`backend.data.scoped_writes`): refused, with nothing
debited, once the run's user has no access there. A refund, a close-out, is
sent without a scope and lands whatever that access is by then. A spend that
tops a balance up by charging a card does that once its check has let go
(`backend.data.checked_calls.after_the_check`): inside the check's bounds a
slow card charge would fail a debit already made, and the client would debit
it again.
"""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any, cast

import httpx
import pytest
import pytest_asyncio
from prisma.enums import CreditTransactionType, OrgMemberStatus
from prisma.models import CreditTransaction, OrgBalance, OrgCreditTransaction

from backend.api.request_path.conftest import Accounts
from backend.data import credit, tenancy
from backend.data.acting_for import acting_for
from backend.data.credit import UsageTransactionMetadata, UserCredit
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.data.model import AutoTopUpConfig
from backend.data.org_credit import get_org_credits
from backend.data.scoped_writes import ScopedWriteRefused
from backend.data.scoped_writes_test import AnotherProcess
from backend.util import service as service_module
from backend.util.json import SafeJson
from backend.util.service import get_service_client
from backend.util.service_auth import internal_auth_headers

pytestmark = pytest.mark.asyncio(loop_scope="session")

SPEND = UsageTransactionMetadata(
    graph_exec_id="graph-exec-1", graph_id="graph-1", node_exec_id="node-exec-1"
)
# The bound on a checked write's transaction, shortened, and a card charge
# that answers well after it: three times as long.
BOUND = timedelta(seconds=1)
CARD_ANSWERS_AFTER_SECONDS = 3


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


@pytest.fixture(autouse=True)
def credits_on(monkeypatch: pytest.MonkeyPatch) -> None:
    # A spend is free where credits are off.
    monkeypatch.setattr(credit.settings.config, "enable_credit", True)


@asynccontextmanager
async def _database_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[tuple[DatabaseManagerAsyncClient, AnotherProcess]]:
    """The executor's retrying client, answered by the database manager's
    own app served as another process would serve it, and the statuses of
    its answers."""
    monkeypatch.setattr(service_module, "instrument_fastapi", lambda *_a, **_k: None)
    monkeypatch.setattr(service_module, "api_comm_retry", 3)
    monkeypatch.setattr(service_module, "api_comm_max_wait", 0)
    transport = AnotherProcess(DatabaseManager().build_fastapi_app())
    client = get_service_client(DatabaseManagerAsyncClient, request_retry=True)
    inner = cast(Any, client)
    inner._async_clients[asyncio.get_running_loop()] = httpx.AsyncClient(
        transport=transport, base_url=inner.base_url, headers=internal_auth_headers()
    )
    try:
        yield client, transport
    finally:
        await inner.aclose()


async def test_a_charge_after_a_removal_is_refused_and_its_refund_still_lands(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A team-org member's run: once they are removed, its next charge is
    refused with nothing debited, and a refund of what it was charged before
    still lands."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    await OrgBalance.prisma().upsert(
        where={"orgId": org_id},
        data={
            "create": {"orgId": org_id, "balance": 1000},
            "update": {"balance": 1000},
        },
    )
    try:
        await prisma.orgmember.update(
            where={"orgId_userId": {"orgId": org_id, "userId": member.user_id}},
            data={"status": OrgMemberStatus.SUSPENDED},
        )
        async with _database_manager(monkeypatch) as (client, transport):
            with pytest.raises(ScopedWriteRefused):
                with acting_for(member.user_id, org_id, team_id, "execute"):
                    await client.spend_org_credits(
                        org_id=org_id,
                        user_id=member.user_id,
                        cost=100,
                        metadata=SPEND,
                        team_id=team_id,
                    )
            refunded = await client.spend_org_credits(
                org_id=org_id,
                user_id=member.user_id,
                cost=-50,
                metadata=SPEND,
                team_id=team_id,
            )

        ledger = await OrgCreditTransaction.prisma().find_many(where={"orgId": org_id})
        assert {
            "refused then refunded": transport.statuses,
            "balance": await get_org_credits(org_id),
            "returned": refunded,
            "ledger": [row.amount for row in ledger],
        } == {
            "refused then refunded": [403, 200],
            "balance": 1050,
            "returned": 1050,
            "ledger": [50],
        }
    finally:
        await OrgCreditTransaction.prisma().delete_many(where={"orgId": org_id})
        await OrgBalance.prisma().delete_many(where={"orgId": org_id})


async def test_a_spend_whose_top_up_charges_a_card_slowly_is_debited_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A personal org's owner, in another workspace of it, so the charge's
    check takes the scope's locks in a bounded transaction. The spend leaves
    the balance under the owner's top-up threshold, and the card charge that
    tops it up answers after the bound: the debit is made once, the call
    answers at once with its balance, and the top-up runs after the check."""
    monkeypatch.setattr(tenancy, "TRANSACTION_TIMEOUT", BOUND)
    me = await accounts.personal()
    workspace = await accounts.team(me.org_id, me)
    await prisma.user.update(
        where={"id": me.user_id},
        data={
            "topUpConfig": SafeJson(
                AutoTopUpConfig(threshold=500, amount=1000).model_dump()
            )
        },
    )
    await prisma.userbalance.upsert(
        where={"userId": me.user_id},
        data={
            "create": {"userId": me.user_id, "balance": 1000},
            "update": {"balance": 1000},
        },
    )
    topped_up: list[int] = []

    async def card_charged_slowly(_self: UserCredit, *, amount: int, **_: Any) -> None:
        await asyncio.sleep(CARD_ANSWERS_AFTER_SECONDS)
        topped_up.append(amount)

    monkeypatch.setattr(UserCredit, "_top_up_credits", card_charged_slowly)
    try:
        async with _database_manager(monkeypatch) as (client, transport):
            with acting_for(me.user_id, me.org_id, workspace, "execute"):
                returned = await client.spend_org_credits(
                    org_id=me.org_id,
                    user_id=me.user_id,
                    cost=600,
                    metadata=SPEND,
                    team_id=workspace,
                )

        usage = await CreditTransaction.prisma().find_many(
            where={"userId": me.user_id, "type": CreditTransactionType.USAGE}
        )
        assert {
            "returned": returned,
            "answers": transport.statuses,
            "usage": [row.amount for row in usage],
            "topped up": topped_up,
        } == {
            "returned": 400,
            "answers": [200],
            "usage": [-600],
            "topped up": [1000],
        }
    finally:
        await CreditTransaction.prisma().delete_many(where={"userId": me.user_id})
        await prisma.userbalance.delete_many(where={"userId": me.user_id})
