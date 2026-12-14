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
it again. A spend whose write outlives the check's bound is debited once all
the same: the debit has committed, so ending the check failing after it is
logged, not answered.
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
from prometheus_client import REGISTRY

from backend.api.request_path.conftest import Accounts
from backend.data import credit, tenancy
from backend.data.acting_for import acting_for
from backend.data.checked_calls import in_a_checked_call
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
# The check's transaction bound, shortened so a write can outlive it here. What
# runs before the write in it, the scope's lock and a membership read, takes a
# small fraction of it even on a slow runner.
SHORT_BOUND = timedelta(seconds=5)
# How long the engine may take to end that transaction once it is past its
# bound, before the test gives up: twelve times the bound.
CHECK_ENDS_WITHIN = SHORT_BOUND * 12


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
async def database_manager(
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
        async with database_manager(monkeypatch) as (client, transport):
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


async def test_a_spend_charges_the_card_for_its_top_up_after_its_check(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A personal org's owner, in another workspace of it, so the charge's
    check takes the scope's locks in a bounded transaction. The spend leaves
    the balance under the owner's top-up threshold: the debit is made once,
    in one call, and the card is charged for the top-up after the check has
    let go, before the call answers.

    The fake card charge records whether it ran inside the check, rather than
    taking longer than the check's bound, so the test doesn't depend on how
    fast the runner is. Inside the check, a slow card charge would outlast the
    bound and fail a debit already made, and the client would debit again."""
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
    card_charges: list[dict[str, Any]] = []

    async def card_charged(_self: UserCredit, *, amount: int, **_: Any) -> None:
        card_charges.append({"amount": amount, "inside the check": in_a_checked_call()})

    monkeypatch.setattr(UserCredit, "_top_up_credits", card_charged)
    try:
        async with database_manager(monkeypatch) as (client, transport):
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
            "card charges": card_charges,
        } == {
            "returned": 400,
            "answers": [200],
            "usage": [-600],
            "card charges": [{"amount": 1000, "inside the check": False}],
        }
    finally:
        await CreditTransaction.prisma().delete_many(where={"userId": me.user_id})
        await prisma.userbalance.delete_many(where={"userId": me.user_id})


async def test_a_spend_that_outlives_its_checks_bound_is_debited_once(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """A personal org's owner, in another workspace of it, so the spend's
    check holds the scope's locks in a bounded transaction. The debit commits,
    on its own connection, then the write runs on until the engine has ended
    the check's transaction for outliving its bound, so ending the check
    fails. The call answers with the balance all the same and isn't sent
    again: the owner is debited once, and the overrun is counted. Answered as
    an error, the call would be sent again and the balance, enough for two,
    debited twice."""
    monkeypatch.setattr(tenancy, "TRANSACTION_TIMEOUT", SHORT_BOUND)
    me = await accounts.personal()
    workspace = await accounts.team(me.org_id, me)
    await prisma.userbalance.upsert(
        where={"userId": me.user_id},
        data={
            "create": {"userId": me.user_id, "balance": 1200},
            "update": {"balance": 1200},
        },
    )
    debit = UserCredit._add_transaction

    async def debit_then_outlive_the_bound(
        self: UserCredit, *args: Any, **kwargs: Any
    ) -> tuple[int, str]:
        check = await the_checks_transaction()
        debited = await debit(self, *args, **kwargs)
        await until_it_has_ended(check)
        return debited

    monkeypatch.setattr(UserCredit, "_add_transaction", debit_then_outlive_the_bound)
    overran_before = overruns("spend_org_credits")
    try:
        async with database_manager(monkeypatch) as (client, transport):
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
            "overran": overruns("spend_org_credits") - overran_before,
        } == {"returned": 600, "answers": [200], "usage": [-600], "overran": 1}
    finally:
        await CreditTransaction.prisma().delete_many(where={"userId": me.user_id})
        await prisma.userbalance.delete_many(where={"userId": me.user_id})


async def the_checks_transaction() -> dict[str, Any]:
    """The backend that runs the check's transaction, the write's barrier's,
    and when that transaction started: read on the transaction itself."""
    active = tenancy._active_live_request_transaction.get()
    assert active is not None, "the spend's check holds no transaction"
    (check,) = await active.tx.query_raw(
        "SELECT pid, xact_start::text AS started FROM pg_stat_activity "
        "WHERE pid = pg_backend_pid()"
    )
    return check


async def until_it_has_ended(check: dict[str, Any]) -> None:
    """Return once the check's transaction has ended: its backend runs no
    transaction, or another one. The engine ends it once it is past its
    bound; one that outlasts ``CHECK_ENDS_WITHIN`` fails the test."""
    try:
        async with asyncio.timeout(CHECK_ENDS_WITHIN.total_seconds()):
            while True:
                now = await prisma.query_raw(
                    "SELECT xact_start::text AS started FROM pg_stat_activity "
                    "WHERE pid = $1",
                    check["pid"],
                )
                if not now or now[0]["started"] != check["started"]:
                    return
                await asyncio.sleep(0.1)
    except TimeoutError:
        raise AssertionError(
            "The check's transaction was still open after CHECK_ENDS_WITHIN "
            f"({CHECK_ENDS_WITHIN.total_seconds():g}s): the engine never ended it"
        ) from None


def overruns(method: str) -> float:
    return (
        REGISTRY.get_sample_value(
            "autogpt_scoped_write_calls_total",
            {"method": method, "outcome": "overran"},
        )
        or 0.0
    )
