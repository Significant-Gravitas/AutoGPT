"""A spend sent twice, against Postgres, through the database manager's own
app and the retrying client its callers use.

The client sends a call again when its answer is lost. The spend's caller
mints one key for the charge, and the resend carries it (`transaction_key`):
on each ledger the debit and its row, keyed by it, are one statement, so a key
already in the ledger rolls the second debit back, and the spend answers with
the balance the first one left.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, nullcontext
from datetime import timedelta
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import CreditTransactionType
from prisma.errors import RawQueryError, UniqueViolationError
from prisma.models import CreditTransaction, OrgBalance, OrgCreditTransaction

from backend.api.request_path.conftest import Accounts
from backend.data import credit
from backend.data.acting_for import acting_for
from backend.data.checked_writes_test_support import database_manager
from backend.data.credit import UsageTransactionMetadata, UserCredit
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.data.org_credit import get_org_credits, spend_org_credits
from backend.data.scoped_writes_test import AnotherProcess

pytestmark = pytest.mark.asyncio(loop_scope="session")

SPEND = UsageTransactionMetadata(
    graph_exec_id="graph-exec-1", graph_id="graph-1", node_exec_id="node-exec-1"
)
COST = 600
# Far above anything here takes, so a wrong answer fails rather than hangs.
WAIT = timedelta(seconds=30)


class _LosesTheFirstAnswer(AnotherProcess):
    """Serves the app as another process would, but loses the answer to the
    first call of *method* on its way back: the call is made and committed,
    and the client sees the connection drop, as a lost answer looks, so it
    sends the call again."""

    def __init__(self, app, method: str) -> None:
        super().__init__(app)
        self.method = method
        self.lost: list[str] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await super().handle_async_request(request)
        if request.url.path.endswith(f"/{self.method}") and not self.lost:
            self.lost.append(self.method)
            await response.aclose()
            raise httpx.ReadError("the answer was lost", request=request)
        return response


class _Ledger:
    """One wallet a spend can debit: the user's own (``user``), or a team
    org's balance (``org``), with what reads and debits it."""

    def __init__(self, kind: str, accounts: Accounts) -> None:
        self.kind = kind
        self.accounts = accounts
        self.user_id = self.org_id = self.team_id = ""

    async def opened(self, balance: int) -> "_Ledger":
        owner = await self.accounts.personal()
        if self.kind == "user":
            self.user_id, self.org_id, self.team_id = (
                owner.user_id,
                owner.org_id,
                owner.team_id,
            )
            await prisma.userbalance.upsert(
                where={"userId": owner.user_id},
                data={
                    "create": {"userId": owner.user_id, "balance": balance},
                    "update": {"balance": balance},
                },
            )
            return self
        member = await self.accounts.personal()
        self.org_id, self.team_id = await self.accounts.team_org(owner)
        await self.accounts.join(member, self.org_id, self.team_id)
        self.user_id = member.user_id
        await OrgBalance.prisma().upsert(
            where={"orgId": self.org_id},
            data={
                "create": {"orgId": self.org_id, "balance": balance},
                "update": {"balance": balance},
            },
        )
        return self

    @property
    def method(self) -> str:
        return "spend_credits" if self.kind == "user" else "spend_org_credits"

    async def spend(
        self, client: DatabaseManagerAsyncClient, key: str, *, scoped: bool = True
    ) -> int:
        """Spend ``COST`` with *key*, as the run's pre-flight charge does: in
        the run's scope, so the database manager checks it in its call, unless
        not *scoped*."""
        scope = (
            acting_for(self.user_id, self.org_id, self.team_id, "execute")
            if scoped
            else nullcontext()
        )
        with scope:
            if self.kind == "user":
                return await client.spend_credits(
                    user_id=self.user_id,
                    cost=COST,
                    metadata=SPEND,
                    transaction_key=key,
                )
            return await client.spend_org_credits(
                org_id=self.org_id,
                user_id=self.user_id,
                cost=COST,
                metadata=SPEND,
                team_id=self.team_id,
                transaction_key=key,
            )

    async def record(self, key: str, fields: dict[str, Any]) -> None:
        """Write a row under *key* as the spend of ``COST`` with that key
        would, but for *fields*, as if an earlier send had made it."""
        if self.kind == "user":
            await CreditTransaction.prisma().create(
                data={
                    "transactionKey": key,
                    "userId": self.user_id,
                    "amount": fields.get("amount", -COST),
                    "type": fields.get("type", CreditTransactionType.USAGE),
                    "isActive": fields.get("isActive", True),
                    "runningBalance": 400,
                }
            )
            return
        await OrgCreditTransaction.prisma().create(
            data={
                "transactionKey": key,
                "orgId": self.org_id,
                "initiatedByUserId": fields.get("initiatedByUserId", self.user_id),
                "teamId": fields.get("teamId", self.team_id),
                "amount": fields.get("amount", -COST),
                "type": fields.get("type", CreditTransactionType.USAGE),
                "isActive": fields.get("isActive", True),
                "runningBalance": 400,
            }
        )

    async def balance(self) -> int:
        if self.kind == "user":
            row = await prisma.userbalance.find_unique_or_raise(
                where={"userId": self.user_id}
            )
            return row.balance
        return await get_org_credits(self.org_id)

    async def rows(self) -> list[int]:
        """The amount of each of the ledger's usage rows."""
        if self.kind == "user":
            spent = await CreditTransaction.prisma().find_many(
                where={"userId": self.user_id}
            )
        else:
            spent = await OrgCreditTransaction.prisma().find_many(
                where={"orgId": self.org_id}
            )
        return [row.amount for row in spent]

    async def clean_up(self) -> None:
        if self.kind == "user":
            await CreditTransaction.prisma().delete_many(where={"userId": self.user_id})
            await prisma.userbalance.delete_many(where={"userId": self.user_id})
            return
        await OrgCreditTransaction.prisma().delete_many(where={"orgId": self.org_id})
        await OrgBalance.prisma().delete_many(where={"orgId": self.org_id})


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


@pytest_asyncio.fixture(loop_scope="session", params=["user", "org"])
async def ledger(
    request: pytest.FixtureRequest, accounts: Accounts
) -> AsyncIterator[_Ledger]:
    made = _Ledger(request.param, accounts)
    try:
        yield made
    finally:
        await made.clean_up()


@pytest.fixture(autouse=True)
def credits_on(monkeypatch: pytest.MonkeyPatch) -> None:
    # A spend is free where credits are off.
    monkeypatch.setattr(credit.settings.config, "enable_credit", True)


@pytest.mark.parametrize("balance", [2 * COST, COST], ids=["room for two", "one"])
async def test_a_spend_whose_answer_is_lost_is_sent_again_and_debited_once(
    ledger: _Ledger, monkeypatch: pytest.MonkeyPatch, balance: int
):
    """The spend is made, and its answer is lost on the way back. The client
    sends it again with the same key: the ledger has that key, so nothing is
    debited again, and the resend answers with the balance the spend left.
    That holds whether the balance has room for the spend twice, when the
    second debit is rolled back on the key, or only once, when the balance
    refuses it."""
    await ledger.opened(balance)
    transport = _LosesTheFirstAnswer(
        DatabaseManager().build_fastapi_app(), ledger.method
    )

    async with database_manager(monkeypatch, transport) as (client, _):
        returned = await ledger.spend(client, str(uuid.uuid4()))

    assert {
        "lost": transport.lost,
        "answers": transport.statuses,
        "returned": returned,
        "balance": await ledger.balance(),
        "rows": await ledger.rows(),
    } == {
        "lost": [ledger.method],
        "answers": [200, 200],
        "returned": balance - COST,
        "balance": balance - COST,
        "rows": [-COST],
    }


async def test_two_sends_of_one_spend_at_once_debit_it_once(
    ledger: _Ledger, monkeypatch: pytest.MonkeyPatch
):
    """Two sends of one spend reach the ledger together: both wait on the
    balance's row lock, held here until both are waiting. The first debits;
    the second, under the same key, is rolled back and answers with the
    balance the first left, though the balance has room for both. They are
    sent without a scope: the ledger's statement is the same either way, and
    each check would hold a connection of a pool that has five in CI."""
    await ledger.opened(2 * COST)
    key = str(uuid.uuid4())

    async with database_manager(monkeypatch) as (client, _):
        async with _the_balance_held(ledger, waiters=2) as let_go:
            sends = asyncio.gather(
                ledger.spend(client, key, scoped=False),
                ledger.spend(client, key, scoped=False),
            )
            try:
                await let_go()
            finally:
                returned = await sends

    assert {
        "returned": returned,
        "balance": await ledger.balance(),
        "rows": await ledger.rows(),
    } == {"returned": [COST, COST], "balance": COST, "rows": [-COST]}


async def test_an_org_debit_whose_row_cant_be_written_debits_nothing(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The ledger already has this charge's row under the spend's key, so
    its row can't be written: the debit, in the same statement, rolls back
    with it, and the balance is left as it was. The spend answers with the
    balance that row recorded, as a resend of a spend made earlier does."""
    ledger = await _Ledger("org", accounts).opened(1000)
    key = str(uuid.uuid4())
    await ledger.record(key, {})
    try:
        async with database_manager(monkeypatch) as (client, _):
            returned = await ledger.spend(client, key)

        assert {
            "returned": returned,
            "balance": await ledger.balance(),
            "rows": await ledger.rows(),
        } == {"returned": 400, "balance": 1000, "rows": [-COST]}
    finally:
        await ledger.clean_up()


@pytest.mark.parametrize(
    "fields",
    [{"amount": -COST - 1}, {"type": CreditTransactionType.GRANT}, {"isActive": False}],
    ids=["another amount", "another kind", "inactive"],
)
async def test_a_key_that_names_another_charge_is_refused(
    ledger: _Ledger, monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any]
):
    """A resend must match the charge it repeats. The ledger's row under the
    spend's key is another charge, so the spend is refused, neither answered
    as already made nor debited: a key that collides never skips a charge."""
    await ledger.opened(2 * COST)
    key = str(uuid.uuid4())
    await ledger.record(key, fields)

    async with database_manager(monkeypatch) as (client, _):
        with pytest.raises(ValueError, match="already names another charge"):
            await ledger.spend(client, key)

    assert {"balance": await ledger.balance(), "rows": await ledger.rows()} == {
        "balance": 2 * COST,
        "rows": [fields.get("amount", -COST)],
    }


@pytest.mark.parametrize(
    "fields",
    [{"initiatedByUserId": "someone-else"}, {"teamId": "another-team"}],
    ids=["another member's", "another team's"],
)
async def test_a_key_that_names_another_members_or_teams_charge_is_refused(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, fields: dict[str, Any]
):
    """On the org ledger, the same charge is also the same member's in the
    same team: a row under the key that is someone else's refuses the spend,
    with nothing debited."""
    ledger = await _Ledger("org", accounts).opened(2 * COST)
    key = str(uuid.uuid4())
    await ledger.record(key, fields)
    try:
        async with database_manager(monkeypatch) as (client, _):
            with pytest.raises(ValueError, match="already names another charge"):
                await ledger.spend(client, key)

        assert await ledger.balance() == 2 * COST
    finally:
        await ledger.clean_up()


async def test_an_org_spend_with_an_empty_team_records_none(accounts: Accounts):
    """An empty team id is recorded as no team, as a spend that names none is,
    so the org's spend by team keeps one bucket for both."""
    ledger = await _Ledger("org", accounts).opened(1000)
    try:
        await spend_org_credits(
            ledger.org_id,
            ledger.user_id,
            COST,
            team_id="",
            metadata=SPEND.model_dump(),
            transaction_key=str(uuid.uuid4()),
        )

        rows = await OrgCreditTransaction.prisma().find_many(
            where={"orgId": ledger.org_id}
        )
        assert [(row.amount, row.teamId) for row in rows] == [(-COST, None)]
    finally:
        await ledger.clean_up()


@pytest.mark.parametrize(
    ("code", "message", "raised"),
    [
        (
            "23505",
            'ERROR: duplicate key value violates unique constraint "CreditTransaction_pkey"',
            UniqueViolationError,
        ),
        (
            "23514",
            'ERROR: new row violates check constraint "no duplicate key here"',
            RawQueryError,
        ),
    ],
    ids=["a key already in the ledger", "another error quoting those words"],
)
async def test_the_user_ledger_tells_a_key_already_in_it_by_its_sqlstate(
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    message: str,
    raised: type[Exception],
):
    """The spend's statement fails. Only SQLSTATE 23505 is a key already in
    the ledger, which the spend looks up; any other error is raised as it is,
    whatever its message says."""
    failure = RawQueryError(
        {
            "user_facing_error": {
                "error_code": "P2010",
                "message": f"Raw query failed. Code: `{code}`. Message: `{message}`",
                "meta": {"code": code, "message": message},
            }
        }
    )
    monkeypatch.setattr(credit, "query_raw_with_schema", AsyncMock(side_effect=failure))

    with pytest.raises(raised) as error:
        await UserCredit().spend_credits(
            "no-such-user", COST, SPEND, transaction_key=str(uuid.uuid4())
        )

    assert type(error.value) is raised


# The sessions waiting behind the one that runs this, read live: blocked by
# it, or by a session it blocks.
_WAITING_BEHIND_THIS_SESSION = """
WITH RECURSIVE behind(pid) AS (
    SELECT pid FROM pg_locks
    WHERE NOT granted AND pg_backend_pid() = ANY(pg_blocking_pids(pid))
    UNION
    SELECT waiting.pid FROM pg_locks waiting, behind
    WHERE NOT waiting.granted AND behind.pid = ANY(pg_blocking_pids(waiting.pid))
)
SELECT count(*)::int AS n FROM behind
"""


@asynccontextmanager
async def _the_balance_held(ledger: _Ledger, waiters: int):
    """Hold the ledger's balance row locked, in a transaction of its own, as a
    spend under way does. The yielded call returns once *waiters* sessions
    wait behind that lock, and lets it go: sessions the holder blocks, or one
    it blocks does, so a wait elsewhere in the database doesn't count. The
    waits are read on the holder's own connection, from `pg_locks` and
    `pg_blocking_pids`: live on every read, where `pg_stat_activity` keeps
    one snapshot for the transaction."""
    held, waiting, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    table, column, owner = (
        ("UserBalance", "userId", ledger.user_id)
        if ledger.kind == "user"
        else ("OrgBalance", "orgId", ledger.org_id)
    )

    async def hold() -> None:
        async with prisma.tx(timeout=WAIT * 3) as tx:
            await tx.query_raw(
                f'SELECT "balance" FROM "{table}" WHERE "{column}" = $1 FOR UPDATE',
                owner,
            )
            held.set()
            async with asyncio.timeout(WAIT.total_seconds()):
                while True:
                    # The first waits on this transaction, the second on the
                    # first's lock on the row.
                    (row,) = await tx.query_raw(_WAITING_BEHIND_THIS_SESSION)
                    if row["n"] >= waiters:
                        break
                    await asyncio.sleep(0.05)
            waiting.set()
            await release.wait()

    async def let_go() -> None:
        try:
            async with asyncio.timeout(2 * WAIT.total_seconds()):
                await waiting.wait()
        finally:
            release.set()

    holding = asyncio.create_task(hold())
    try:
        async with asyncio.timeout(WAIT.total_seconds()):
            await held.wait()
        yield let_go
    finally:
        release.set()
        await holding
