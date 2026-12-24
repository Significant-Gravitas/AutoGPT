"""An automatic top-up whose activation finds every pooled connection taken,
end to end. A spend through the real database manager's real client drops the
user's balance under their threshold, and the top-up the spend starts writes
its transaction inactive, charges the card at a fake Stripe, then makes the
transaction active (`credit_top_up_e2e_test_support`).

Activation is safe to repeat, so it is tried again while the database is out
of reach, a pool timeout after the spend's writes included, within a bound
`backend.data.credit` states. Past it an error says the activation could not be
confirmed, naming the payment and the transaction, and the card is charged once
all the same.

The order is forced: the fake holds its answer to the charge while the test
takes the pool's three connections with reads of a table it holds locked, seen
waiting in the database. Only then does it answer, so activation's first query
waits out the pool."""

import asyncio
from collections.abc import AsyncIterator
from datetime import timedelta
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest
from prisma.enums import CreditTransactionType
from prisma.models import (
    CreditTransaction,
    Organization,
    OrgMember,
    User,
    UserBalance,
)

from backend.data import db
from backend.data.credit import (
    ENABLE_TRANSACTION_ATTEMPTS,
    ENABLE_TRANSACTION_MAX_WAIT_SECONDS,
    UsageTransactionMetadata,
    UserCredit,
)
from backend.data.credit_top_up_e2e_test_support import (
    CREDIT_ERRORS,
    PORT,
    FakeStripe,
    TopUpDatabaseManager,
    TopUpDatabaseManagerClient,
)
from backend.data.db_pool_busy_e2e_test_support import (
    HELD_TABLE,
    POOL,
    POOL_WAIT_SECONDS,
)
from backend.data.user import get_or_create_user_with_status
from backend.util.json import SafeJson
from backend.util.service import get_service_client
from backend.util.service_e2e_test_support import (
    attempts,
    counted_since,
    metric,
    ready,
    until,
)

_SERVICE = "TopUpDatabaseManager"
# The spend, and the top-up it starts, its balance then under the threshold.
_COST = 100
_TOP_UP = 1000
# How long activation takes at most here, as `backend.data.credit` states it:
# every try waits out the pool, with at most its own wait between tries.
_BOUND_SECONDS = (
    ENABLE_TRANSACTION_ATTEMPTS * int(POOL_WAIT_SECONDS)
    + (ENABLE_TRANSACTION_ATTEMPTS - 1) * ENABLE_TRANSACTION_MAX_WAIT_SECONDS
)
# How long the pool is held, and the spend waited for, at most: ten times that
# bound, a cap only against a hang. The tests count activation's tries, each
# waiting out the pool once, rather than time them.
_HOLD_SECONDS = 10 * _BOUND_SECONDS


@pytest.fixture(scope="module")
async def top_ups(
    server, tmp_path_factory: pytest.TempPathFactory
) -> AsyncIterator[tuple[FakeStripe, Path]]:
    steps = tmp_path_factory.mktemp("top-up-steps")
    fake = FakeStripe()
    fake.open()
    manager = TopUpDatabaseManager(str(steps), fake.url)
    manager.start(background=True)
    try:
        await ready(PORT)
        yield fake, steps
    finally:
        manager.stop()
        fake.close()


async def test_an_activation_that_waits_out_the_pool_once_credits_the_payment(
    top_ups: tuple[FakeStripe, Path],
):
    """Activation's first query waits out the pool, after the spend's and the
    top-up's writes: it is tried again, and the credits go in. The card is
    charged once, the spend sent once, and the balance is what the spend and
    the top-up leave."""
    fake, _ = top_ups
    user_id = await _a_user()
    try:
        balance = await _ready_to_top_up(user_id)
        outcome = await _spent(fake, user_id, let_go_after_one_wait=True)
        left = await _what_is_left(fake, user_id)
    finally:
        await _delete_user(user_id)

    assert {**outcome, **left} == {
        "came to": balance - _COST,
        "sent": {"first answered": 1},
        "pool waits it ran out": 1,
        "charges": 1,
        "top-up": "active, keyed by its payment",
        "balance": balance - _COST + _TOP_UP,
    }


async def test_an_activation_that_never_gets_a_connection_stops_within_its_bound(
    top_ups: tuple[FakeStripe, Path],
):
    """Every try of activation waits out the pool. It stops after the tries
    it states, one wait of the pool each (the pool is let go should it try
    once more), the spend is still answered from its one send, and the card
    was charged once. The error logged says the activation could not be
    confirmed, as a try whose connection was lost may have made it all the
    same, and names the payment and the transaction, for whoever settles
    them; read once the pool is free, the top-up is indeed inactive."""
    fake, steps = top_ups
    user_id = await _a_user()
    try:
        balance = await _ready_to_top_up(user_id)
        outcome = await _spent(fake, user_id, let_go_after_one_wait=False)
        left = await _what_is_left(fake, user_id)
        errors = _errors_naming(steps, user_id)
        payment = fake.payments(_customer(user_id))
    finally:
        await _delete_user(user_id)

    unconfirmed = (
        f"Payment {payment[0] if payment else None} went through, but the "
        f"activation of credit transaction {_auto_top_up_key(user_id)} of user "
        f"{user_id} could not be confirmed"
    )
    assert {**outcome, **left, "errors": [unconfirmed in e for e in errors]} == {
        "came to": balance - _COST,
        "sent": {"first answered": 1},
        "pool waits it ran out": ENABLE_TRANSACTION_ATTEMPTS,
        "charges": 1,
        "top-up": "inactive, keyed as the top-up",
        "balance": balance - _COST,
        "errors": [True],
    }


async def _spent(
    fake: FakeStripe, user_id: str, *, let_go_after_one_wait: bool
) -> dict[str, Any]:
    """Spend for *user_id* through the database manager, the pool held from
    the moment the fake has the top-up's charge: let go once activation has
    waited it out once, or held until the spend ends, or activation waits it
    out once more than it may try. What the spend came to, how it was sent,
    and the pool waits it ran out: one for each try of activation's that
    found no connection."""
    counted = attempts(_SERVICE, "spend_credits")
    timed_out = await _pool_timeouts()
    client = get_service_client(TopUpDatabaseManagerClient, request_retry=True)
    metadata = UsageTransactionMetadata(
        graph_exec_id=f"run-{user_id}", graph_id="graph-1", reason="A spend"
    )
    tasks: list[asyncio.Task[Any]] = []
    try:
        spend = asyncio.create_task(client.spend_credits(user_id, _COST, metadata))
        tasks.append(spend)

        async def charged() -> bool:
            return fake.charged(_customer(user_id)) > 0

        await until(charged, "the top-up's charge at Stripe")
        async with db.transaction(timeout=timedelta(seconds=_HOLD_SECONDS + 60)) as tx:
            await db.execute_raw_with_schema(
                f'LOCK TABLE {{schema_prefix}}"{HELD_TABLE}" IN ACCESS EXCLUSIVE MODE',
                client=tx,
            )
            tasks += [asyncio.create_task(client.held_read()) for _ in range(POOL)]
            await until(_waiting(POOL), "reads holding all of the pool")
            fake.answer(_customer(user_id))
            await until(
                (
                    _waited_out_once(timed_out)
                    if let_go_after_one_wait
                    else _ended_or_tried_past_its_tries(spend, timed_out)
                ),
                "activation past the pool's wait",
                _HOLD_SECONDS,
            )
        done, _ = await asyncio.wait({spend}, timeout=_HOLD_SECONDS)
        assert done, "the spend never ended"
        error = spend.exception()
        return {
            "came to": spend.result() if error is None else f"raised {error!r}",
            "sent": counted_since(counted, attempts(_SERVICE, "spend_credits")),
            "pool waits it ran out": await _pool_timeouts() - timed_out,
        }
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await cast(Any, client).aclose()


def _waited_out_once(timed_out: float):
    async def check() -> bool:
        return await _pool_timeouts() > timed_out

    return check


def _ended_or_tried_past_its_tries(task: asyncio.Task[Any], timed_out: float):
    """A check, for `until`, that *task* ended, or that activation waited out
    the pool more times than it may try, the test's cue to let it go."""

    async def check() -> bool:
        if task.done():
            return True
        return await _pool_timeouts() - timed_out > ENABLE_TRANSACTION_ATTEMPTS

    return check


def _waiting(count: int):
    """A check, for `until`, that *count* queries of the held table wait on
    the test's lock in the database: each holds a pooled connection."""

    async def check() -> bool:
        rows = await db.query_raw_with_schema(
            "SELECT count(*)::int AS waiting FROM pg_stat_activity "
            "WHERE datname = current_database() AND wait_event_type = 'Lock' "
            "AND query LIKE $1",
            f'%"{HELD_TABLE}"%',
        )
        return rows[0]["waiting"] == count

    return check


async def _pool_timeouts() -> float:
    return await metric(PORT, "autogpt_db_pool_timeouts_total")


async def _what_is_left(fake: FakeStripe, user_id: str) -> dict[str, Any]:
    """The charges *user_id*'s card had, their top-up, and their balance."""
    top_up = await CreditTransaction.prisma().find_first(
        where={"userId": user_id, "type": CreditTransactionType.TOP_UP}
    )
    payments = fake.payments(_customer(user_id))
    if top_up is None:
        state = "missing"
    elif top_up.isActive and top_up.transactionKey in payments:
        state = "active, keyed by its payment"
    elif not top_up.isActive and top_up.transactionKey == _auto_top_up_key(user_id):
        state = "inactive, keyed as the top-up"
    else:
        state = f"active: {top_up.isActive}, keyed {top_up.transactionKey}"
    return {
        "charges": len(payments),
        "top-up": state,
        "balance": await UserCredit().get_credits(user_id),
    }


def _errors_naming(steps: Path, user_id: str) -> list[str]:
    """The errors the database manager logged about *user_id*'s credits."""
    log = steps / CREDIT_ERRORS
    lines = log.read_text().splitlines() if log.exists() else []
    return [line for line in lines if user_id in line]


async def _a_user() -> str:
    user_id = str(uuid4())
    await get_or_create_user_with_status(
        {
            "sub": user_id,
            "email": f"top-up-pool-{user_id}@example.com",
            "user_metadata": {"name": "Top-up pool"},
        }
    )
    return user_id


async def _ready_to_top_up(user_id: str) -> int:
    """Give *user_id* credits, a card at Stripe, and an automatic top-up of
    `_TOP_UP` that a spend of `_COST` starts; their balance."""
    credits = UserCredit()
    await credits._add_transaction(
        user_id=user_id,
        amount=10 * _TOP_UP,
        transaction_type=CreditTransactionType.GRANT,
        metadata=SafeJson({"reason": "Credits to spend"}),
    )
    balance = await credits.get_credits(user_id)
    await User.prisma().update(
        where={"id": user_id},
        data={
            "stripeCustomerId": _customer(user_id),
            "topUpConfig": SafeJson({"threshold": balance, "amount": _TOP_UP}),
        },
    )
    return balance


def _customer(user_id: str) -> str:
    return f"cus_{user_id}"


def _auto_top_up_key(user_id: str) -> str:
    return f"AUTO-TOP-UP-{user_id}-run-{user_id}"


async def _delete_user(user_id: str) -> None:
    """The user, with their credit transactions, balance and organizations."""
    orgs = [
        member.orgId
        for member in await OrgMember.prisma().find_many(where={"userId": user_id})
    ]
    await CreditTransaction.prisma().delete_many(where={"userId": user_id})
    await UserBalance.prisma().delete_many(where={"userId": user_id})
    await User.prisma().delete_many(where={"id": user_id})
    await Organization.prisma().delete_many(where={"id": {"in": orgs}})
