"""What an automatic top-up during a workflow run may charge, end to end.

A run's spend that leaves the balance under the threshold tops the wallet up.
These tests charge runs' steps from executor processes, through two database
managers that share one database and Redis, while the person uses the billing
page over HTTP. They read what the card paid from Stripe's own ledger
(`FakeStripe`), what the person has from the API, and what was written from the
database. They say nothing of how the platform keeps to this:

- a balance that falls under the threshold once is topped up once: by two runs
  together, by a run while the settings are being saved, after a lost answer,
  after the server charging the card died;
- whatever the card paid is credited, once;
- the platform still charges when it should: when an earlier charge took
  nothing, and when the balance runs down again;
- a team organization's wallet, which has no card, charges nobody."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from prisma.enums import CreditTransactionType
from prisma.models import (
    CreditTransaction,
    OrgAccessGrant,
    Organization,
    OrgBalance,
    OrgCreditTransaction,
    OrgMember,
    User,
    UserBalance,
)

from backend.api.features.billing.credits.auto_top_up_charges_e2e_test_support import (
    ApiWorker,
    Person,
)
from backend.api.features.billing.credits.auto_top_up_in_runs_e2e_test_support import (
    DatabaseManagerServer,
    Executor,
    Run,
    stopped_after_a_debit,
)
from backend.api.features.billing.credits.fake_stripe_test_support import (
    HANG_SECONDS,
    FakeStripe,
)
from backend.api.features.orgs.db import create_org
from backend.data import db
from backend.data.credit import AutoTopUpConfig, set_auto_top_up

REFILL = 1000
SETTINGS = {"amount": REFILL, "threshold": REFILL}
# How long a save may take here: a test may hold its charge on a slow machine,
# and the 25 s it has in production is for auto_top_up_time_test.
PATIENT = {"AUTO_TOP_UP_SAVE_SECONDS": str(HANG_SECONDS)}
# For what waits behind a held charge to wrongly get past it. Nothing tells a
# test that it is waiting as it should, so this is used up when all is well. On
# a machine too slow for it a test may miss a bug; it can't fail for it, as
# what it then checks is true whether the other got as far as waiting or not.
AS_FAR_AS_IT_GETS_SECONDS = 4.0


@pytest.fixture(scope="module")
async def stripe() -> AsyncIterator[FakeStripe]:
    fake = FakeStripe()
    fake.open()
    yield fake
    fake.close()


@pytest.fixture(scope="module")
def logs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("servers")


@pytest.fixture(scope="module")
async def api(stripe: FakeStripe, logs: Path) -> AsyncIterator[ApiWorker]:
    worker = ApiWorker(stripe, logs / "api.log", PATIENT)
    try:
        await worker.ready()
        yield worker
    finally:
        worker.stop()


@pytest.fixture(scope="module")
async def executors(stripe: FakeStripe, logs: Path) -> AsyncIterator[list[Executor]]:
    """Two, each with a database manager of its own."""
    servers = [DatabaseManagerServer(stripe, logs / f"db{n}.log") for n in range(2)]
    started = [Executor(s, logs / f"exec{n}.log") for n, s in enumerate(servers)]
    try:
        await asyncio.gather(*(process.ready() for process in [*servers, *started]))
        yield started
    finally:
        for process in [*started, *servers]:
            process.stop()


@pytest.fixture
async def person(stripe: FakeStripe, api: ApiWorker) -> AsyncIterator[Person]:
    async with _signed_up(stripe, api) as someone:
        yield someone


@asynccontextmanager
async def _signed_up(stripe: FakeStripe, api: ApiWorker) -> AsyncIterator[Person]:
    """Someone with a card and automatic top-up on, exactly at the threshold:
    the next thing they spend on takes them under it."""
    connected_here = not db.is_connected()
    if connected_here:
        await db.connect()
    someone = Person(stripe)
    try:
        await someone.sign_in()
        signed_up = await someone.call(api, "POST", "/api/auth/user")
        assert signed_up.status_code == 200, signed_up.text
        await _has(someone, REFILL)
        assert await _save_settings(someone, api) == 200
        yield someone
    finally:
        mine = {"userId": someone.id}
        await CreditTransaction.prisma().delete_many(where=mine)
        await UserBalance.prisma().delete_many(where=mine)
        await OrgCreditTransaction.prisma().delete_many(
            where={"initiatedByUserId": someone.id}
        )
        await OrgMember.prisma().delete_many(where=mine)
        await Organization.prisma().delete_many(where={"bootstrapUserId": someone.id})
        await User.prisma().delete_many(where={"id": someone.id})
        await someone.sign_out()
        if connected_here:
            await db.disconnect()


@pytest.mark.parametrize("own_org", [False, True], ids=["personal", "personal org"])
async def test_two_runs_that_cross_the_threshold_together_charge_the_card_once(
    stripe: FakeStripe,
    api: ApiWorker,
    executors: list[Executor],
    person: Person,
    own_org: bool,
):
    """The second spends once the first has asked for its charge, and before
    any money is taken."""
    org = await _personal_org(person) if own_org else None
    stripe.charge_late(person.id)
    first = _spend(executors[0], Run(person, org, own=own_org))
    await stripe.until_asked(person.id)

    second = _spend(executors[1], Run(person, org, own=own_org))
    await _until_one_goes_on(
        [second], unless=lambda: stripe.charges_asked(person.id) > 1
    )
    stripe.stop_charging_late(person.id)
    spent = await first + await second

    await _paid_and_credited(stripe, api, person, [REFILL], REFILL - spent)


async def test_two_runs_that_look_at_earlier_payments_together_charge_once(
    stripe: FakeStripe, api: ApiWorker, executors: list[Executor], person: Person
):
    """An earlier charge failed at Stripe, so a run first asks what the card has
    paid. Two ask at the same moment, and hear at the same moment: nothing."""
    stripe.refuse_the_next(person.id, 500, "api_error")
    spent = await _spend(executors[0], Run(person))
    await _some_minutes_pass(person)
    stripe.stall_lists(person.id)
    first, second = [_spend(executor, Run(person)) for executor in executors]
    await _until_one_goes_on(
        [first, second], unless=lambda: stripe.lists_asked(person.id) > 1
    )
    stripe.stop_stalling(person.id)
    spent += await first + await second

    await _paid_and_credited(stripe, api, person, [REFILL], REFILL - spent)


async def test_two_runs_that_leave_a_debt_one_refill_does_not_cover_charge_once(
    stripe: FakeStripe, api: ApiWorker, executors: list[Executor], person: Person
):
    """More was taken off while the first charge was out (a refund, or a step
    that cost more than was held for it). What each run spends next may top the
    wallet up again; the spends the refill already answered don't."""
    stripe.charge_late(person.id)
    first = _spend(executors[0], Run(person))
    await stripe.until_asked(person.id)
    second = _spend(executors[1], Run(person))
    await _until_debited(person, spends=2)
    await _as_far_as_it_gets(stripe, person, second)
    await _has(person, -300)
    stripe.stop_charging_late(person.id)
    await asyncio.gather(first, second)

    await _paid_and_credited(stripe, api, person, [REFILL], -300)


async def test_a_refill_credited_right_after_a_debit_answers_it(
    stripe: FakeStripe, api: ApiWorker, executors: list[Executor], person: Person
):
    """The second run is debited, and the first run's refill is credited before
    the second looks at whether to top up. One refill doesn't clear the debt,
    so the balance alone doesn't show that the card has just paid."""
    stripe.charge_late(person.id)
    first = _spend(executors[0], Run(person))
    await stripe.until_asked(person.id)
    async with stopped_after_a_debit(person):
        second = _spend(executors[1], Run(person))
        await _until_debited(person, spends=2)
        await _has(person, -300)
        stripe.stop_charging_late(person.id)
        await first
    await second

    await _paid_and_credited(stripe, api, person, [REFILL], -300)


async def test_a_refill_credited_before_a_debit_does_not_answer_it(
    stripe: FakeStripe, api: ApiWorker, executors: list[Executor], person: Person
):
    """The first run's refill leaves the balance under the threshold. What the
    second run spends after it calls for a refill of its own."""
    await set_auto_top_up(
        person.id, AutoTopUpConfig(amount=REFILL, threshold=5 * REFILL)
    )
    spent = await _spend(executors[0], Run(person))
    assert await _credited(person) == [REFILL]

    spent += await _spend(executors[1], Run(person))

    await _paid_and_credited(stripe, api, person, [REFILL] * 2, REFILL - spent)


async def test_a_run_whose_card_was_declined_tries_it_once(
    stripe: FakeStripe, api: ApiWorker, executors: list[Executor], person: Person
):
    """Whichever server its next steps are charged on. Another run may try."""
    run = Run(person)
    stripe.decline_the_next(person.id)
    spent = await _spend(executors[0], run)
    spent += await _spend(executors[0], run)
    spent += await _spend(executors[1], run)
    assert (stripe.charges_asked(person.id), stripe.paid(person.id)) == (1, [])

    spent += await _spend(executors[1], Run(person))

    await _paid_and_credited(stripe, api, person, [REFILL], REFILL - spent)


async def test_a_run_and_a_save_of_the_settings_together_charge_the_card_once(
    stripe: FakeStripe, api: ApiWorker, executors: list[Executor], person: Person
):
    """The person presses Save while a run's top-up is being charged."""
    stripe.charge_late(person.id)
    run = _spend(executors[0], Run(person))
    await stripe.until_asked(person.id)

    save = asyncio.create_task(_save_settings(person, api))
    await _as_far_as_it_gets(stripe, person, save)
    stripe.stop_charging_late(person.id)
    spent = await run

    # 503 for one that waited as long as it may, before anything was charged.
    assert await save in (200, 503)
    await _paid_and_credited(stripe, api, person, [REFILL], REFILL - spent)


async def test_a_run_that_spends_during_a_save_adds_no_charge(
    stripe: FakeStripe, api: ApiWorker, executors: list[Executor], person: Person
):
    await _has(person, REFILL - 1)
    stripe.charge_late(person.id)
    save = asyncio.create_task(_save_settings(person, api))
    await stripe.until_asked(person.id)

    run = _spend(executors[0], Run(person))
    await _until_one_goes_on([run], unless=lambda: stripe.charges_asked(person.id) > 1)
    stripe.stop_charging_late(person.id)

    # A save that ran out of time for its answer is pressed again, and finds
    # the payment.
    if await save != 200:
        await _save_until_accepted(person, api)
    await _paid_and_credited(stripe, api, person, [REFILL], REFILL - 1 - await run)


async def test_a_run_that_waited_for_auto_top_up_to_be_turned_off_charges_nothing(
    stripe: FakeStripe, api: ApiWorker, executors: list[Executor], person: Person
):
    """The first run's charge is declined. The person turned automatic top-up
    off meanwhile, so the second run, which spent before that, leaves the card
    alone."""
    stripe.charge_late(person.id)
    first = _spend(executors[0], Run(person))
    await stripe.until_asked(person.id)
    second = _spend(executors[1], Run(person))
    await _until_debited(person, spends=2)
    await _as_far_as_it_gets(stripe, person, second)
    await _turned_off(person)
    stripe.decline_the_next(person.id)
    stripe.stop_charging_late(person.id)
    spent = await first + await second

    await _paid_and_credited(stripe, api, person, [], REFILL - spent)


async def test_a_payment_whose_answer_was_lost_is_credited_not_taken_again(
    stripe: FakeStripe, api: ApiWorker, executors: list[Executor], person: Person
):
    """The card paid, and the platform never heard so."""
    stripe.lose_answers(person.id)
    spent = await _spend(executors[0], Run(person))
    stripe.stop_losing_answers(person.id)

    spent += await _spend(executors[1], Run(person))

    await _paid_and_credited(stripe, api, person, [REFILL], REFILL - spent)


async def test_a_refusal_that_follows_a_lost_answer_is_not_taken_for_no_charge(
    stripe: FakeStripe, api: ApiWorker, executors: list[Executor], person: Person
):
    """The card paid, and whatever is sent again is turned away: too many
    requests."""
    stripe.lose_answers(person.id)
    stripe.refuse_repeats(person.id)
    spent = await _spend(executors[0], Run(person))
    stripe.stop_losing_answers(person.id)

    spent += await _spend(executors[1], Run(person))

    await _paid_and_credited(stripe, api, person, [REFILL], REFILL - spent)


async def test_a_charge_stripe_still_works_on_is_not_joined_by_another(
    stripe: FakeStripe, api: ApiWorker, executors: list[Executor], person: Person
):
    """Two people whose first run loses its connection to Stripe, which is
    still working on the charge: no money is taken yet. One card pays after
    all, once another run has spent. The other never does, and minutes later a
    run tops that wallet up."""
    async with _signed_up(stripe, api) as unpaid:
        both = {person: executors[0], unpaid: executors[1]}
        spent = dict.fromkeys(both, 0)

        async def each_spends() -> None:
            costs = [_spend(executor, Run(who)) for who, executor in both.items()]
            for who, cost in zip(both, await asyncio.gather(*costs)):
                spent[who] += cost

        for who in both:
            stripe.charge_late(who.id)
            stripe.hang_up_on_the_next(who.id)
        await each_spends()
        await each_spends()
        assert (stripe.paid(person.id), stripe.paid(unpaid.id)) == ([], [])

        stripe.stop_charging_late(person.id)
        await stripe.until_paid(person.id, 1)
        stripe.drop_late_charges(unpaid.id)
        await _some_minutes_pass(unpaid)
        await each_spends()

        for who in both:
            await _paid_and_credited(stripe, api, who, [REFILL], REFILL - spent[who])


async def test_a_payment_whose_server_died_is_credited_not_taken_again(
    stripe: FakeStripe,
    api: ApiWorker,
    executors: list[Executor],
    person: Person,
    tmp_path: Path,
):
    """The database manager is killed between the card paying and Stripe's
    answer. The runs after it go on spending."""
    server = DatabaseManagerServer(stripe, tmp_path / "db.log", lock_seconds=3)
    executor = Executor(server, tmp_path / "exec.log")
    try:
        await asyncio.gather(server.ready(), executor.ready())
        stripe.hold_charges(person.id)
        lost = _spend(executor, Run(person))
        await stripe.until_paid(person.id, 1)
        server.kill()
        executor.kill()
        with pytest.raises(RuntimeError):
            await lost
    finally:
        executor.stop()
        server.stop()
        stripe.release_charges(person.id)

    async with asyncio.timeout(HANG_SECONDS):
        while not await _credited(person):
            await _spend(executors[0], Run(person))

    steps = await CreditTransaction.prisma().find_many(
        where={"userId": person.id, "type": CreditTransactionType.USAGE}
    )
    spent = -sum(step.amount for step in steps)
    await _paid_and_credited(stripe, api, person, [REFILL], REFILL - spent)


@pytest.mark.parametrize("why", ["declined", "refused"])
async def test_a_charge_that_took_nothing_does_not_hold_up_the_next_run(
    stripe: FakeStripe,
    api: ApiWorker,
    executors: list[Executor],
    person: Person,
    why: str,
):
    """The card was declined, or Stripe turned the charge away before trying
    it: too many requests."""
    if why == "declined":
        stripe.decline_the_next(person.id)
    else:
        stripe.refuse_the_next(person.id, 429, "invalid_request_error")
    spent = await _spend(executors[0], Run(person))
    assert stripe.paid(person.id) == []

    spent += await _spend(executors[1], Run(person))

    await _paid_and_credited(stripe, api, person, [REFILL], REFILL - spent)


async def test_a_run_that_runs_the_balance_down_again_tops_it_up_again(
    stripe: FakeStripe, api: ApiWorker, executors: list[Executor], person: Person
):
    run = Run(person)
    await _spend(executors[0], run)
    await _has(person, REFILL)

    spent = await _spend(executors[1], run)

    await _paid_and_credited(stripe, api, person, [REFILL] * 2, -spent)


async def test_runs_billed_to_a_team_organization_charge_nobodys_card(
    stripe: FakeStripe, api: ApiWorker, executors: list[Executor], person: Person
):
    """Its owner has automatic top-up on for their own wallet, which these runs
    leave alone. The organization pays from its balance."""
    await OrgAccessGrant.prisma().create(
        data={"userId": person.id, "grantedByUserId": person.id}
    )
    team_org = await create_org("Acme", f"acme-{uuid4().hex[:8]}", person.id)
    await OrgBalance.prisma().update(
        where={"orgId": team_org.id}, data={"balance": REFILL}
    )

    first, second = [_spend(e, Run(person, team_org.id)) for e in executors]
    spent = await first + await second

    left = await OrgBalance.prisma().find_unique_or_raise(where={"orgId": team_org.id})
    assert (spent > 0, left.balance) == (True, REFILL - spent)
    await _paid_and_credited(stripe, api, person, [], REFILL)


def _spend(executor: Executor, run: Run) -> asyncio.Task[int]:
    """*run* pays for its next step. Its cost, once the run may go on."""
    return asyncio.create_task(executor.step(run, within=HANG_SECONDS))


async def _until_one_goes_on(
    spends: list[asyncio.Task[int]], unless: Callable[[], bool]
) -> None:
    """Until one of *spends* has given up its top-up, as one does that finds
    another under way for longer than it may wait, or until *unless*: the sign
    at Stripe that it wrongly didn't wait."""
    async with asyncio.timeout(HANG_SECONDS):
        while not any(spend.done() for spend in spends) and not unless():
            await asyncio.sleep(0.05)


async def _until_debited(person: Person, spends: int) -> None:
    async with asyncio.timeout(HANG_SECONDS):
        while (
            await CreditTransaction.prisma().count(
                where={"userId": person.id, "type": CreditTransactionType.USAGE}
            )
            < spends
        ):
            await asyncio.sleep(0.05)


async def _as_far_as_it_gets(
    stripe: FakeStripe, person: Person, waiting: asyncio.Task[int]
) -> None:
    """Until *waiting* ended or asked for a second charge, or for long enough
    that it would have (`AS_FAR_AS_IT_GETS_SECONDS`)."""
    until = asyncio.get_running_loop().time() + AS_FAR_AS_IT_GETS_SECONDS
    while (
        asyncio.get_running_loop().time() < until
        and not waiting.done()
        and stripe.charges_asked(person.id) < 2
    ):
        await asyncio.sleep(0.05)


async def _save_until_accepted(person: Person, api: ApiWorker) -> None:
    async with asyncio.timeout(HANG_SECONDS):
        while await _save_settings(person, api) != 200:
            await asyncio.sleep(0.5)


async def _save_settings(person: Person, api: ApiWorker) -> int:
    """Press Save on the billing page, and what it answered."""
    saved = await person.call(
        api,
        "POST",
        "/api/credits/auto-top-up",
        SETTINGS,
        headers={"Idempotency-Key": str(uuid4())},
    )
    return saved.status_code


async def _turned_off(person: Person) -> None:
    """As closing the account does, without waiting for a charge."""
    await set_auto_top_up(person.id, AutoTopUpConfig(amount=0, threshold=0))


async def _personal_org(person: Person) -> str:
    own = await Organization.prisma().find_first_or_raise(
        where={"bootstrapUserId": person.id, "isPersonal": True}
    )
    return own.id


async def _has(person: Person, balance: int) -> None:
    """The person's balance, set as their spending left it."""
    await UserBalance.prisma().upsert(
        where={"userId": person.id},
        data={
            "create": {"userId": person.id, "balance": balance},
            "update": {"balance": balance},
        },
    )


async def _some_minutes_pass(person: Person) -> None:
    """As their ledger shows it."""
    await CreditTransaction.prisma().update_many(
        where={"userId": person.id, "isActive": False},
        data={"createdAt": datetime.now(UTC) - timedelta(minutes=5)},
    )


async def _credited(person: Person) -> list[int]:
    rows = await CreditTransaction.prisma().find_many(
        where={
            "userId": person.id,
            "type": CreditTransactionType.TOP_UP,
            "isActive": True,
        }
    )
    return [row.amount for row in rows]


async def _paid_and_credited(
    stripe: FakeStripe,
    api: ApiWorker,
    person: Person,
    refills: list[int],
    left: int,
) -> None:
    """The card paid *refills*, each is credited, and the balance is them and
    the *left* that spending left."""
    balance = await person.call(api, "GET", "/api/credits")
    assert {
        "the card paid": [c.cents for c in stripe.paid(person.id)],
        "top-ups credited": await _credited(person),
        "balance": balance.json()["credits"],
    } == {
        "the card paid": refills,
        "top-ups credited": refills,
        "balance": left + sum(refills),
    }
