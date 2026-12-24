"""What saving auto top-up settings may charge, end to end.

Saving auto top-up with a balance under the threshold charges the card at
once. These tests save as people do, over HTTP to two API processes that share
one database and Redis, and read what the card paid from Stripe's own ledger
(`FakeStripe`), what the person has from the API, and what was written from the
database. They say nothing of how the platform keeps to this:

- one intent to top up is one charge: a double click, two tabs, a retry after
  a lost answer, with another card too, a retry after the server handling it
  died;
- whatever the card paid is credited, once;
- the platform still charges when it should: a decline can be tried again, and
  a balance that ran down again is topped up again;
- a team organization's wallet, which has no card, charges nobody."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import httpx
import pytest
from prisma.enums import CreditTransactionType
from prisma.models import (
    CreditTransaction,
    OrgAccessGrant,
    Organization,
    OrgMember,
    User,
    UserBalance,
)

from backend.api.features.billing.credits.auto_top_up_charges_e2e_test_support import (
    ApiWorker,
    Person,
)
from backend.api.features.billing.credits.fake_stripe_test_support import (
    HANG_SECONDS,
    FakeStripe,
)
from backend.api.features.orgs.db import create_org
from backend.data import db

REFILL = 1000
SAVE = {"amount": REFILL, "threshold": REFILL}
# How long the frontend's proxy waits for the API to answer.
PROXY_SECONDS = 30.0
# A save may take this long in the workers whose tests aren't about time, so
# one that waits for another never gives up on a slow machine.
PATIENT = {"AUTO_TOP_UP_SAVE_SECONDS": "110"}

pytestmark = pytest.mark.timeout(600)


@pytest.fixture(scope="module")
async def stripe() -> AsyncIterator[FakeStripe]:
    fake = FakeStripe()
    fake.open()
    yield fake
    fake.close()


@pytest.fixture(scope="module")
async def servers(
    stripe: FakeStripe, tmp_path_factory: pytest.TempPathFactory
) -> AsyncIterator[list[ApiWorker]]:
    logs = tmp_path_factory.mktemp("api")
    started = [ApiWorker(stripe, logs / f"{n}.log", PATIENT) for n in range(2)]
    started.append(ApiWorker(stripe, logs / "as-deployed.log"))
    try:
        await asyncio.gather(*(worker.ready() for worker in started))
        yield started
    finally:
        for worker in started:
            worker.stop()


@pytest.fixture(scope="module")
def workers(servers: list[ApiWorker]) -> list[ApiWorker]:
    return servers[:2]


@pytest.fixture(scope="module")
def as_deployed(servers: list[ApiWorker]) -> ApiWorker:
    """One that answers in the time it does in production."""
    return servers[2]


@pytest.fixture
async def people(
    stripe: FakeStripe, workers: list[ApiWorker]
) -> AsyncIterator[list[Person]]:
    """Two, for a test that waits long enough to try two things side by side."""
    async with _signed_up(stripe, workers[0], 2) as both:
        yield both


@asynccontextmanager
async def _signed_up(
    stripe: FakeStripe, worker: ApiWorker, count: int
) -> AsyncIterator[list[Person]]:
    connected_here = not db.is_connected()
    if connected_here:
        await db.connect()
    everyone = [Person(stripe) for _ in range(count)]
    try:
        for someone in everyone:
            await someone.sign_in()
            signed_up = await someone.call(worker, "POST", "/api/auth/user")
            assert signed_up.status_code == 200, signed_up.text
        yield everyone
    finally:
        ids = {"in": [someone.id for someone in everyone]}
        await CreditTransaction.prisma().delete_many(where={"userId": ids})
        await UserBalance.prisma().delete_many(where={"userId": ids})
        await OrgMember.prisma().delete_many(where={"userId": ids})
        await Organization.prisma().delete_many(where={"bootstrapUserId": ids})
        await User.prisma().delete_many(where={"id": ids})
        for someone in everyone:
            await someone.sign_out()
        if connected_here:
            await db.disconnect()


@pytest.fixture
def person(people: list[Person]) -> Person:
    return people[0]


# A new account has nothing. One in debt (a refund or a reconciled run took
# more than it had) is still under its threshold after one refill.
BALANCES = pytest.mark.parametrize("had", [0, -300], ids=["empty", "in debt"])


@BALANCES
async def test_two_tabs_saving_at_once_charge_the_card_once(
    stripe: FakeStripe, workers: list[ApiWorker], person: Person, had: int
):
    await _has(person, had)
    stripe.hold_first_charge_for_a_second(person.id)

    answers = await asyncio.gather(
        *(_save(person, worker, key=str(uuid4())) for worker in workers)
    )

    assert [a.status_code for a in answers] == [200, 200]
    await _paid_and_credited_once(stripe, workers[0], person, had)


@BALANCES
async def test_a_double_click_charges_the_card_once(
    stripe: FakeStripe, workers: list[ApiWorker], person: Person, had: int
):
    await _has(person, had)
    stripe.hold_first_charge_for_a_second(person.id)
    click = str(uuid4())

    answers = await asyncio.gather(
        *(_save(person, worker, key=click) for worker in workers)
    )

    assert [a.status_code for a in answers] == [200, 200]
    await _paid_and_credited_once(stripe, workers[0], person, had)


@BALANCES
@pytest.mark.parametrize("then", ["same page", "reloaded", "added a card"])
async def test_a_retry_after_stripes_answer_was_lost_does_not_pay_again(
    stripe: FakeStripe, workers: list[ApiWorker], person: Person, had: int, then: str
):
    """The card paid, and the platform never heard so. The person sees an
    error and saves again: on the same page, after reloading it, or after
    adding another card because the first seemed not to work."""
    await _has(person, had)
    first = str(uuid4())
    stripe.lose_answers(person.id)
    failed = await _save(person, workers[0], key=first)
    assert failed.status_code >= 500
    assert len(stripe.paid(person.id)) == 1
    stripe.stop_losing_answers(person.id)
    if then == "added a card":
        stripe.add_card(person.id)

    again = str(uuid4()) if then == "reloaded" else first
    await _save_until_accepted(person, workers[1], key=again)

    await _paid_and_credited_once(stripe, workers[1], person, had)


async def test_a_retry_after_the_server_died_mid_charge_does_not_pay_again(
    stripe: FakeStripe, workers: list[ApiWorker], people: list[Person], tmp_path
):
    """The server is killed between the cards paying and their answers. One
    person saves again on the same page, the other after reloading it."""
    first = str(uuid4())
    doomed = ApiWorker(stripe, tmp_path / "doomed.log", PATIENT)
    try:
        await doomed.ready()
        for person in people:
            stripe.hold_charges(person.id)
        saving = [asyncio.create_task(_save(p, doomed, key=first)) for p in people]
        for person in people:
            await stripe.until_paid(person.id, 1)
        doomed.kill()
        for save in saving:
            with pytest.raises(httpx.TransportError):
                await save
    finally:
        doomed.stop()
        for person in people:
            stripe.release_charges(person.id)

    await _each(
        people, first, lambda p, key: _save_until_accepted(p, workers[0], key=key)
    )

    for person in people:
        await _paid_and_credited_once(stripe, workers[0], person, had=0)


async def test_a_charge_never_confirmed_is_answered_in_time_and_paid_once(
    stripe: FakeStripe, as_deployed: ApiWorker, people: list[Person]
):
    """The card pays and Stripe stays silent."""
    first = str(uuid4())

    async def pay_once(person: Person, again: str) -> None:
        stripe.hold_charges(person.id)
        failed = await _save(person, as_deployed, key=first, within=PROXY_SECONDS)
        assert failed.status_code == 503, failed.text
        assert len(stripe.paid(person.id)) == 1
        stripe.release_charges(person.id)

        await _save_until_accepted(person, as_deployed, key=again)

        await _paid_and_credited_once(stripe, as_deployed, person, had=0)

    await _each(people, first, pay_once)


async def test_a_charge_that_lands_after_its_error_is_not_joined_by_another(
    stripe: FakeStripe, as_deployed: ApiWorker, people: list[Person]
):
    """The person sees an error and saves again while Stripe is still working
    on the first charge, so nothing shows yet that the card will pay."""
    first = str(uuid4())

    async def pay_once(person: Person, again: str) -> None:
        stripe.charge_late(person.id)
        failed = await _save(person, as_deployed, key=first, within=PROXY_SECONDS)
        assert failed.status_code == 503, failed.text
        assert stripe.paid(person.id) == []

        waiting = await _save(person, as_deployed, key=again, within=PROXY_SECONDS)
        assert waiting.status_code == 503, waiting.text
        stripe.stop_charging_late(person.id)
        await stripe.until_paid(person.id, 1)
        await _save_until_accepted(person, as_deployed, key=again)

        await _paid_and_credited_once(stripe, as_deployed, person, had=0)

    await _each(people, first, pay_once)


async def test_a_save_that_waited_and_then_charges_slowly_is_answered_in_time(
    stripe: FakeStripe, as_deployed: ApiWorker, person: Person
):
    """Everything slow at once: another save holds this one up for most of the
    time it may wait, and then its own charge is never confirmed."""
    stripe.charge_late(person.id)
    stripe.decline_the_next(person.id)
    stripe.hold_charges(person.id)
    ahead = asyncio.create_task(_save(person, as_deployed, key=str(uuid4())))
    await stripe.until_asked(person.id)
    behind = asyncio.create_task(
        _save(person, as_deployed, key=str(uuid4()), within=PROXY_SECONDS)
    )
    # Not to let anything happen: the time itself is what the second save loses.
    await asyncio.sleep(8)
    stripe.stop_charging_late(person.id)

    assert (await ahead).status_code == 402
    unconfirmed = await behind
    assert unconfirmed.status_code == 503, unconfirmed.text
    assert len(stripe.paid(person.id)) == 1
    stripe.release_charges(person.id)
    await _save_until_accepted(person, as_deployed, key=str(uuid4()))

    await _paid_and_credited_once(stripe, as_deployed, person, had=0)


async def test_another_card_added_while_the_first_is_being_charged_pays_nothing_extra(
    stripe: FakeStripe, as_deployed: ApiWorker
):
    """The first save gets no answer in time. The person adds another card,
    which is then the one tried first, and presses Save again on the same page
    while the first card's charge is still out. That charge then ends in each
    way it can. In their own wallet, and naming their personal organization."""
    ends = {
        "paid": stripe.stop_charging_late,
        "declined": lambda user_id: (
            stripe.decline_the_next(user_id),
            stripe.stop_charging_late(user_id),
        ),
        "came to nothing": stripe.drop_late_charges,
    }
    cases = [(end, own_org) for end in ends for own_org in (False, True)]

    async def outcome(person: Person, end: str, own_org: bool) -> dict[str, object]:
        org = await _personal_org(person) if own_org else None
        click = str(uuid4())
        stripe.charge_late(person.id)
        first = await _told(person, as_deployed, click, org)
        stripe.add_card(person.id)
        again = await _told(person, as_deployed, click, org)
        ends[end](person.id)
        if end == "paid":
            await stripe.until_paid(person.id, 1)
        else:
            await _some_minutes_pass(person)
        # They press Save until it is accepted, if it wasn't yet.
        last = (
            again if again == "saved" else await _told(person, as_deployed, click, org)
        )
        return {
            "told": (first, again, last),
            **await _wallet(stripe, as_deployed, person),
        }

    async with _signed_up(stripe, as_deployed, len(cases)) as people:
        outcomes = await asyncio.gather(
            *(outcome(person, *case) for person, case in zip(people, cases))
        )

    assert dict(zip(cases, outcomes)) == {
        case: {
            "told": ("not known yet", "not known yet", "saved"),
            "the cards paid": [REFILL],
            "top-ups credited": [REFILL],
            "balance": REFILL,
            "settings": SAVE,
        }
        for case in cases
    }


async def test_a_save_that_cannot_look_for_an_earlier_payment_charges_nothing(
    stripe: FakeStripe, as_deployed: ApiWorker, person: Person
):
    """Stripe's answer to the first save was lost, and it is slow to say what
    the card has paid for. Without that, another charge might take it again."""
    stripe.lose_answers(person.id)
    await _save(person, as_deployed, key=str(uuid4()))
    stripe.stop_losing_answers(person.id)
    stripe.stall_lists(person.id)

    # Looking may not use up the time a charge after it would need.
    in_time = PROXY_SECONDS - 5
    unsure = await _save(person, as_deployed, key=str(uuid4()), within=in_time)
    assert unsure.status_code == 503, unsure.text
    assert len(stripe.paid(person.id)) == 1
    stripe.stop_stalling(person.id)
    await _save_until_accepted(person, as_deployed, key=str(uuid4()))

    await _paid_and_credited_once(stripe, as_deployed, person, had=0)


async def test_a_save_above_the_threshold_needs_no_look_at_earlier_payments(
    stripe: FakeStripe, as_deployed: ApiWorker, person: Person
):
    """It charges nothing, whatever Stripe can't say about an earlier one."""
    stripe.lose_answers(person.id)
    await _save(person, as_deployed, key=str(uuid4()))
    stripe.stop_losing_answers(person.id)
    await _has(person, 5 * REFILL)
    stripe.stall_lists(person.id)

    saved = await _save(person, as_deployed, key=str(uuid4()), within=PROXY_SECONDS)

    assert saved.status_code == 200, saved.text
    assert len(stripe.paid(person.id)) == 1
    settings = await person.call(as_deployed, "GET", "/api/credits/auto-top-up")
    assert settings.json() == SAVE


async def test_a_name_used_again_with_a_charge_still_out_waits_for_it(
    stripe: FakeStripe, as_deployed: ApiWorker, person: Person
):
    click = str(uuid4())
    stripe.charge_late(person.id)
    failed = await _save(person, as_deployed, key=click, within=PROXY_SECONDS)
    assert failed.status_code == 503, failed.text
    larger = {"amount": 2 * REFILL, "threshold": REFILL}

    waiting = await _save(person, as_deployed, key=click, settings=larger)

    assert waiting.status_code == 503, waiting.text
    stripe.stop_charging_late(person.id)
    await stripe.until_paid(person.id, 1)
    assert (
        await _save(person, as_deployed, key=click, settings=larger)
    ).status_code == 200
    assert [c.cents for c in stripe.paid(person.id)] == [REFILL]
    assert await _balance(person, as_deployed) == REFILL


async def test_a_name_used_again_for_a_larger_refill_charges_it(
    stripe: FakeStripe, workers: list[ApiWorker], person: Person
):
    """The settings shown are the ones the card was charged for."""
    click = str(uuid4())
    assert (await _save(person, workers[0], key=click)).status_code == 200
    larger = {"amount": 2 * REFILL, "threshold": 2 * REFILL}

    saved = await _save(person, workers[0], key=click, settings=larger)

    assert saved.status_code == 200, saved.text
    assert [c.cents for c in stripe.paid(person.id)] == [REFILL, 2 * REFILL]
    assert await _balance(person, workers[0]) == 3 * REFILL


async def test_turning_it_off_while_a_save_charges_leaves_it_off(
    stripe: FakeStripe, workers: list[ApiWorker], person: Person
):
    stripe.hold_charges(person.id)
    saving = asyncio.create_task(_save(person, workers[0], key=str(uuid4())))
    await stripe.until_paid(person.id, 1)
    turning_off = asyncio.create_task(
        person.call(
            workers[1],
            "POST",
            "/api/credits/auto-top-up",
            {"amount": 0, "threshold": 0},
        )
    )
    # It may answer before the charge does, or wait for it.
    await asyncio.wait([turning_off], timeout=1)
    stripe.release_charges(person.id)

    assert (await saving).status_code == 200
    assert (await turning_off).status_code == 200
    settings = await person.call(workers[0], "GET", "/api/credits/auto-top-up")
    assert settings.json() == {"amount": 0, "threshold": 0}
    assert len(stripe.paid(person.id)) == 1


async def test_a_declined_save_can_be_tried_again(
    stripe: FakeStripe, workers: list[ApiWorker], person: Person
):
    """The same click repeated once the card works again, as the page sends."""
    click = str(uuid4())
    stripe.decline(person.id)
    declined = await _save(person, workers[0], key=click)
    assert declined.status_code == 402
    assert stripe.paid(person.id) == []
    stripe.stop_declining(person.id)

    assert (await _save(person, workers[1], key=click)).status_code == 200

    await _paid_and_credited_once(stripe, workers[0], person, had=0)


async def test_a_balance_that_ran_down_again_is_topped_up_again(
    stripe: FakeStripe, workers: list[ApiWorker], person: Person
):
    assert (await _save(person, workers[0], key=str(uuid4()))).status_code == 200
    await _has(person, 10)

    assert (await _save(person, workers[1], key=str(uuid4()))).status_code == 200

    assert [c.cents for c in stripe.paid(person.id)] == [REFILL, REFILL]
    assert await _balance(person, workers[0]) == 10 + REFILL


async def test_a_team_organizations_wallet_charges_nobody(
    stripe: FakeStripe, workers: list[ApiWorker], person: Person
):
    """Its owner saves for the organization, then for themselves. The first
    touches no card and nobody's settings; the second is theirs alone."""
    await OrgAccessGrant.prisma().create(
        data={"userId": person.id, "grantedByUserId": person.id}
    )
    team_org = await create_org("Acme", f"acme-{uuid4().hex[:8]}", person.id)
    click = str(uuid4())

    refused = await _save(person, workers[0], key=click, org=team_org.id)
    stripe.add_card(person.id)
    again = await _save(person, workers[0], key=click, org=team_org.id)

    assert (refused.status_code, again.status_code) == (501, 501), again.text
    assert stripe.paid(person.id) == []
    settings = await person.call(workers[0], "GET", "/api/credits/auto-top-up")
    assert settings.json() == {"amount": 0, "threshold": 0}

    own = await _personal_org(person)
    saved = await _save(person, workers[1], key=str(uuid4()), org=own)
    assert saved.status_code == 200, saved.text
    await _paid_and_credited_once(stripe, workers[0], person, had=0)


async def _save(
    person: Person,
    worker: ApiWorker,
    key: str,
    org: str | None = None,
    settings: dict[str, int] = SAVE,
    within: float = HANG_SECONDS,
) -> httpx.Response:
    """Save auto top-up as the billing page does: *key* names the click."""
    return await person.call(
        worker,
        "POST",
        "/api/credits/auto-top-up",
        settings,
        org=org,
        headers={"Idempotency-Key": key},
        within=within,
    )


async def _each(
    people: list[Person], first: str, do: Callable[[Person, str], Awaitable[None]]
) -> None:
    """*do* for both at once: for one with the key of their *first* save, as on
    the same page, for the other with a new one, as after reloading it."""
    keys = [first, str(uuid4())]
    await asyncio.gather(*(do(person, key) for person, key in zip(people, keys)))


async def _save_until_accepted(person: Person, worker: ApiWorker, key: str) -> None:
    """Keep pressing Save while the platform asks to try again in a moment."""
    async with asyncio.timeout(HANG_SECONDS):
        while (answer := await _save(person, worker, key)).status_code == 503:
            await asyncio.sleep(1)
    assert answer.status_code == 200, answer.text


async def _told(person: Person, worker: ApiWorker, key: str, org: str | None) -> str:
    """What the page can tell them after one press of Save."""
    try:
        answer = await _save(person, worker, key=key, org=org, within=PROXY_SECONDS)
    except httpx.ReadTimeout:
        return "nothing in time"
    if answer.status_code == 200:
        return "saved"
    if answer.status_code != 503:
        return f"error {answer.status_code}"
    if "nothing was charged" in answer.text.lower():
        return "nothing was charged"
    return "not known yet"


async def _some_minutes_pass(person: Person) -> None:
    """As their ledger shows it."""
    await CreditTransaction.prisma().update_many(
        where={"userId": person.id, "isActive": False},
        data={"createdAt": datetime.now(UTC) - timedelta(minutes=5)},
    )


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


async def _balance(person: Person, worker: ApiWorker) -> int:
    answer = await person.call(worker, "GET", "/api/credits")
    assert answer.status_code == 200, answer.text
    return answer.json()["credits"]


async def _paid_and_credited_once(
    stripe: FakeStripe, worker: ApiWorker, person: Person, had: int
) -> None:
    assert await _wallet(stripe, worker, person) == {
        "the cards paid": [REFILL],
        "top-ups credited": [REFILL],
        "balance": had + REFILL,
        "settings": SAVE,
    }


async def _wallet(
    stripe: FakeStripe, worker: ApiWorker, person: Person
) -> dict[str, object]:
    rows = await CreditTransaction.prisma().find_many(
        where={"userId": person.id, "type": CreditTransactionType.TOP_UP}
    )
    settings = await person.call(worker, "GET", "/api/credits/auto-top-up")
    return {
        "the cards paid": [c.cents for c in stripe.paid(person.id)],
        "top-ups credited": [r.amount for r in rows if r.isActive],
        "balance": await _balance(person, worker),
        "settings": settings.json(),
    }
