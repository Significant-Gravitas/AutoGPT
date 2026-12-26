"""The daily report, driven against seeded accounts, request counts written by
the real counter and the paywall's own check of who has a plan, made as each
request is counted."""

import random
from datetime import UTC, date, datetime, time, timedelta
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from prisma.enums import AuthIPEventKind, SubscriptionTier
from prisma.models import AuthIPEvent, AuthUser, SubscriptionTrial, User

from backend.data import api_activity, auth_ip_events
from backend.data.redis_client import HOST, PORT
from backend.data.subscription_trial_config import AcceptedTrialOffer
from backend.monitoring import no_plan_activity_monitor as monitor
from backend.util.json import SafeJson
from backend.util.metrics import DiscordChannel
from backend.util.test import SpinTestServer
from backend.util.testing import is_tcp_port_reachable

pytestmark = pytest.mark.skipif(
    not is_tcp_port_reachable(HOST, PORT), reason="needs a live Redis"
)

NO_PLAN = SubscriptionTier.NO_TIER
PAYING = SubscriptionTier.PRO
SHARED_IP = "203.0.113.10"
OTHER_IP = "203.0.113.20"


class _Clock:
    """The counter's and the report's clock, on a day no other run writes to."""

    def __init__(self):
        self.day = date(2001, 1, 1) + timedelta(days=random.randrange(5000))
        self.now = self.at(12)

    def at(self, hour: int, day_offset: int = 0) -> datetime:
        self.now = datetime.combine(
            self.day + timedelta(days=day_offset), time(hour), tzinfo=UTC
        )
        return self.now


@pytest.fixture
def clock(mocker) -> _Clock:
    pinned = _Clock()

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return pinned.now

    mocker.patch.object(api_activity, "datetime", Clock)
    mocker.patch.object(monitor, "datetime", Clock)
    return pinned


@pytest.fixture
def alerts(mocker):
    client = MagicMock()
    mocker.patch.object(monitor, "get_notification_manager_client", return_value=client)
    return client.discord_system_alert


@pytest.fixture(autouse=True)
def payments_on(set_platform_payment):
    set_platform_payment(True)


@pytest.fixture
async def account(server: SpinTestServer, clock):
    """`account(tier) -> id`: an account two days old on the reported day."""
    created: list[str] = []

    async def make(tier: SubscriptionTier) -> str:
        user_id = str(uuid4())
        email = f"{user_id}@no-plan-report.example"
        signed_up = datetime.combine(clock.day, time(12), tzinfo=UTC)
        await AuthUser.prisma().create(
            data={
                "id": user_id,
                "name": "Reported",
                "email": email,
                "createdAt": signed_up - timedelta(days=2),
            }
        )
        await User.prisma().create(
            data={"id": user_id, "email": email, "subscriptionTier": tier}
        )
        created.append(user_id)
        return user_id

    yield make
    await User.prisma().delete_many(where={"id": {"in": created}})
    await AuthUser.prisma().delete_many(where={"id": {"in": created}})


@pytest.mark.asyncio(loop_scope="session")
async def test_reports_a_busy_account_without_a_plan_but_not_a_paying_one(
    account, clock, alerts
):
    split = await account(NO_PLAN)
    paying = await account(PAYING)
    quiet = await account(NO_PLAN)
    # Neither surface alone reaches the threshold of 500.
    await _requests(split, internal=300, external=300)
    await _requests(paying, internal=600)
    await _requests(quiet, internal=499)

    clock.at(0, day_offset=1)
    await monitor.report_no_plan_api_activity()

    alerts.assert_called_once()
    message, channel = alerts.call_args.args
    assert channel == DiscordChannel.SECURITY
    assert (
        f"`{split}`: 600 requests (300 internal, 300 external), 2d old, "
        f"<{monitor._admin_users_url(split)}>"
    ) in message
    assert paying not in message
    assert quiet not in message
    assert "@" not in message


@pytest.mark.asyncio(loop_scope="session")
async def test_reports_three_accounts_without_a_plan_on_one_ip_as_a_group(
    account, clock, alerts
):
    trio = [await account(NO_PLAN) for _ in range(3)]
    paying = await account(PAYING)
    pair = [await account(NO_PLAN) for _ in range(2)]
    pair_payer = await account(PAYING)
    for user_id in [*trio, paying]:
        await _ip_event(user_id, SHARED_IP, clock.at(9))
    for user_id in [*pair, pair_payer]:
        await _ip_event(user_id, OTHER_IP, clock.at(10))
    await _requests(trio[0], internal=4, external=1)

    clock.at(0, day_offset=1)
    await monitor.report_no_plan_api_activity()

    alerts.assert_called_once()
    message = alerts.call_args.args[0]
    assert "- 3 accounts:" in message
    assert all(f"`{user_id}`" in message for user_id in trio)
    assert f"`{trio[0]}`: 5 requests (4 internal, 1 external), 2d old" in message
    # The second IP has three accounts, but only two without a plan.
    assert not any(user_id in message for user_id in [paying, *pair, pair_payer])
    assert SHARED_IP not in message and OTHER_IP not in message


@pytest.mark.asyncio(loop_scope="session")
async def test_a_larger_group_of_paying_accounts_does_not_hide_a_no_plan_one(
    mocker, account, clock, alerts
):
    # One group fits, as the twenty-first IP would find past the real limit.
    mocker.patch.object(auth_ip_events, "SHARED_IP_GROUP_LIMIT", 1)
    payers = [await account(PAYING) for _ in range(4)]
    # A trial with no live trial behind it is without a plan too.
    trio = [await account(tier) for tier in (NO_PLAN, NO_PLAN, SubscriptionTier.TRIAL)]
    for user_id in payers:
        await _ip_event(user_id, OTHER_IP, clock.at(9))
    for user_id in trio:
        await _ip_event(user_id, SHARED_IP, clock.at(10))

    clock.at(0, day_offset=1)
    await monitor.report_no_plan_api_activity()

    alerts.assert_called_once()
    message = alerts.call_args.args[0]
    assert "- 3 accounts:" in message
    assert all(f"`{user_id}`" in message for user_id in trio)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_account_whose_trial_ended_overnight_is_not_listed_for_its_day(
    account, clock, alerts
):
    trialing = await account(SubscriptionTier.TRIAL)
    await _start_trial(trialing)
    # Three accounts on one IP, but only two of them without a plan that day.
    pair = [await account(NO_PLAN) for _ in range(2)]
    for user_id in [trialing, *pair]:
        await _ip_event(user_id, SHARED_IP, clock.at(9))
    await _requests(trialing, internal=600)
    await SubscriptionTrial.prisma().update(
        where={"userId": trialing},
        data={"endsAt": datetime.now(UTC) - timedelta(minutes=1)},
    )

    clock.at(0, day_offset=1)
    await monitor.report_no_plan_api_activity()

    alerts.assert_not_called()


@pytest.mark.asyncio(loop_scope="session")
async def test_an_account_is_listed_with_the_requests_it_made_without_a_plan(
    account, clock, alerts
):
    subscriber = await account(NO_PLAN)
    await _requests(subscriber, internal=400, external=100)
    await User.prisma().update(
        where={"id": subscriber}, data={"subscriptionTier": PAYING}
    )
    # The counter reuses a plan read for minutes; these requests come after that.
    api_activity._is_paywalled.cache_delete(subscriber)
    await _requests(subscriber, internal=300)

    clock.at(0, day_offset=1)
    await monitor.report_no_plan_api_activity()

    alerts.assert_called_once()
    message = alerts.call_args.args[0]
    assert f"`{subscriber}`: 500 requests (400 internal, 100 external)" in message


@pytest.mark.asyncio(loop_scope="session")
async def test_requests_made_before_a_plan_ended_are_not_listed(account, clock, alerts):
    lapsed = await account(PAYING)
    await _requests(lapsed, internal=600)
    await User.prisma().update(where={"id": lapsed}, data={"subscriptionTier": NO_PLAN})
    # As above: these requests come after the plan read has expired.
    api_activity._is_paywalled.cache_delete(lapsed)
    await _requests(lapsed, internal=400, external=100)

    clock.at(0, day_offset=1)
    await monitor.report_no_plan_api_activity()

    alerts.assert_called_once()
    message = alerts.call_args.args[0]
    assert f"`{lapsed}`: 500 requests (400 internal, 100 external)" in message


@pytest.mark.asyncio(loop_scope="session")
async def test_sends_nothing_when_nothing_crosses_a_threshold(account, clock, alerts):
    below = await account(NO_PLAN)
    pair = [await account(NO_PLAN) for _ in range(2)]
    for user_id in pair:
        await _ip_event(user_id, SHARED_IP, clock.at(9))
    await _requests(below, internal=499)

    clock.at(0, day_offset=1)
    result = await monitor.report_no_plan_api_activity()

    alerts.assert_not_called()
    assert "No account without a plan crossed a threshold" in result


@pytest.mark.asyncio(loop_scope="session")
async def test_reads_nothing_where_payment_is_off(mocker, set_platform_payment, alerts):
    set_platform_payment(False)
    find = mocker.patch.object(monitor, "find_no_plan_activity")

    result = await monitor.report_no_plan_api_activity()

    assert result == "The no-plan API activity report is disabled."
    find.assert_not_called()
    alerts.assert_not_called()


def test_a_long_report_is_one_message_of_whole_lines():
    accounts = [
        monitor.NoPlanAccount(
            user_id=str(uuid4()),
            requests=api_activity.APIRequestCounts(internal=5_000, external=500),
            created_at=None,
        )
        for _ in range(20)
    ]
    activity = monitor.NoPlanActivity(busy=accounts, groups=[accounts[:5]] * 5)

    message = monitor._format_report(date(2026, 11, 27), activity)

    *listed, overflow = message.split("\n")
    assert len(message) <= 2000
    assert overflow.startswith("… and ")
    assert all(line.endswith(">") for line in listed if "- `" in line)


async def _requests(user_id: str, internal: int = 0, external: int = 0) -> None:
    for _ in range(internal):
        api_activity.record_api_request(user_id, "internal")
    for _ in range(external):
        api_activity.record_api_request(user_id, "external")
    await api_activity.flush()


async def _start_trial(user_id: str) -> None:
    """A card-verified trial running until an hour from now, by the real clock
    the paywall reads it with."""
    offer = AcceptedTrialOffer(
        version="no-plan-report",
        new_users_from=datetime(2026, 9, 1, tzinfo=UTC),
        duration_days=7,
        tier="PRO",
        billing_cycle="monthly",
        daily_cost_limit=250_000,
        weekly_cost_limit=1_000_000,
        total_cost_limit=1_000_000,
        onboarding_credit_amount=0,
        price_id="price_no_plan_report",
        unit_amount=2000,
        currency="usd",
    )
    now = datetime.now(UTC)
    await SubscriptionTrial.prisma().create(
        data={
            "userId": user_id,
            "offer": SafeJson(offer.model_dump(mode="json")),
            "stripeCustomerId": "cus_no_plan_report",
            "checkoutSuccessUrl": "https://example.test/ok",
            "checkoutCancelUrl": "https://example.test/cancel",
            "status": "trialing",
            "cardVerifiedAt": now,
            "startedAt": now,
            "endsAt": now + timedelta(hours=1),
        }
    )


async def _ip_event(user_id: str, ip: str, at: datetime) -> None:
    await AuthIPEvent.prisma().create(
        data={
            "userId": user_id,
            "kind": AuthIPEventKind.SIGN_IN,
            "ipAddress": ip,
            "createdAt": at,
        }
    )
