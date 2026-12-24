"""A caller cancelled after a tier change committed still leaves its follow-up
work done: the caches cleared, the lifecycle sync scheduled and the replaced
subscription cancelled."""

import asyncio
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import SubscriptionTier

from backend.copilot import rate_limit
from backend.data import credit
from backend.util import cache_invalidation


class BlockedInvalidation:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = threading.Event()
        self._loop = asyncio.get_running_loop()

    def __call__(self, user_id: str) -> None:
        self._loop.call_soon_threadsafe(self.started.set)
        assert self.release.wait(10), "test did not release the invalidation"


@pytest.fixture
async def blocked(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[BlockedInvalidation]:
    invalidation = BlockedInvalidation()
    monkeypatch.setattr(credit, "invalidate_subscription_caches", invalidation)
    yield invalidation
    invalidation.release.set()


async def _cancel_during_invalidation(
    work: Awaitable[None], blocked: BlockedInvalidation
) -> None:
    request = asyncio.ensure_future(work)
    await asyncio.wait_for(blocked.started.wait(), timeout=5)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    unfinished = list(cache_invalidation._unfinished)
    blocked.release.set()
    await asyncio.wait_for(asyncio.gather(*unfinished), timeout=5)


@pytest.mark.parametrize(
    ("module", "write", "scheduled"),
    [
        (credit, lambda: credit.set_subscription_tier("u", SubscriptionTier.PRO), 1),
        (
            credit,
            lambda: credit.set_subscription_tier(
                "u", SubscriptionTier.PRO, track_lifecycle=False
            ),
            0,
        ),
        (rate_limit, lambda: rate_limit.set_user_tier("u", SubscriptionTier.PRO), 1),
    ],
    ids=["subscription-tier", "untracked", "rate-limit-tier"],
)
async def test_a_cancelled_tier_write_still_schedules_the_lifecycle_sync(
    module,
    write: Callable[[], Awaitable[None]],
    scheduled: int,
    blocked: BlockedInvalidation,
    monkeypatch: pytest.MonkeyPatch,
):
    users = MagicMock(return_value=MagicMock(update=AsyncMock()))
    monkeypatch.setattr(credit.User, "prisma", users)
    monkeypatch.setattr(rate_limit.PrismaUser, "prisma", users)
    schedule = MagicMock()
    monkeypatch.setattr(module, "schedule_posthog_lifecycle_sync", schedule)

    await _cancel_during_invalidation(write(), blocked)

    assert schedule.call_count == scheduled


async def test_a_cancelled_webhook_still_ends_the_replaced_subscription(
    blocked: BlockedInvalidation, monkeypatch: pytest.MonkeyPatch
):
    subscription = {
        "id": "sub_new",
        "customer": "cus_1",
        "status": "active",
        "items": {"data": [{"price": {"id": "price_pro"}, "quantity": 1}]},
        "metadata": {},
    }
    user = MagicMock(
        id="u",
        stripeCustomerId="cus_1",
        subscriptionTier=SubscriptionTier.BASIC,
    )
    tx = MagicMock()
    tx.user.update = AsyncMock()

    @asynccontextmanager
    async def transaction():
        yield tx

    cleanup = AsyncMock()
    activation = credit.subscription_activation
    monkeypatch.setattr(credit, "transaction", transaction)
    monkeypatch.setattr(credit, "_cleanup_stale_subscriptions", cleanup)
    monkeypatch.setattr(
        credit.User,
        "prisma",
        MagicMock(return_value=MagicMock(find_first=AsyncMock(return_value=user))),
    )
    monkeypatch.setattr(
        credit,
        "build_price_to_tier_map",
        AsyncMock(return_value={"price_pro": SubscriptionTier.PRO}),
    )
    monkeypatch.setattr(credit, "get_subscription_trial", AsyncMock(return_value=None))
    monkeypatch.setattr(
        credit.stripe.Subscription,
        "retrieve_async",
        AsyncMock(return_value=subscription),
    )
    monkeypatch.setattr(
        activation, "lock_activation_user", AsyncMock(return_value=user)
    )
    monkeypatch.setattr(
        activation, "publish_initial_pro_activation", AsyncMock(return_value=True)
    )

    await _cancel_during_invalidation(
        credit._sync_subscription_tier_from_stripe(subscription), blocked
    )

    tx.user.update.assert_awaited_once()
    cleanup.assert_awaited_once_with("cus_1", "sub_new")
