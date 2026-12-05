"""For the receipt's tests: trials (one in memory, or one saved for a user),
tasks saved in a status, and the Home feed read as a user.

The price is a made-up test price, read back from the offer like any other."""

from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
from prisma.enums import ExpertTaskStatus
from prisma.models import ExpertTask, SubscriptionTrial
from prisma.types import SubscriptionTrialCreateInput

from backend.data import expert_tasks
from backend.data.expert_task_fixtures import new_chat, task_draft
from backend.data.subscription_trial import TrialState
from backend.data.subscription_trial_config import AcceptedTrialOffer
from backend.util.json import SafeJson

ClientFor = Callable[[str], AbstractAsyncContextManager[httpx.AsyncClient]]

TRIAL_DAYS = 7

OFFER = AcceptedTrialOffer(
    version="receipt-test-v1",
    new_users_from=datetime(2026, 1, 1, tzinfo=UTC),
    duration_days=TRIAL_DAYS,
    tier="PRO",
    billing_cycle="monthly",
    daily_cost_limit=100,
    weekly_cost_limit=100,
    total_cost_limit=100,
    onboarding_credit_amount=0,
    price_id="price_receipt_test",
    unit_amount=1900,
    currency="usd",
)


def trial_state(now: datetime, *, ends_in: timedelta, **fields: object) -> TrialState:
    """A running trial with a verified card that ends *ends_in* after *now*."""
    ends_at = now + ends_in
    values: dict[str, object] = {
        "id": "trial-receipt",
        "user_id": "user-receipt",
        "offer": OFFER,
        "customer_id": "cus_receipt",
        "checkout_session_id": None,
        "subscription_id": "sub_receipt",
        "checkout_attempt": 0,
        "success_url": "https://example.invalid/ok",
        "cancel_url": "https://example.invalid/no",
        "checkout_metadata": {},
        "status": "trialing",
        "card_verified_at": ends_at - timedelta(days=TRIAL_DAYS),
        "started_at": ends_at - timedelta(days=TRIAL_DAYS),
        "ends_at": ends_at,
        "consumed_at": ends_at - timedelta(days=TRIAL_DAYS),
        "converted_at": None,
        "cancel_at_period_end": False,
        "cost_microdollars": 0,
    }
    return TrialState.model_validate(values | fields)


async def save_trial(
    user_id: str,
    *,
    ends_in: timedelta,
    status: str = "trialing",
    cancel_at_period_end: bool = False,
) -> TrialState:
    """A running trial saved for *user_id*, ending *ends_in* from now."""
    trial = trial_state(datetime.now(UTC), ends_in=ends_in)
    data: SubscriptionTrialCreateInput = {
        "userId": user_id,
        "offer": SafeJson(OFFER.model_dump(mode="json")),
        "stripeCustomerId": f"cus_{user_id}",
        "stripeSubscriptionId": f"sub_{user_id}",
        "checkoutSuccessUrl": trial.success_url,
        "checkoutCancelUrl": trial.cancel_url,
        "status": status,
        "cardVerifiedAt": trial.card_verified_at,
        "startedAt": trial.started_at,
        "endsAt": trial.ends_at,
        "consumedAt": trial.consumed_at,
        "cancelAtPeriodEnd": cancel_at_period_end,
    }
    return TrialState.from_db(await SubscriptionTrial.prisma().create(data=data))


async def save_task(
    user_id: str,
    status: ExpertTaskStatus,
    *,
    expert_id: str | None = None,
    title: str = "Plan the trip",
    **fields: Any,
) -> str:
    """A task of *user_id*'s in *status*, in a chat of its own."""
    chat = await new_chat(user_id, expert_id)
    task = await expert_tasks.create_expert_task(
        task_draft(user_id, chat, title=title, expert_id=expert_id)
    )
    await ExpertTask.prisma().update(
        where={"id": task.id}, data={"status": status, **fields}
    )
    return task.id


async def home_feed(client_for: ClientFor, user_id: str) -> dict:
    """The Home feed as *user_id* reads it."""
    async with client_for(user_id) as client:
        response = await client.get("/api/tasks/home")
    assert response.status_code == 200
    return response.json()
