"""An account for tests of whether Otto's task email reaches a person, against
the real database: by default one that passes every gate known in advance (a
proven address, Alerts on, a paid plan, a daily limit above zero), with any
one of them turned off by an argument.

Connects this process's Prisma client when it is not connected yet, so a test
needs no ``server`` fixture.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from prisma import Json
from prisma.enums import SubscriptionTier
from prisma.models import AuthAccount, AuthUser, SubscriptionTrial, User

from backend.data import db, product_mail_audience, task_email_reach
from backend.data.user import forget_user_email_verification
from backend.notifications import email as delivery
from backend.util.settings import Config, UserNotificationsAudience


def turn_mail_on(monkeypatch: pytest.MonkeyPatch) -> Config:
    """Notifications on, Postmark configured, the subscribers audience and no
    allowlist. Returns the audience's config, for a test to change."""
    monkeypatch.setattr(
        task_email_reach.settings.config, "enable_user_notifications", True
    )
    monkeypatch.setattr(
        delivery.settings.secrets, "postmark_server_api_token", "test-token"
    )
    config = product_mail_audience.settings.config
    monkeypatch.setattr(
        config, "user_notifications_audience", UserNotificationsAudience.SUBSCRIBERS
    )
    monkeypatch.setattr(config, "user_notifications_allowlist", "")
    return config


@asynccontextmanager
async def mail_account(
    *,
    domain: str = "example.com",
    identity_verified: bool | None = True,
    provider: str = "credential",
    bounced: bool = False,
    alerts: bool = True,
    daily_limit: int = 3,
    tier: SubscriptionTier = SubscriptionTier.PRO,
    trial_ended_days_ago: int | None = None,
) -> AsyncIterator[str]:
    """A user with an auth identity and a sign-in through *provider*, or
    none with *identity_verified* None; deleted with what it owns afterwards."""
    if not db.is_connected():
        await db.connect()
    user_id = str(uuid4())
    email = f"reach-{user_id}@{domain}"
    if identity_verified is not None:
        await AuthUser.prisma().create(
            data={
                "id": user_id,
                "name": "Reach test",
                "email": email,
                "emailVerified": identity_verified,
            }
        )
        await AuthAccount.prisma().create(
            data={
                "id": str(uuid4()),
                "accountId": user_id,
                "providerId": provider,
                "userId": user_id,
            }
        )
    await User.prisma().create(
        data={
            "id": user_id,
            "email": email,
            "emailVerified": not bounced,
            "alertsEnabled": alerts,
            "maxEmailsPerDay": daily_limit,
            "subscriptionTier": tier,
        }
    )
    if trial_ended_days_ago is not None:
        await SubscriptionTrial.prisma().create(
            data={
                "userId": user_id,
                "offer": Json({}),
                "stripeCustomerId": f"cus_{user_id}",
                "checkoutSuccessUrl": "https://example.invalid/ok",
                "checkoutCancelUrl": "https://example.invalid/no",
                "status": "payment_failed",
                "endsAt": datetime.now(UTC) - timedelta(days=trial_ended_days_ago),
            }
        )
    try:
        yield user_id
    finally:
        forget_user_email_verification(user_id)
        await AuthUser.prisma().delete_many(where={"id": user_id})
        await User.prisma().delete_many(where={"id": user_id})
