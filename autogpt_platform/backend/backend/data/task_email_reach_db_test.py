"""Whether Otto's task email can reach a person, against the real database.

The default account passes every gate the send path applies that can be known
in advance; each case below fails one of them on its own, so a gate dropped
from ``task_email_reachable`` turns its case true.
"""

from datetime import UTC, datetime
from unittest.mock import AsyncMock, patch

import pytest
from prisma.enums import SubscriptionTier
from prisma.models import User

from backend.data import task_email_reach
from backend.data.task_email_reach import task_email_reachable
from backend.data.task_email_reach_fixtures import mail_account, turn_mail_on
from backend.notifications import email as delivery
from backend.util.exceptions import DatabaseError
from backend.util.settings import (
    AppEnvironment,
    BehaveAs,
    Config,
    UserNotificationsAudience,
)

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture(autouse=True)
def mail_on(monkeypatch: pytest.MonkeyPatch) -> Config:
    return turn_mail_on(monkeypatch)


@pytest.mark.parametrize(
    "account, reachable",
    [
        pytest.param({}, True, id="every gate passes"),
        pytest.param(
            {"identity_verified": False, "provider": "google"},
            True,
            id="a google sign-in proves the address",
        ),
        pytest.param(
            {"tier": SubscriptionTier.NO_TIER, "trial_ended_days_ago": 3},
            True,
            id="a trial that ended within the window",
        ),
        pytest.param({"alerts": False}, False, id="alerts off"),
        pytest.param({"daily_limit": 0}, False, id="a daily limit of zero"),
        pytest.param({"identity_verified": False}, False, id="address not proven"),
        pytest.param({"identity_verified": None}, False, id="no auth identity"),
        pytest.param({"bounced": True}, False, id="address bounced"),
        pytest.param(
            {"tier": SubscriptionTier.NO_TIER}, False, id="outside the audience"
        ),
        pytest.param(
            {"tier": SubscriptionTier.NO_TIER, "trial_ended_days_ago": 10},
            False,
            id="a trial that ended before the window",
        ),
        pytest.param(
            {"domain": "previews.agpt.co"}, False, id="a preview account's address"
        ),
    ],
)
async def test_each_gate_on_the_account_decides(account: dict, reachable: bool):
    async with mail_account(**account) as user_id:
        assert await task_email_reachable(user_id, datetime.now(UTC)) is reachable


async def test_notifications_off_on_the_server_reach_no_one(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setattr(
        task_email_reach.settings.config, "enable_user_notifications", False
    )
    async with mail_account() as user_id:
        assert await task_email_reachable(user_id, datetime.now(UTC)) is False


@pytest.mark.parametrize(
    "app_env, behave_as, token, reachable",
    [
        pytest.param(AppEnvironment.LOCAL, BehaveAs.LOCAL, "", False, id="self-hosted"),
        pytest.param(
            AppEnvironment.DEVELOPMENT,
            BehaveAs.CLOUD,
            "",
            False,
            id="multi-user single container",
        ),
        pytest.param(
            AppEnvironment.LOCAL, BehaveAs.LOCAL, "token", True, id="token set"
        ),
        # The notification service won't start there without the token, so
        # a REST server that holds none still answers.
        pytest.param(
            AppEnvironment.PRODUCTION,
            BehaveAs.CLOUD,
            "",
            True,
            id="hosted production",
        ),
    ],
)
async def test_without_postmark_outside_hosted_production_no_email_comes(
    monkeypatch: pytest.MonkeyPatch,
    app_env: AppEnvironment,
    behave_as: BehaveAs,
    token: str,
    reachable: bool,
):
    monkeypatch.setattr(delivery.settings.config, "app_env", app_env)
    monkeypatch.setattr(delivery.settings.config, "behave_as", behave_as)
    monkeypatch.setattr(delivery.settings.secrets, "postmark_server_api_token", token)
    async with mail_account() as user_id:
        assert await task_email_reachable(user_id, datetime.now(UTC)) is reachable


async def test_the_audience_settings_decide_as_the_sender_does(mail_on: Config):
    async with (
        mail_account(tier=SubscriptionTier.NO_TIER) as free,
        mail_account() as paying,
    ):
        now = datetime.now(UTC)
        mail_on.user_notifications_audience = UserNotificationsAudience.EVERYONE
        assert await task_email_reachable(free, now) is True

        # A set allowlist decides on its own, whatever the plan.
        address = (await User.prisma().find_unique_or_raise(where={"id": free})).email
        mail_on.user_notifications_allowlist = f" {address.upper()} ,"
        assert await task_email_reachable(free, now) is True
        assert await task_email_reachable(paying, now) is False


async def test_a_missing_account_or_a_failed_read_answers_no():
    now = datetime.now(UTC)
    async with mail_account() as user_id:
        assert await task_email_reachable("no-such-user", now) is False

        proof_down = DatabaseError("auth identity unreadable")
        with patch.object(
            task_email_reach,
            "email_verification_of",
            AsyncMock(side_effect=proof_down),
        ):
            assert await task_email_reachable(user_id, now) is False

        with patch.object(User, "prisma", side_effect=RuntimeError("db down")):
            assert await task_email_reachable(user_id, now) is False
