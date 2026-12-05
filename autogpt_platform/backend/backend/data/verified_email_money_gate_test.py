"""Money needs an address its owner has proven.

A trial, a credit grant and a cash-out are refused for an account whose
address nobody has proven, and a grant held that way arrives once it is. Run
against the real database: the proof lives on the Better Auth identity, and
an in-process double for it would absorb every mutation to the gate.
"""

from unittest.mock import AsyncMock, patch
from uuid import uuid4

import fastapi
import pytest
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from httpx import ASGITransport, AsyncClient
from prisma.models import (
    AuthAccount,
    AuthUser,
    CreditTransaction,
    Organization,
    User,
    UserOnboarding,
)

from backend.api.features.user.routes import router as user_router
from backend.data import onboarding as onboarding_module
from backend.data import subscription_trial_checkout as checkout_module
from backend.data.credit import UserCredit
from backend.data.onboarding import complete_onboarding_step, get_user_onboarding
from backend.data.onboarding_steps import OnboardingStep
from backend.data.subscription_checkout import SubscriptionCheckoutUnavailable
from backend.data.user import forget_user_email_verification
from backend.util.exceptions import EmailNotVerifiedError, NotFoundError
from backend.util.test import SpinTestServer

# (identity_verified, provider, refused). A Google sign-in proves the address
# by itself, so it is refused nothing even with the identity flag unset.
PROVEN_AND_UNPROVEN = [
    pytest.param(False, "credential", True, id="unverified-password"),
    pytest.param(True, "credential", False, id="verified-password"),
    pytest.param(False, "google", False, id="google"),
]

REWARDED_STEP = OnboardingStep.AGENT_NEW_RUN
REWARD_AMOUNT = 300


async def _account(*, identity_verified: bool, provider: str = "credential") -> str:
    """A platform user with the auth identity a real account has."""
    user_id = str(uuid4())
    email = f"{user_id}@example.com"
    await AuthUser.prisma().create(
        data={
            "id": user_id,
            "name": "Money gate test",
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
    await User.prisma().create(data={"id": user_id, "email": email})
    forget_user_email_verification(user_id)
    return user_id


async def _cleanup(user_id: str) -> None:
    forget_user_email_verification(user_id)
    await CreditTransaction.prisma().delete_many(where={"userId": user_id})
    await UserOnboarding.prisma().delete_many(where={"userId": user_id})
    await Organization.prisma().delete_many(where={"bootstrapUserId": user_id})
    await AuthUser.prisma().delete_many(where={"id": user_id})
    await User.prisma().delete_many(where={"id": user_id})


def _granting_credit_model():
    """``enable_credit`` is off in tests, so the real model is named here."""
    return (
        patch.object(
            onboarding_module,
            "get_user_credit_model",
            AsyncMock(return_value=UserCredit()),
        ),
        patch(
            "backend.executor.billing.clear_insufficient_funds_notifications",
            AsyncMock(),
        ),
    )


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("identity_verified,provider,refused", PROVEN_AND_UNPROVEN)
async def test_a_trial_checkout_needs_a_proven_address(
    server: SpinTestServer, identity_verified: bool, provider: str, refused: bool
):
    user_id = await _account(identity_verified=identity_verified, provider=provider)
    # Stands in for the offer lookup, the first thing past the gate: whether it
    # was asked says which side of the gate the call got to.
    offer = AsyncMock(return_value=None)
    try:
        with patch.object(checkout_module, "get_trial_offer", offer):
            with pytest.raises(
                EmailNotVerifiedError if refused else SubscriptionCheckoutUnavailable
            ):
                await checkout_module.create_trial_checkout(
                    user_id,
                    "offer-token",
                    "https://example.com/success",
                    "https://example.com/cancel",
                    {},
                )
        if refused:
            offer.assert_not_awaited()
        else:
            offer.assert_awaited_once()
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("identity_verified,provider,refused", PROVEN_AND_UNPROVEN)
async def test_a_cash_out_needs_a_proven_address(
    server: SpinTestServer, identity_verified: bool, provider: str, refused: bool
):
    user_id = await _account(identity_verified=identity_verified, provider=provider)
    try:
        # A top-up that does not exist: NotFoundError is this account getting
        # past the gate, to the lookup every refund starts with.
        with pytest.raises(EmailNotVerifiedError if refused else NotFoundError):
            await UserCredit().top_up_refund(user_id, "pi_absent", {})
        assert (await CreditTransaction.prisma().count(where={"userId": user_id})) == 0
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("identity_verified,provider,refused", PROVEN_AND_UNPROVEN)
async def test_an_onboarding_reward_needs_a_proven_address(
    server: SpinTestServer, identity_verified: bool, provider: str, refused: bool
):
    user_id = await _account(identity_verified=identity_verified, provider=provider)
    credit_model, no_notifications = _granting_credit_model()
    try:
        with credit_model, no_notifications:
            await complete_onboarding_step(user_id, REWARDED_STEP)

        onboarding = await get_user_onboarding(user_id)
        assert REWARDED_STEP in onboarding.completedSteps
        assert (REWARDED_STEP in onboarding.rewardedFor) is not refused
        granted = await CreditTransaction.prisma().find_many(where={"userId": user_id})
        assert [t.amount for t in granted] == ([] if refused else [REWARD_AMOUNT])
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_held_reward_arrives_when_the_address_is_proven(
    server: SpinTestServer,
):
    """Verifying late loses nothing. Better Auth marks the identity verified
    from the frontend; the account setup every sign-in and the verification
    link's own return make is where the held grant is paid."""
    user_id = await _account(identity_verified=False)
    app = fastapi.FastAPI()
    app.include_router(user_router)
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": user_id,
        "email": f"{user_id}@example.com",
        "role": "user",
    }
    credit_model, no_notifications = _granting_credit_model()
    try:
        with credit_model, no_notifications:
            await complete_onboarding_step(user_id, REWARDED_STEP)
            assert (
                await CreditTransaction.prisma().count(where={"userId": user_id})
            ) == 0

            await AuthUser.prisma().update(
                where={"id": user_id}, data={"emailVerified": True}
            )
            # Not TestClient: it runs the app on its own event loop, and
            # the shared Prisma client belongs to this one.
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                assert (await client.post("/auth/user")).status_code == 200
                # Paid once, however many sign-ins follow.
                assert (await client.post("/auth/user")).status_code == 200

        granted = await CreditTransaction.prisma().find_many(where={"userId": user_id})
        assert [(t.transactionKey, t.amount) for t in granted] == [
            (f"REWARD-{user_id}-{REWARDED_STEP}", REWARD_AMOUNT)
        ]
        onboarding = await get_user_onboarding(user_id)
        assert REWARDED_STEP in onboarding.rewardedFor
    finally:
        app.dependency_overrides.clear()
        await _cleanup(user_id)
