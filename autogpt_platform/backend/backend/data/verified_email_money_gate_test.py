"""Money needs an address its owner has proven.

A trial, a credit grant and a cash-out are refused for an account whose
address nobody has proven, and a grant held that way arrives once it is. Run
against the real database: the proof lives on the Better Auth identity, and
an in-process double for it would absorb every mutation to the gate.
"""

import asyncio
import contextlib
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, call, patch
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

from backend.api.features.onboarding.routes import router as onboarding_router
from backend.api.features.user.routes import router as user_router
from backend.data import onboarding as onboarding_module
from backend.data import subscription_trial_checkout as checkout_module
from backend.data.credit import UserCredit
from backend.data.onboarding import complete_onboarding_step, get_user_onboarding
from backend.data.onboarding_steps import OnboardingStep
from backend.data.subscription_checkout import SubscriptionCheckoutUnavailable
from backend.data.user import (
    EMAIL_NOT_VERIFIED_DETAIL,
    forget_user_email_verification,
    get_user_email_verification,
    require_verified_email,
)
from backend.util.background import spawn_background_task
from backend.util.exceptions import (
    DatabaseError,
    EmailNotVerifiedError,
    NotFoundError,
)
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
async def test_a_cash_out_asks_the_wallets_owner_for_the_proof(server: SpinTestServer):
    """An organization's personal wallet names its owner, whose money it is."""
    unproven = await _account(identity_verified=False)
    proven = await _account(identity_verified=True)
    try:
        with pytest.raises(EmailNotVerifiedError):
            await UserCredit(billing_user_id=unproven).top_up_refund(
                proven, "pi_absent", {}
            )
        with pytest.raises(NotFoundError):
            await UserCredit(billing_user_id=proven).top_up_refund(
                unproven, "pi_absent", {}
            )
    finally:
        await _cleanup(unproven)
        await _cleanup(proven)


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
            async with _signing_in(user_id) as (client, sweeps):
                assert (await client.post("/auth/user")).status_code == 200
                # Paid once, however many sign-ins follow.
                assert (await client.post("/auth/user")).status_code == 200
                # Each sign-in starts the sweep after it answers.
                assert len(sweeps) == 2
                await asyncio.wait_for(asyncio.gather(*sweeps), timeout=30)

        granted = await CreditTransaction.prisma().find_many(where={"userId": user_id})
        assert [(t.transactionKey, t.amount) for t in granted] == [
            (f"REWARD-{user_id}-{REWARDED_STEP}", REWARD_AMOUNT)
        ]
        onboarding = await get_user_onboarding(user_id)
        assert REWARDED_STEP in onboarding.rewardedFor
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_address_we_may_not_mail_still_passes_the_money_gate(
    server: SpinTestServer,
):
    """The gate asks ownership, not deliverability.

    `User.emailVerified` is the mail flag: a hard bounce, a spam complaint and
    an unsubscribe each clear it, nothing in the product sets it back, and the
    verification link writes the auth identity instead. Reading it here would
    refuse a refund of someone's own money for good.
    """
    user_id = await _account(identity_verified=True)
    try:
        await User.prisma().update(where={"id": user_id}, data={"emailVerified": False})
        # The mail question says no, as it should: we stop mailing a bounced
        # address. The money gate is a different question and says yes.
        assert (await get_user_email_verification(user_id)) is False
        await require_verified_email(user_id)
        # And through a real gate: NotFoundError is the lookup past it.
        with pytest.raises(NotFoundError):
            await UserCredit().top_up_refund(user_id, "pi_absent", {})
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_two_overlapping_holds_both_survive(server: SpinTestServer):
    """Each request reads the row before the other has written to it.

    Writing a list built from that row drops whichever hold landed first, and
    the sweep pays only what is recorded, so that reward can never arrive. Two
    calls from one row object are what the interleaving produces, with no
    barrier needed. Membership, not an exact list: the fast-path check above
    the write can let a duplicate through under overlap, which is harmless.
    """
    user_id = await _account(identity_verified=False)
    try:
        await UserOnboarding.prisma().create(
            data={"userId": user_id, "completedSteps": [], "rewardedFor": []}
        )
        stale = await UserOnboarding.prisma().find_unique_or_raise(
            where={"userId": user_id}
        )

        await onboarding_module._hold_reward(
            user_id, stale, OnboardingStep.MARKETPLACE_ADD_AGENT
        )
        await onboarding_module._hold_reward(
            user_id, stale, OnboardingStep.LIBRARY_RUN_AGENT
        )

        held = set((await get_user_onboarding(user_id)).heldRewards)
        assert OnboardingStep.MARKETPLACE_ADD_AGENT in held
        assert OnboardingStep.LIBRARY_RUN_AGENT in held
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_hold_that_lands_after_its_step_was_paid_is_dropped(
    server: SpinTestServer,
):
    """Two completions of one step can both read the address as unproven, and a
    sign-in can pay the first one's hold before the second lands. Sweeps skip a
    paid step, so a hold recorded then would read as owed for good."""
    user_id = await _account(identity_verified=False)
    try:
        await UserOnboarding.prisma().create(
            data={"userId": user_id, "completedSteps": [], "rewardedFor": []}
        )
        stale = await UserOnboarding.prisma().find_unique_or_raise(
            where={"userId": user_id}
        )
        await UserOnboarding.prisma().update(
            where={"userId": user_id},
            data={
                "completedSteps": [str(REWARDED_STEP)],
                "rewardedFor": [str(REWARDED_STEP)],
            },
        )

        await onboarding_module._hold_reward(user_id, stale, REWARDED_STEP)

        assert (await get_user_onboarding(user_id)).heldRewards == []
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_hold_recorded_while_a_payout_runs_is_kept(server: SpinTestServer):
    """Around verifying, a completion that read the address as unproven can hold
    its step while the sweep pays another. The sweep is held at the payout until
    that hold has landed, so its clearing write is the one that could drop it."""
    user_id = await _account(identity_verified=False)
    credit_model, no_notifications = _granting_credit_model()
    paying, release = asyncio.Event(), asyncio.Event()
    real_reward = UserCredit.onboarding_reward
    late_step = OnboardingStep.MARKETPLACE_ADD_AGENT

    async def pay_then_wait(self, *args, **kwargs):
        paid = await real_reward(self, *args, **kwargs)
        paying.set()
        async with asyncio.timeout(30):
            await release.wait()
        return paid

    try:
        with credit_model, no_notifications:
            await complete_onboarding_step(user_id, REWARDED_STEP)
            await AuthUser.prisma().update(
                where={"id": user_id}, data={"emailVerified": True}
            )
            forget_user_email_verification(user_id)
            with patch.object(UserCredit, "onboarding_reward", pay_then_wait):
                sweep = asyncio.create_task(
                    onboarding_module.grant_held_onboarding_rewards(user_id)
                )
                try:
                    await asyncio.wait_for(paying.wait(), timeout=30)
                    # The answer a request that read the proof before it landed.
                    with patch.object(
                        onboarding_module,
                        "user_proved_email",
                        AsyncMock(return_value=False),
                    ):
                        await complete_onboarding_step(user_id, late_step)
                    held = (await get_user_onboarding(user_id)).heldRewards
                    assert str(late_step) in held
                    release.set()
                    await asyncio.wait_for(sweep, timeout=30)
                finally:
                    release.set()
                    await _stop_sweeps([sweep])

        after = await get_user_onboarding(user_id)
        assert after.heldRewards == [str(late_step)]
        assert after.rewardedFor == [str(REWARDED_STEP)]
        granted = await CreditTransaction.prisma().find_many(where={"userId": user_id})
        assert [t.amount for t in granted] == [REWARD_AMOUNT]
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_sweep_pays_only_what_this_gate_held(server: SpinTestServer):
    """A step completed before it carried a reward is not a held grant.

    Such a row has the step in `completedSteps` and not in `rewardedFor`, the
    same shape a hold leaves, so a sweep that compares those two lists pays
    credit nobody earned under this rule to every account that signs in.
    """
    user_id = await _account(identity_verified=True)
    credit_model, no_notifications = _granting_credit_model()
    try:
        await UserOnboarding.prisma().create(
            data={
                "userId": user_id,
                "completedSteps": [str(REWARDED_STEP)],
                "rewardedFor": [],
                "heldRewards": [],
            }
        )
        with credit_model, no_notifications:
            await onboarding_module.grant_held_onboarding_rewards(user_id)

        assert (await CreditTransaction.prisma().count(where={"userId": user_id})) == 0
        onboarding = await get_user_onboarding(user_id)
        assert onboarding.rewardedFor == []
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_held_reward_is_recorded_then_paid_once_and_cleared(
    server: SpinTestServer,
):
    user_id = await _account(identity_verified=False)
    credit_model, no_notifications = _granting_credit_model()
    try:
        # Mail refused throughout, since that is the state the gate's own
        # question created: nothing in the pay path may consult it.
        await User.prisma().update(where={"id": user_id}, data={"emailVerified": False})
        with credit_model, no_notifications:
            await complete_onboarding_step(user_id, REWARDED_STEP)
            held = await get_user_onboarding(user_id)
            assert held.heldRewards == [str(REWARDED_STEP)]
            assert held.rewardedFor == []

            await AuthUser.prisma().update(
                where={"id": user_id}, data={"emailVerified": True}
            )
            forget_user_email_verification(user_id)
            await onboarding_module.grant_held_onboarding_rewards(user_id)
            # Cleared by the paying write, so a second sweep finds nothing.
            await onboarding_module.grant_held_onboarding_rewards(user_id)

        granted = await CreditTransaction.prisma().find_many(where={"userId": user_id})
        assert [t.amount for t in granted] == [REWARD_AMOUNT]
        paid = await get_user_onboarding(user_id)
        assert paid.rewardedFor == [str(REWARDED_STEP)]
        assert paid.heldRewards == []
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_wallet_is_told_a_reward_is_held_and_then_paid(
    server: SpinTestServer,
):
    """The wallet reads held rewards once, then on onboarding notices: a held
    completion must not be celebrated, and a payout must reach a page already
    open, or it shows the reward on hold until a reload."""
    user_id = await _account(identity_verified=False)
    credit_model, no_notifications = _granting_credit_model()
    notify = AsyncMock()
    try:
        with (
            credit_model,
            no_notifications,
            patch.object(onboarding_module, "_send_onboarding_notification", notify),
        ):
            await complete_onboarding_step(user_id, REWARDED_STEP)
            notify.assert_awaited_once_with(user_id, REWARDED_STEP, reward_held=True)

            # Every sign-in sweeps; one that pays nothing says nothing.
            await onboarding_module.grant_held_onboarding_rewards(user_id)
            assert notify.await_count == 1

            await AuthUser.prisma().update(
                where={"id": user_id}, data={"emailVerified": True}
            )
            forget_user_email_verification(user_id)
            await onboarding_module.grant_held_onboarding_rewards(user_id)
            await onboarding_module.grant_held_onboarding_rewards(user_id)

        assert notify.await_args_list[1:] == [
            call(user_id, REWARDED_STEP, event="reward_granted")
        ]
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "failing",
    [
        pytest.param("user_proved_email", id="the proof read"),
        pytest.param("get_user_credit_model", id="the payout"),
        pytest.param("_settle_hold", id="the record of the payout"),
    ],
)
async def test_a_reward_that_fails_is_held_and_the_completion_stands(
    server: SpinTestServer, failing: str
):
    """The run or delivery that completed the step is already accepted, so its
    caller must not fail, and the completed step is never rewarded again: only a
    hold gets the reward to its owner."""
    user_id = await _account(identity_verified=True)
    credit_model, no_notifications = _granting_credit_model()
    broken = AsyncMock(side_effect=DatabaseError("down"))
    try:
        with credit_model, no_notifications:
            with patch.object(onboarding_module, failing, broken):
                await complete_onboarding_step(user_id, REWARDED_STEP)
            broken.assert_awaited_once()
            owed = await get_user_onboarding(user_id)
            assert owed.completedSteps == [str(REWARDED_STEP)]
            assert owed.heldRewards == [str(REWARDED_STEP)]
            assert owed.rewardedFor == []

            await onboarding_module.grant_held_onboarding_rewards(user_id)

        granted = await CreditTransaction.prisma().find_many(where={"userId": user_id})
        assert [t.amount for t in granted] == [REWARD_AMOUNT]
        paid = await get_user_onboarding(user_id)
        assert paid.rewardedFor == [str(REWARDED_STEP)]
        assert paid.heldRewards == []
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_payout_that_fails_stays_held(server: SpinTestServer):
    """The hold is cleared by the write that pays, so a failed payout is owed
    still and the next sign-in tries again."""
    user_id = await _account(identity_verified=False)
    credit_model, no_notifications = _granting_credit_model()
    try:
        with credit_model, no_notifications:
            await complete_onboarding_step(user_id, REWARDED_STEP)
            await AuthUser.prisma().update(
                where={"id": user_id}, data={"emailVerified": True}
            )
            forget_user_email_verification(user_id)

            refusing = AsyncMock(side_effect=RuntimeError("credit service down"))
            with patch.object(UserCredit, "onboarding_reward", refusing):
                with pytest.raises(RuntimeError):
                    await onboarding_module.grant_held_onboarding_rewards(user_id)

            still_owed = await get_user_onboarding(user_id)
            assert still_owed.heldRewards == [str(REWARDED_STEP)]
            assert still_owed.rewardedFor == []

            await onboarding_module.grant_held_onboarding_rewards(user_id)

        granted = await CreditTransaction.prisma().find_many(where={"userId": user_id})
        assert [t.amount for t in granted] == [REWARD_AMOUNT]
        assert (await get_user_onboarding(user_id)).heldRewards == []
    finally:
        await _cleanup(user_id)


def test_the_refusal_sentence_is_the_one_the_frontend_matches():
    """`frontend/src/lib/auth/verified-email.ts` recognises the 428 by this
    exact sentence and offers a fresh link. Reword both or neither."""
    assert EMAIL_NOT_VERIFIED_DETAIL == "Verify your email address to continue."


@pytest.mark.asyncio(loop_scope="session")
async def test_a_sweep_cut_after_paying_is_finished_by_the_next_sign_in(
    server: SpinTestServer,
):
    """A shutdown can cancel the detached sweep between the payout and the
    write that clears the hold; the next sign-in must clear it, not pay again,
    and tell the wallet, which nobody has yet."""
    user_id = await _account(identity_verified=False)
    credit_model, no_notifications = _granting_credit_model()
    paid = asyncio.Event()
    notify = AsyncMock()
    real_reward = UserCredit.onboarding_reward

    async def pay_then_stall(self, *args, **kwargs):
        await real_reward(self, *args, **kwargs)
        paid.set()
        await asyncio.Event().wait()

    try:
        with (
            credit_model,
            no_notifications,
            patch.object(onboarding_module, "_send_onboarding_notification", notify),
        ):
            await complete_onboarding_step(user_id, REWARDED_STEP)
            await AuthUser.prisma().update(
                where={"id": user_id}, data={"emailVerified": True}
            )
            async with _signing_in(user_id) as (client, sweeps):
                with patch.object(UserCredit, "onboarding_reward", pay_then_stall):
                    try:
                        assert (await client.post("/auth/user")).status_code == 200
                        await asyncio.wait_for(paid.wait(), timeout=30)
                        sweeps[0].cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await sweeps[0]
                    finally:
                        await _stop_sweeps(sweeps)
                cut = await get_user_onboarding(user_id)
                assert cut.heldRewards == [str(REWARDED_STEP)]
                assert cut.rewardedFor == []

                assert (await client.post("/auth/user")).status_code == 200
                await asyncio.wait_for(sweeps[1], timeout=30)

        granted = await CreditTransaction.prisma().find_many(where={"userId": user_id})
        assert [t.amount for t in granted] == [REWARD_AMOUNT]
        assert notify.await_args_list[1:] == [
            call(user_id, REWARDED_STEP, event="reward_granted")
        ]
        finished = await get_user_onboarding(user_id)
        assert finished.heldRewards == []
        assert finished.rewardedFor == [str(REWARDED_STEP)]
    finally:
        await _cleanup(user_id)


_SIGN_IN = ("POST", "/auth/user")
_WALLET_OPEN = ("GET", "/onboarding")


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "requests",
    [
        pytest.param([_SIGN_IN, _SIGN_IN], id="two sign-ins"),
        pytest.param([_WALLET_OPEN, _WALLET_OPEN], id="two wallet opens"),
        pytest.param([_SIGN_IN, _WALLET_OPEN], id="a sign-in and a wallet open"),
    ],
)
async def test_two_sweeps_at_once_pay_a_held_reward_once(
    server: SpinTestServer, requests: list[tuple[str, str]]
):
    """Each request starts its own sweep and nothing serialises them, so both
    can read the hold as unpaid; the barrier keeps each at the payout until the
    other has arrived too. One payment, so the wallet celebrates once."""
    user_id = await _account(identity_verified=False)
    credit_model, no_notifications = _granting_credit_model()
    both_paying = asyncio.Barrier(2)
    arrived: list[str] = []
    notify = AsyncMock()
    real_reward = UserCredit.onboarding_reward

    async def pay_together(self, *args, **kwargs):
        async with asyncio.timeout(30):
            await both_paying.wait()
        arrived.append(user_id)
        return await real_reward(self, *args, **kwargs)

    try:
        with (
            credit_model,
            no_notifications,
            patch.object(onboarding_module, "_send_onboarding_notification", notify),
        ):
            await complete_onboarding_step(user_id, REWARDED_STEP)
            await AuthUser.prisma().update(
                where={"id": user_id}, data={"emailVerified": True}
            )
            async with _signing_in(user_id) as (client, sweeps):
                with patch.object(UserCredit, "onboarding_reward", pay_together):
                    try:
                        # A task group: a failed sign-in cancels and awaits the other.
                        async with asyncio.TaskGroup() as both:
                            sent = [
                                both.create_task(client.request(method, path))
                                for method, path in requests
                            ]
                        assert [s.result().status_code for s in sent] == [200, 200]
                        await asyncio.wait_for(asyncio.gather(*sweeps), timeout=60)
                    finally:
                        await _stop_sweeps(sweeps)

        assert len(arrived) == 2, "the two sweeps never reached the payout together"
        assert notify.await_args_list[1:] == [
            call(user_id, REWARDED_STEP, event="reward_granted")
        ]
        granted = await CreditTransaction.prisma().find_many(where={"userId": user_id})
        assert [t.amount for t in granted] == [REWARD_AMOUNT]
        paid = await get_user_onboarding(user_id)
        assert paid.heldRewards == []
        assert paid.rewardedFor == [str(REWARDED_STEP)]
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("identity_verified", [True, False])
async def test_a_trial_with_no_onboarding_credit_leaves_nothing_owed(
    server: SpinTestServer, identity_verified: bool
):
    """An offer may set its onboarding credit to zero: completing the wizard on
    it pays nothing and holds nothing."""
    user_id = await _account(identity_verified=identity_verified)
    credit_model, no_notifications = _granting_credit_model()
    try:
        with credit_model, no_notifications, _consumed_trial(onboarding_credit=0):
            await complete_onboarding_step(user_id, OnboardingStep.ONBOARDING_COMPLETE)

        granted = await CreditTransaction.prisma().find_many(where={"userId": user_id})
        assert granted == []
        onboarding = await get_user_onboarding(user_id)
        assert onboarding.heldRewards == []
        assert onboarding.rewardedFor == []
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_hold_worth_nothing_is_cleared_without_a_grant(server: SpinTestServer):
    """Held before the trial, swept after it: with zero credit due there is no
    ledger row and nothing to celebrate, but the wallet must not say "On hold"."""
    user_id = await _account(identity_verified=False)
    credit_model, no_notifications = _granting_credit_model()
    notify = AsyncMock()
    try:
        with (
            credit_model,
            no_notifications,
            patch.object(onboarding_module, "_send_onboarding_notification", notify),
        ):
            await complete_onboarding_step(user_id, OnboardingStep.ONBOARDING_COMPLETE)
            held = await get_user_onboarding(user_id)
            assert held.heldRewards == [str(OnboardingStep.ONBOARDING_COMPLETE)]

            await AuthUser.prisma().update(
                where={"id": user_id}, data={"emailVerified": True}
            )
            forget_user_email_verification(user_id)
            with _consumed_trial(onboarding_credit=0):
                await onboarding_module.grant_held_onboarding_rewards(user_id)

        assert notify.await_count == 1, "only the completion is announced"
        granted = await CreditTransaction.prisma().find_many(where={"userId": user_id})
        assert granted == []
        swept = await get_user_onboarding(user_id)
        assert swept.heldRewards == []
        assert swept.rewardedFor == []
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_opening_the_wallet_pays_a_reward_held_before_the_address_was_proven(
    server: SpinTestServer,
):
    """A link opened on another device never signs this one in, and the refusal
    just read is cached: the wallet's own read has to look again."""
    user_id = await _account(identity_verified=False)
    credit_model, no_notifications = _granting_credit_model()
    try:
        with credit_model, no_notifications:
            async with _signing_in(user_id) as (client, sweeps):
                assert (await client.get("/onboarding")).status_code == 200
                assert sweeps == [], "nothing is held, so nothing is swept"

                await complete_onboarding_step(user_id, REWARDED_STEP)
                await AuthUser.prisma().update(
                    where={"id": user_id}, data={"emailVerified": True}
                )
                read = await client.get("/onboarding")
                assert read.json()["heldRewards"] == [str(REWARDED_STEP)]
                await asyncio.wait_for(sweeps[0], timeout=30)

        granted = await CreditTransaction.prisma().find_many(where={"userId": user_id})
        assert [t.amount for t in granted] == [REWARD_AMOUNT]
        assert (await get_user_onboarding(user_id)).heldRewards == []
    finally:
        await _cleanup(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_wallets_read_neither_waits_for_the_sweep_nor_fails_with_it(
    server: SpinTestServer, caplog: pytest.LogCaptureFixture
):
    user_id = await _account(identity_verified=False)
    credit_model, no_notifications = _granting_credit_model()
    release = asyncio.Event()

    async def stall_then_fail(self, *args, **kwargs):
        await release.wait()
        raise RuntimeError("credit service down")

    try:
        with credit_model, no_notifications:
            await complete_onboarding_step(user_id, REWARDED_STEP)
            await AuthUser.prisma().update(
                where={"id": user_id}, data={"emailVerified": True}
            )
            async with _signing_in(user_id) as (client, sweeps):
                with patch.object(UserCredit, "onboarding_reward", stall_then_fail):
                    read = await asyncio.wait_for(client.get("/onboarding"), timeout=30)
                    assert read.status_code == 200
                    assert not sweeps[0].done()
                    release.set()
                    await asyncio.wait_for(sweeps[0], timeout=30)
        failures = [r for r in caplog.records if "held rewards" in r.getMessage()]
        assert [r.levelname for r in failures] == ["ERROR"]
        owed = await get_user_onboarding(user_id)
        assert owed.heldRewards == [str(REWARDED_STEP)]
    finally:
        await _cleanup(user_id)


def _consumed_trial(*, onboarding_credit: int):
    trial = SimpleNamespace(
        consumed_at=datetime.now(timezone.utc),
        offer=SimpleNamespace(onboarding_credit_amount=onboarding_credit),
    )
    return patch.object(
        onboarding_module, "get_subscription_trial", AsyncMock(return_value=trial)
    )


@contextlib.asynccontextmanager
async def _signing_in(user_id: str):
    """A client of this user's, and the sweeps its requests start."""
    app = fastapi.FastAPI()
    app.include_router(user_router)
    app.include_router(onboarding_router)
    app.dependency_overrides[get_jwt_payload] = lambda: {
        "sub": user_id,
        "email": f"{user_id}@example.com",
        "role": "user",
    }
    sweeps: list[asyncio.Task] = []

    def spawn(coro, *, name: str) -> asyncio.Task:
        sweeps.append(spawn_background_task(coro, name=name))
        return sweeps[-1]

    with (
        patch.object(onboarding_module, "spawn_background_task", side_effect=spawn),
        # A new account's sign-in also starts this, outside spawn_background_task,
        # so it could still be reading when the account is deleted.
        patch("backend.data.tally.populate_understanding_from_tally", AsyncMock()),
    ):
        try:
            # Not TestClient: it runs the app on its own event loop, and the
            # shared Prisma client belongs to this one.
            async with AsyncClient(
                transport=ASGITransport(app=app), base_url="http://test"
            ) as client:
                yield client, sweeps
        finally:
            await _stop_sweeps(sweeps)


async def _stop_sweeps(sweeps: list[asyncio.Task]) -> None:
    """Stop sweeps a failing test left running, inside the patches they run
    under and before the account's cleanup; a finished sweep is untouched."""
    for sweep in sweeps:
        sweep.cancel()
    await asyncio.gather(*sweeps, return_exceptions=True)
