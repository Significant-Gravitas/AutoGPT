import asyncio
import logging
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, Optional
from zoneinfo import ZoneInfo

import prisma
import pydantic
from prisma.models import UserOnboarding
from prisma.types import (
    UserOnboardingCreateInput,
    UserOnboardingUpdateInput,
    UserOnboardingWhereInput,
)

from backend.api.features.store.model import StoreAgentDetails
from backend.api.model import OnboardingNotificationPayload
from backend.data.credit import get_user_credit_model
from backend.data.db import transaction
from backend.data.notification_bus import (
    AsyncRedisNotificationEventBus,
    NotificationEvent,
)
from backend.data.onboarding_role import OnboardingRole
from backend.data.onboarding_steps import (
    FrontendOnboardingStep as FrontendOnboardingStep,
)
from backend.data.onboarding_steps import OnboardingStep
from backend.data.onboarding_wizard import (
    OnboardingWizardConflict,
    OnboardingWizardProgress,
)
from backend.data.subscription_trial import get_subscription_trial
from backend.data.user import (
    forget_user_email_verification,
    get_user_by_id,
    user_proved_email,
)
from backend.util.background import spawn_background_task
from backend.util.json import SafeJson
from backend.util.product_analytics import (
    set_onboarding_reply_step,
    track_onboarding_completed,
)
from backend.util.timezone_utils import get_user_timezone_or_utc

# Mapping from user reason id to categories to search for when choosing agent to show
REASON_MAPPING: dict[str, list[str]] = {
    "content_marketing": ["writing", "marketing", "creative"],
    "business_workflow_automation": ["business", "productivity"],
    "data_research": ["data", "research"],
    "ai_innovation": ["development", "research"],
    "personal_productivity": ["personal", "productivity"],
}
POINTS_AGENT_COUNT = 50  # Number of agents to calculate points for

# The wizard steps the user replies on, and what ``replyStepShown`` calls each:
# the onboarding interview, or the brain dump in its place.
REPLY_STEPS_SHOWN: dict[str, str] = {
    "interview": "interview",
    "painPoints": "brain_dump",
}
REPLY_STEP_WRITE_TIMEOUT_S = 5.0

logger = logging.getLogger(__name__)

# OnboardingStep and FrontendOnboardingStep are imported from
# backend.data.onboarding_steps and remain importable from this module for
# backwards compatibility (`from backend.data.onboarding import OnboardingStep`).


class UserOnboardingUpdate(pydantic.BaseModel):
    wizardProgress: OnboardingWizardProgress | None = None
    wizardRevision: int | None = pydantic.Field(default=None, ge=0, strict=True)
    wizardUserId: str | None = pydantic.Field(
        default=None, min_length=1, max_length=128, strict=True
    )
    # The wizard tab sending the draft, and the draft's number in that tab. A
    # client that sends neither is checked by revision alone.
    wizardWriterId: str | None = pydantic.Field(
        default=None,
        min_length=1,
        max_length=64,
        strict=True,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    wizardWriteSeq: int | None = pydantic.Field(
        default=None, ge=1, le=2_147_483_647, strict=True
    )
    walletShown: Optional[bool] = None
    # Typed enum so the PATCH endpoint validates step names at the boundary
    # (invalid values get a 422 instead of being stored and then 500-ing reads,
    # which type `notified` as list[OnboardingStep]). The API merges this with
    # the existing column rather than treating it as authoritative.
    notified: Optional[list[OnboardingStep]] = None
    usageReason: Optional[str] = None
    integrations: Optional[list[str]] = None
    otherIntegrations: Optional[str] = None
    selectedStoreListingVersionId: Optional[str] = None
    agentInput: Optional[dict[str, Any]] = None
    onboardingAgentExecutionId: Optional[str] = None

    @pydantic.model_validator(mode="after")
    def require_wizard_revision(self) -> "UserOnboardingUpdate":
        if "wizardProgress" in self.model_fields_set and self.wizardRevision is None:
            raise ValueError("wizardRevision is required when saving wizardProgress")
        if "wizardProgress" in self.model_fields_set and self.wizardUserId is None:
            raise ValueError("wizardUserId is required when saving wizardProgress")
        if (self.wizardWriterId is None) != (self.wizardWriteSeq is None):
            raise ValueError("wizardWriterId and wizardWriteSeq are sent together")
        return self


async def get_user_onboarding(user_id: str) -> UserOnboarding:
    """Read a user's onboarding state, creating nothing.

    A user with no row yet gets an unsaved all-defaults one, so this works
    before the ``User`` row exists. Write paths use ``ensure_user_onboarding``.
    """
    onboarding = await UserOnboarding.prisma().find_unique(where={"userId": user_id})
    return onboarding or _default_user_onboarding(user_id)


async def ensure_user_onboarding(user_id: str) -> UserOnboarding:
    """Read a user's onboarding state, creating the row if it is missing.

    For write paths, which follow up with an ``update`` that has nothing to
    target otherwise. Unlike the read above this does require a provisioned
    ``User``, which is correct: there is no onboarding progress to record for
    an account the platform does not have. Two first writes at once both
    get the row one of them created.
    """
    try:
        return await UserOnboarding.prisma().upsert(
            where={"userId": user_id},
            data={
                "create": UserOnboardingCreateInput(userId=user_id),
                "update": {},
            },
        )
    except prisma.errors.UniqueViolationError:
        created = await UserOnboarding.prisma().find_unique(where={"userId": user_id})
        if created is None:
            raise
        return created


async def claim_onboarding_interview_session_id(user_id: str, candidate: str) -> str:
    """Record *candidate* as the session of *user_id*'s onboarding interview,
    unless one is recorded already, and return the one that is.

    The update only fills an empty column, in one statement, so when two
    first opens race, one id is stored and both return it.
    """
    await ensure_user_onboarding(user_id)
    claimed = await UserOnboarding.prisma().update_many(
        where={"userId": user_id, "interviewSessionId": None},
        data={"interviewSessionId": candidate},
    )
    if claimed:
        return candidate
    stored = await get_onboarding_interview_session_id(user_id)
    if stored is None:
        raise RuntimeError(f"No onboarding interview recorded for user {user_id}")
    return stored


async def reclaim_onboarding_interview_session_id(
    user_id: str, stale: str, candidate: str
) -> str:
    """Record *candidate* in place of *stale*, an id that no longer names an
    interview, and return the id recorded now.

    Only replaces *stale* itself, in one statement, so when two requests
    replace it at once one id is kept and both return it.
    """
    replaced = await UserOnboarding.prisma().update_many(
        where={"userId": user_id, "interviewSessionId": stale},
        data={"interviewSessionId": candidate},
    )
    if replaced:
        return candidate
    current = await get_onboarding_interview_session_id(user_id)
    if current is None:
        return await claim_onboarding_interview_session_id(user_id, candidate)
    return current


async def forget_onboarding_interview_session(session_id: str) -> None:
    """Forget *session_id* as anyone's onboarding interview, once its session
    is deleted, so the next start opens a new interview and a new take.

    Clears the column only while it still holds *session_id*.
    """
    await UserOnboarding.prisma().update_many(
        where={"interviewSessionId": session_id},
        data={"interviewSessionId": None},
    )


async def get_onboarding_interview_session_id(user_id: str) -> str | None:
    """The session of *user_id*'s onboarding interview, if one was opened."""
    onboarding = await UserOnboarding.prisma().find_unique(where={"userId": user_id})
    return onboarding.interviewSessionId if onboarding else None


async def record_onboarding_voice_call(user_id: str, call_id: str) -> str | None:
    """Record *call_id* as *user_id*'s latest onboarding voice call. Returns
    the call it replaced there, or None."""
    onboarding = await ensure_user_onboarding(user_id)
    await UserOnboarding.prisma().update(
        where={"userId": user_id}, data={"voiceCallId": call_id}
    )
    replaced = onboarding.voiceCallId
    return replaced if replaced != call_id else None


async def get_onboarding_voice_call_id(user_id: str) -> str | None:
    """*user_id*'s latest onboarding voice call, if they started one."""
    onboarding = await UserOnboarding.prisma().find_unique(where={"userId": user_id})
    return onboarding.voiceCallId if onboarding else None


async def record_onboarding_voice_interview_call(user_id: str, call_id: str) -> None:
    """Record *call_id* as the voice call whose words became *user_id*'s
    onboarding interview's take."""
    await ensure_user_onboarding(user_id)
    await UserOnboarding.prisma().update(
        where={"userId": user_id}, data={"voiceInterviewCallId": call_id}
    )


async def get_onboarding_voice_interview_call_id(user_id: str) -> str | None:
    """The voice call whose words became *user_id*'s onboarding interview's
    take, if one did."""
    onboarding = await UserOnboarding.prisma().find_unique(where={"userId": user_id})
    return onboarding.voiceInterviewCallId if onboarding else None


async def forget_onboarding_voice_calls(
    user_id: str, *, latest: str | None, taken: str | None
) -> None:
    """Forget *user_id*'s voice calls on their onboarding row, for an
    interview started over: *latest* as their latest call and *taken* as the
    call that took their interview. Each column is cleared only while it
    still holds the id read, so a call recorded meanwhile is kept."""
    if latest is not None:
        await UserOnboarding.prisma().update_many(
            where={"userId": user_id, "voiceCallId": latest},
            data={"voiceCallId": None},
        )
    if taken is not None:
        await UserOnboarding.prisma().update_many(
            where={"userId": user_id, "voiceInterviewCallId": taken},
            data={"voiceInterviewCallId": None},
        )


def _default_user_onboarding(user_id: str) -> UserOnboarding:
    """An unsaved row mirroring the column defaults in ``schema.prisma``.

    ``id``/``createdAt`` are placeholders: the API model this is serialized
    through exposes neither, so they never reach a client.
    """
    return UserOnboarding(
        id="",
        createdAt=datetime.now(timezone.utc),
        completedSteps=[],
        walletShown=False,
        notified=[],
        rewardedFor=[],
        heldRewards=[],
        integrations=[],
        agentRuns=0,
        consecutiveRunDays=0,
        wizardRevision=0,
        userId=user_id,
    )


async def reset_user_onboarding(user_id: str):
    return await UserOnboarding.prisma().upsert(
        where={"userId": user_id},
        data={
            "create": UserOnboardingCreateInput(userId=user_id),
            "update": {
                "completedSteps": [],
                # Prisma refuses a bare None for a Json column.
                "wizardProgress": SafeJson(None),
                "wizardRevision": {"increment": 1},
                # No tab wrote this revision, so none may save over it.
                "wizardWriterId": None,
                "wizardWriteSeq": None,
                # Kept from the draft at the role step, so it goes with it.
                "role": None,
                "roleOther": None,
                "walletShown": False,
                "notified": [],
                "usageReason": None,
                "integrations": [],
                "otherIntegrations": None,
                "selectedStoreListingVersionId": None,
                "agentInput": prisma.Json({}),
                "onboardingAgentExecutionId": None,
                "agentRuns": 0,
                "lastRunAt": None,
                "consecutiveRunDays": 0,
            },
        },
    )


async def update_user_onboarding(user_id: str, data: UserOnboardingUpdate):
    if "wizardProgress" in data.model_fields_set and data.wizardUserId != user_id:
        raise OnboardingWizardConflict()
    update: UserOnboardingUpdateInput = {}
    # A write path: the draft save below is a conditional update, which has no
    # row to match for a user whose first write this is.
    onboarding = await ensure_user_onboarding(user_id)
    if data.walletShown:
        update["walletShown"] = data.walletShown
    if data.notified is not None:
        # str(step): persist plain str so the merge with the stored str[] column
        # stays list[str]. str() works whether the value is an OnboardingStep
        # (StrEnum) or already a plain str, so it can't AttributeError.
        update["notified"] = list(
            set(onboarding.notified + [str(step) for step in data.notified])
        )
    if data.usageReason is not None:
        update["usageReason"] = data.usageReason
    if data.integrations is not None:
        update["integrations"] = data.integrations
    if data.otherIntegrations is not None:
        update["otherIntegrations"] = data.otherIntegrations
    if data.selectedStoreListingVersionId is not None:
        update["selectedStoreListingVersionId"] = data.selectedStoreListingVersionId
    if data.agentInput is not None:
        update["agentInput"] = SafeJson(data.agentInput)
    if data.onboardingAgentExecutionId is not None:
        update["onboardingAgentExecutionId"] = data.onboardingAgentExecutionId
    if "wizardProgress" in data.model_fields_set:
        update["wizardProgress"] = SafeJson(
            data.wizardProgress.model_dump(mode="json")
            if data.wizardProgress is not None
            else None
        )
        # The answered role is kept in the same revision-checked write as the
        # draft, so a stale draft can never leave its role over a newer one.
        if data.wizardProgress is not None and (
            role := OnboardingRole.from_wizard(data.wizardProgress)
        ):
            update["role"] = role.choice
            update["roleOther"] = role.other
        saved = await _save_wizard_progress(user_id, data, update)
        shown = (
            REPLY_STEPS_SHOWN.get(data.wizardProgress.currentStep)
            if data.wizardProgress is not None
            else None
        )
        if shown is not None and onboarding.replyStepShown is None:
            await _record_reply_step_shown(user_id, shown)
        return saved

    return await UserOnboarding.prisma().upsert(
        where={"userId": user_id},
        data={
            "create": {"userId": user_id, **update},
            "update": update,
        },
    )


async def _save_wizard_progress(
    user_id: str, data: UserOnboardingUpdate, update: UserOnboardingUpdateInput
) -> UserOnboarding:
    """Save the draft over the revision its tab last read, or over saves that
    tab made since. A tab can stop waiting for a save that still lands, and
    then sends its next save from the revision before it; that save must not
    be refused for the tab's own. A lower number from the same tab is an
    older save arriving late, refused so it can't replace a newer one. Any
    other tab's save in between changes the stored writer, so this tab's
    save is refused."""
    revision = data.wizardRevision
    if revision is None:
        raise ValueError("wizardRevision is required when saving wizardProgress")
    saves_over: list[UserOnboardingWhereInput] = [{"wizardRevision": revision}]
    if data.wizardWriterId is not None and data.wizardWriteSeq is not None:
        saves_over.append(
            {
                "wizardWriterId": data.wizardWriterId,
                "wizardWriteSeq": {"lte": data.wizardWriteSeq},
            }
        )
    where: UserOnboardingWhereInput = {"userId": user_id, "OR": saves_over}
    async with transaction() as tx:
        changed = await tx.useronboarding.update_many(
            where=where,
            data={
                **update,
                "wizardRevision": {"increment": 1},
                "wizardWriterId": data.wizardWriterId,
                "wizardWriteSeq": data.wizardWriteSeq,
            },
        )
        if changed != 1:
            raise OnboardingWizardConflict()
        return await tx.useronboarding.find_unique_or_raise(where={"userId": user_id})


# What each rewarded step grants. One map, because the held-grant sweep below
# pays from the same set: a step rewarded here but missing there never arrives.
_STEP_REWARDS: dict[OnboardingStep, int] = {
    # The wizard fires ONBOARDING_COMPLETE on completion; this is the grant
    # backing the wallet's "Complete onboarding" task ($3).
    OnboardingStep.ONBOARDING_COMPLETE: 300,
    OnboardingStep.AGENT_NEW_RUN: 300,
    OnboardingStep.MARKETPLACE_ADD_AGENT: 100,
    OnboardingStep.LIBRARY_RUN_AGENT: 100,
    OnboardingStep.SCHEDULE_AGENT: 100,
    OnboardingStep.RUN_3_DAYS: 100,
    OnboardingStep.TRIGGER_WEBHOOK: 100,
    OnboardingStep.RUN_14_DAYS: 100,
    OnboardingStep.RUN_AGENTS_100: 100,
}


# A miss means another write landed in between; the payout is keyed per step, so
# a retry pays nothing twice.
_RECORD_PAID_ATTEMPTS = 5


def start_held_rewards_sweep(user_id: str) -> None:
    """Pay what is held after the request: a sweep that keeps failing must not
    fail or slow the sign-in or page read that started it."""
    spawn_background_task(_sweep_held_rewards(user_id), name="grant-held-rewards")


async def _sweep_held_rewards(user_id: str) -> None:
    try:
        # The address may have been proven since a refusal was cached.
        forget_user_email_verification(user_id)
        await grant_held_onboarding_rewards(user_id)
    except Exception:
        # Not spawn_background_task's warning: Sentry raises an event only at
        # ERROR, and a grant that never arrives has no other alarm.
        logger.exception(f"Failed to grant {user_id}'s held rewards")


async def grant_held_onboarding_rewards(user_id: str) -> None:
    """Grant the rewards this gate held while the address was unproven.

    Pays `heldRewards` and nothing else. A step missing from `rewardedFor` is
    NOT evidence of a hold: a step completed before it carried a reward is in
    that state too, and paying those would hand out credit nobody earned under
    this rule. Runs at every sign-in, the verification link's return included,
    and when a page reads an onboarding with something held.
    """
    onboarding = await UserOnboarding.prisma().find_unique(where={"userId": user_id})
    if onboarding is None:
        return
    for step in list(onboarding.heldRewards):
        if step not in _STEP_REWARDS:
            continue
        # Re-read per step: `_reward_user` writes both lists from the row it is
        # given, so a second grant off the first row would drop the first.
        current = await UserOnboarding.prisma().find_unique_or_raise(
            where={"userId": user_id}
        )
        paid_step = OnboardingStep(step)
        if await _reward_user(user_id, current, paid_step) == "paid":
            # A page that read the hold before this sweep shows it until told.
            await _send_onboarding_notification(
                user_id, paid_step, event="reward_granted"
            )


async def _record_reply_step_shown(user_id: str, shown: str) -> None:
    """Record which reply step the wizard showed the user, unless one is
    recorded already: the first save naming either step wins. Made once the
    save it rides on went through, bounded, and never raised, so it cannot
    fail or hold up that save.

    The write that sets it also sets the person property
    ``onboarding_reply_step`` in PostHog, the same way: browser events wait
    on consent, so the server's marker is the one the comparison can use."""
    try:
        async with asyncio.timeout(REPLY_STEP_WRITE_TIMEOUT_S):
            recorded = await UserOnboarding.prisma().update_many(
                where={"userId": user_id, "replyStepShown": None},
                data={
                    "replyStepShown": shown,
                    "replyStepShownAt": datetime.now(timezone.utc),
                },
            )
    except Exception as exc:
        logger.warning(
            f"Onboarding reply step not recorded for user {user_id}: "
            f"{type(exc).__name__}"
        )
        return
    if not recorded:
        return
    try:
        set_onboarding_reply_step(user_id=user_id, step=shown)
    except Exception as exc:
        logger.warning(
            f"Onboarding reply step not sent for user {user_id}: "
            f"{type(exc).__name__}"
        )


async def _reward_user(
    user_id: str, onboarding: UserOnboarding, step: OnboardingStep
) -> Literal["paid", "held"] | None:
    """Internal grant: callers must derive user_id from authenticated identity
    or a verified webhook's stored owner, never an untrusted request field."""
    reward = _STEP_REWARDS.get(step, 0)
    if reward == 0:
        return None

    if step == OnboardingStep.ONBOARDING_COMPLETE:
        trial = await get_subscription_trial(user_id)
        if trial and trial.consumed_at:
            reward = trial.offer.onboarding_credit_amount

    # Skip if already rewarded
    if step in onboarding.rewardedFor:
        return None

    # A trial's offer can set its onboarding credit to zero.
    if reward == 0:
        await _settle_hold(user_id, onboarding, step, paid=False)
        return None

    if not await user_proved_email(user_id):
        await _hold_reward(user_id, onboarding, step)
        return "held"

    user_credit_model = await get_user_credit_model(user_id)
    await user_credit_model.onboarding_reward(user_id, reward, step)
    # Whoever records the payment announces it, once, whichever of two
    # overlapping sweeps or a cut one before them wrote the ledger row.
    recorded = await _settle_hold(user_id, onboarding, step, paid=True)
    return "paid" if recorded else None


async def _settle_hold(
    user_id: str, onboarding: UserOnboarding, step: OnboardingStep, *, paid: bool
) -> bool:
    """Take the step off `heldRewards`, and onto `rewardedFor` if it was paid,
    writing only over the lists it read, so a hold pushed meanwhile is kept.
    False if another call had settled it already."""
    for _ in range(_RECORD_PAID_ATTEMPTS):
        held = str(step) in onboarding.heldRewards
        if not held and (not paid or str(step) in onboarding.rewardedFor):
            return False
        written = await UserOnboarding.prisma().update_many(
            where={
                "userId": user_id,
                "rewardedFor": {"equals": onboarding.rewardedFor},
                "heldRewards": {"equals": onboarding.heldRewards},
            },
            data={
                # str(step): persist a plain str (consistent with
                # update_user_onboarding); robust whether step is a StrEnum or a str.
                "rewardedFor": list(
                    set(onboarding.rewardedFor + ([str(step)] if paid else []))
                ),
                "heldRewards": [s for s in onboarding.heldRewards if s != str(step)],
            },
        )
        if written:
            return True
        onboarding = await UserOnboarding.prisma().find_unique_or_raise(
            where={"userId": user_id}
        )
    raise RuntimeError(
        f"Onboarding reward {step} of user {user_id} settled but not recorded: "
        "the row kept changing"
    )


async def _hold_reward(
    user_id: str, onboarding: UserOnboarding, step: OnboardingStep
) -> None:
    """Record that this step's reward is owed, for the sweep above to pay.

    Pushes rather than writing a list built from `onboarding`: two requests
    holding different steps each read a row without the other's, and a list
    write would drop one for good, since the sweep pays only what is recorded.
    The membership check above is a fast path, so overlap can leave a duplicate;
    the paying write filters every copy and `rewardedFor` guards a second sweep.
    """
    if str(step) in onboarding.heldRewards:
        return
    # Read at write time: a sign-in can pay the step after `onboarding` was read,
    # and sweeps skip a paid step, so a hold pushed then would never clear.
    await UserOnboarding.prisma().update_many(
        where={"userId": user_id, "NOT": [{"rewardedFor": {"has": str(step)}}]},
        data={"heldRewards": {"push": str(step)}},
    )


async def complete_onboarding_step(user_id: str, step: OnboardingStep):
    """
    Completes the specified onboarding step for the user if not already completed.
    """
    onboarding = await ensure_user_onboarding(user_id)
    if step not in onboarding.completedSteps:
        await UserOnboarding.prisma().update(
            where={"userId": user_id},
            data={
                # str(step): persist a plain str (see update_user_onboarding);
                # robust whether step is a StrEnum or a str.
                "completedSteps": list(set(onboarding.completedSteps + [str(step)])),
            },
        )
        if step == OnboardingStep.ONBOARDING_COMPLETE:
            track_onboarding_completed(user_id=user_id)
        outcome = await _reward_or_hold(user_id, onboarding, step)
        await _send_onboarding_notification(
            user_id, step, reward_held=outcome == "held"
        )


async def _reward_or_hold(
    user_id: str, onboarding: UserOnboarding, step: OnboardingStep
) -> Literal["paid", "held"] | None:
    """Never raises: the run or delivery that completed the step is already
    accepted, and a completed step gets no second try, only the sweep's."""
    try:
        return await _reward_user(user_id, onboarding, step)
    except Exception:
        logger.exception(
            f"Onboarding reward {step} for user {user_id} failed, holding it"
        )
    try:
        await _hold_reward(user_id, onboarding, step)
    except Exception:
        logger.exception(
            f"Onboarding reward {step} for user {user_id} is NOT held: "
            "unless the ledger has it, it was lost"
        )
        return None
    return "held"


async def _send_onboarding_notification(
    user_id: str,
    step: OnboardingStep | None,
    event: str = "step_completed",
    reward_held: bool = False,
):
    """
    Sends an onboarding notification to the user.
    """
    payload = OnboardingNotificationPayload(
        type="onboarding",
        event=event,
        step=step,
        reward_held=reward_held,
    )
    await AsyncRedisNotificationEventBus().publish(
        NotificationEvent(user_id=user_id, payload=payload)
    )


def _clean_and_split(text: str) -> list[str]:
    """
    Removes all special characters from a string, truncates it to 100 characters,
    and splits it by whitespace and commas.

    Args:
        text (str): The input string.

    Returns:
        list[str]: A list of cleaned words.
    """
    # Remove all special characters (keep only alphanumeric and whitespace)
    cleaned_text = re.sub(r"[^a-zA-Z0-9\s,]", "", text.strip()[:100])

    # Split by whitespace and commas
    words = re.split(r"[\s,]+", cleaned_text)

    # Remove empty strings from the list
    words = [word.lower() for word in words if word]

    return words


def _calculate_points(
    agent: prisma.models.StoreAgent,
    categories: list[str],
    custom: list[str],
    integrations: list[str],
) -> int:
    """
    Calculates the total points for an agent based on the specified criteria.

    Args:
        agent: The agent object.
        categories (list[str]): List of categories to match.
        words (list[str]): List of words to match in the description.

    Returns:
        int: Total points for the agent.
    """
    points = 0

    # 1. Category Matches
    matched_categories = sum(
        1 for category in categories if category in agent.categories
    )
    points += matched_categories * 100

    # 2. Description Word Matches
    description_words = agent.description.split()  # Split description into words
    matched_words = sum(1 for word in custom if word in description_words)
    points += matched_words * 100

    matched_words = sum(1 for word in integrations if word in description_words)
    points += matched_words * 50

    # 3. Featured Bonus
    if agent.featured:
        points += 50

    # 4. Rating Bonus
    points += agent.rating * 10

    # 5. Runs Bonus
    runs_points = min(agent.runs / 1000 * 100, 100)  # Cap at 100 points
    points += runs_points

    return int(points)


def _normalize_datetime(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _calculate_consecutive_run_days(
    last_run_at: datetime | None, current_consecutive_days: int, user_timezone: str
) -> tuple[datetime, int]:
    tz = ZoneInfo(user_timezone)
    local_now = datetime.now(tz)
    normalized_last_run = _normalize_datetime(last_run_at)

    if normalized_last_run is None:
        return local_now.astimezone(timezone.utc), 1

    last_run_local = normalized_last_run.astimezone(tz)
    last_run_date = last_run_local.date()
    today = local_now.date()

    if last_run_date == today:
        return local_now.astimezone(timezone.utc), current_consecutive_days

    if last_run_date == today - timedelta(days=1):
        return local_now.astimezone(timezone.utc), current_consecutive_days + 1

    return local_now.astimezone(timezone.utc), 1


def _get_run_milestone_steps(
    new_run_count: int, consecutive_days: int
) -> list[OnboardingStep]:
    milestones: list[OnboardingStep] = []
    if new_run_count >= 100:
        milestones.append(OnboardingStep.RUN_AGENTS_100)
    if consecutive_days >= 3:
        milestones.append(OnboardingStep.RUN_3_DAYS)
    if consecutive_days >= 14:
        milestones.append(OnboardingStep.RUN_14_DAYS)
    return milestones


async def _get_user_timezone(user_id: str) -> str:
    user = await get_user_by_id(user_id)
    return get_user_timezone_or_utc(user.timezone if user else None)


async def increment_onboarding_runs(user_id: str):
    """
    Increment a user's run counters and trigger any onboarding milestones.
    """
    user_timezone = await _get_user_timezone(user_id)
    onboarding = await ensure_user_onboarding(user_id)
    new_run_count = onboarding.agentRuns + 1
    last_run_at, consecutive_run_days = _calculate_consecutive_run_days(
        onboarding.lastRunAt, onboarding.consecutiveRunDays, user_timezone
    )

    await UserOnboarding.prisma().update(
        where={"userId": user_id},
        data={
            "agentRuns": {"increment": 1},
            "lastRunAt": last_run_at,
            "consecutiveRunDays": consecutive_run_days,
        },
    )

    milestones = _get_run_milestone_steps(new_run_count, consecutive_run_days)
    new_steps = [step for step in milestones if step not in onboarding.completedSteps]

    for step in new_steps:
        await complete_onboarding_step(user_id, step)
    # Send progress notification if no steps were completed, so client refetches onboarding state
    if not new_steps:
        await _send_onboarding_notification(user_id, None, event="increment_runs")


async def get_recommended_agents(user_id: str) -> list[StoreAgentDetails]:
    user_onboarding = await get_user_onboarding(user_id)
    categories = REASON_MAPPING.get(user_onboarding.usageReason or "", [])

    where_clause: dict[str, Any] = {}

    custom = _clean_and_split((user_onboarding.usageReason or "").lower())

    if categories:
        where_clause["OR"] = [
            {"categories": {"has": category}} for category in categories
        ]
    else:
        where_clause["OR"] = [
            {"description": {"contains": word, "mode": "insensitive"}}
            for word in custom
        ]

    where_clause["OR"] += [
        {"description": {"contains": word, "mode": "insensitive"}}
        for word in user_onboarding.integrations
    ]

    where_clause["is_available"] = True

    # Try to take only agents that are available and allowed for onboarding
    storeAgents = await prisma.models.StoreAgent.prisma().find_many(
        where={
            "is_available": True,
            "use_for_onboarding": True,
        },
        order=[
            {"featured": "desc"},
            {"runs": "desc"},
            {"rating": "desc"},
        ],
        take=100,
    )

    # If not enough agents found, relax the use_for_onboarding filter
    if len(storeAgents) < 2:
        storeAgents = await prisma.models.StoreAgent.prisma().find_many(
            where=prisma.types.StoreAgentWhereInput(**where_clause),
            order=[
                {"featured": "desc"},
                {"runs": "desc"},
                {"rating": "desc"},
            ],
            take=100,
        )

    # Calculate points for the first X agents and choose the top 2
    agent_points: list[tuple[prisma.models.StoreAgent, int]] = []
    for agent in storeAgents[:POINTS_AGENT_COUNT]:
        points = _calculate_points(
            agent, categories, custom, user_onboarding.integrations
        )
        agent_points.append((agent, points))

    agent_points.sort(key=lambda x: x[1], reverse=True)
    recommended_agents = [agent for agent, _ in agent_points[:2]]

    return [StoreAgentDetails.from_db(agent) for agent in recommended_agents]


def format_onboarding_for_extraction(
    user_name: str,
    user_role: str,
    pain_points: list[str],
) -> str:
    """Format onboarding wizard answers as Q&A text for LLM extraction."""

    def normalize(value: str) -> str:
        return " ".join(value.strip().split())

    name = normalize(user_name)
    role = normalize(user_role)
    points = [normalize(p) for p in pain_points if normalize(p)]

    lines = [
        f"Q: What is your name?\nA: {name}",
        f"Q: What best describes your role?\nA: {role}",
        f"Q: What tasks are eating your time?\nA: {', '.join(points)}",
    ]
    return "\n\n".join(lines)


def format_brain_dump_for_extraction(
    user_name: str,
    user_role: str,
    transcript: str,
) -> str:
    """Format a spoken brain dump for the same LLM extraction pass.

    The transcript is unpunctuated, rambling, first-person speech rather
    than form answers, so it gets its own framing: the extractor is told
    what it is looking at and which fields the "what would you hand off"
    part of a dump maps onto, otherwise it tends to file everything under
    ``additional_notes``.

    The transcript is passed **whole** — extraction runs against the
    complete text even when a shortened version is what gets injected into
    the copilot's first prompt.
    """
    name = " ".join(user_name.strip().split())
    role = " ".join(user_role.strip().split())

    return "\n\n".join(
        [
            f"Q: What is your name?\nA: {name}",
            f"Q: What best describes your role?\nA: {role}",
            (
                "The following is a transcript of the user speaking freely for a "
                "few minutes about their work, in answer to: what keeps stealing "
                "your week? It is unedited speech — expect filler words, "
                "self-corrections and no punctuation. Extract only what the user "
                "actually said; never invent details. Work they describe wanting "
                "to hand off belongs in manual_tasks and automation_goals; tools "
                "they name belong in current_software.\n\n"
                f"Transcript:\n{transcript.strip()}"
            ),
        ]
    )
