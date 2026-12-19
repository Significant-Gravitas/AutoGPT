"""Checks a message passes before its turn starts, and the reads they share.

Every route that starts a turn uses these, so a turn is refused the same way
whichever starts it.
"""

import contextlib
import logging

from fastapi import HTTPException

from backend.api.features.onboarding_dump.interview import (
    record_onboarding_interview_turn_started,
    typed_message_accepted,
)
from backend.copilot.config import ChatConfig, CopilotLLMModel
from backend.copilot.db import chat_message_has_assistant_reply
from backend.copilot.limit_tracking import track_limit_exceeded
from backend.copilot.model import (
    AutopilotMode,
    ChatSessionInfo,
    update_session_autopilot_mode,
)
from backend.copilot.offers import EntitlementUnavailable, advanced_tier_entitled
from backend.copilot.onboarding_interview import InterviewTurnPlan
from backend.copilot.provider_failure import ProviderFailure, ProviderFailureKind
from backend.copilot.rate_limit import (
    RateLimitExceeded,
    RateLimitUnavailable,
    check_rate_limit,
    get_global_rate_limits,
    is_user_paywalled,
)
from backend.util.feature_flag import Flag, is_feature_enabled

logger = logging.getLogger(__name__)

config = ChatConfig()


async def enforce_model_entitlement(
    model: CopilotLLMModel | None, session: ChatSessionInfo, user_id: str
) -> None:
    """Refuse the Advanced tier to a user who doesn't hold it.

    Microsoft 365 Copilot owns its model choice and ignores AutoGPT's tier.
    Every other route can spend platform-gated premium inference, so a client
    that skips the picker still has to hold the Advanced entitlement.
    """
    if model != "advanced" or (
        session.metadata.llm_auth_provider == "microsoft_365_copilot"
    ):
        return
    try:
        entitled = await advanced_tier_entitled(user_id)
    except EntitlementUnavailable:
        raise HTTPException(
            status_code=503, detail="advanced_tier_unavailable"
        ) from None
    if not entitled:
        raise HTTPException(status_code=403, detail="advanced_tier_not_entitled")


async def enforce_platform_allowance(user_id: str) -> None:
    """Refuse a platform-billed turn when the user's allowance is spent.

    Raises 429 with a structured ``ProviderFailure`` envelope, or 503 when the
    allowance can't be read. Shared by every route that starts a turn.
    """
    try:
        daily_limit, weekly_limit, usage_tier = await get_global_rate_limits(
            user_id,
            config.daily_cost_limit_microdollars,
            config.weekly_cost_limit_microdollars,
        )
        await check_rate_limit(
            user_id=user_id,
            daily_cost_limit=daily_limit,
            weekly_cost_limit=weekly_limit,
            expected_tier=usage_tier,
        )
    except RateLimitExceeded as e:
        track_limit_exceeded(user_id, e, surface="chat")
        # Structured envelope (not a bare string) so the frontend can
        # offer "switch to another connection" (e.g. a connected
        # BYOSUB/Codex credential) instead of only "upgrade your plan" --
        # the platform cap does not apply once the turn is billed to a
        # user-supplied credential instead of platform dollars.
        failure = ProviderFailure(
            kind=ProviderFailureKind.USAGE_LIMIT,
            message=str(e),
            auth_provider="platform",
            resets_at=int(e.resets_at.timestamp()),
        )
        raise HTTPException(status_code=429, detail=failure.as_part()) from e
    except RateLimitUnavailable as e:
        # Fail-closed on Redis brown-out: the user may already be at or
        # past their USD cap and we cannot prove otherwise. 503 + a short
        # Retry-After is the right UX (transient outage, retry shortly),
        # not 429 ("you hit your limit").
        raise HTTPException(
            status_code=503,
            detail="Rate limit service degraded, retry shortly",
            headers={"Retry-After": "30"},
        ) from e


async def apply_autopilot_mode(
    session: ChatSessionInfo, user_id: str, mode: AutopilotMode | None
) -> None:
    """Persist a changed mode before the turn is scheduled, so the turn runs on it."""
    if mode is None or mode == session.metadata.autopilot_mode:
        return
    if not await is_feature_enabled(Flag.COPILOT_AUTO_MODE, user_id, default=False):
        return
    await update_session_autopilot_mode(session.session_id, user_id, mode)
    session.metadata.autopilot_mode = mode


async def read_paywall_state(user_id: str) -> None:
    """Warm the request's shared reads; enforcement keeps its usual position."""
    with contextlib.suppress(Exception):
        await is_user_paywalled(user_id)


async def message_reply_status(message_id: str, session_id: str) -> bool | None:
    """Whether the stored message *message_id* has a reply; None if it isn't
    stored. Answers 503 when the chat history can't be read."""
    try:
        return await chat_message_has_assistant_reply(message_id, session_id)
    except Exception as exc:
        logger.warning(f"Chat message history lookup unavailable: {type(exc).__name__}")
        raise chat_service_degraded() from exc


async def record_interview_turn_started(
    user_id: str, session_id: str, plan: InterviewTurnPlan
) -> None:
    # The person's message is in the interview now, so it outranks a voice
    # call of theirs that ended before it; a message refused before this
    # point, at the budget or the queue, outranks nothing.
    await typed_message_accepted(user_id)
    await record_onboarding_interview_turn_started(user_id, session_id, plan)


def chat_service_degraded() -> HTTPException:
    return HTTPException(
        status_code=503,
        detail="Chat service degraded, retry shortly",
        headers={"Retry-After": "30"},
    )
