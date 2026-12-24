import asyncio
import logging
from datetime import datetime, timezone
from typing import Annotated

from autogpt_libs.auth import get_user_id, requires_user
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from fastapi import APIRouter, Body, HTTPException, Query, Response, Security
from prisma.enums import BriefingFrequency

from backend.api.features.integrations.sign_in_connection import (
    keep_held_sign_in_connection,
)
from backend.api.features.orgs.customer_setup import apply_customer_setup_at_sign_in
from backend.api.model import (
    RecordUserConsentRequest,
    TimezoneResponse,
    UpdateTimezoneRequest,
    UserConsentResponse,
)
from backend.data.cookie_consent import (
    CookieConsentConflictError,
    CookieConsentReport,
    apply_cookie_consent_report,
    send_cookie_consent_at_sign_in,
)
from backend.data.notifications import NotificationPreference, NotificationPreferenceDTO
from backend.data.onboarding import grant_held_onboarding_rewards
from backend.data.posthog_lifecycle_sync import set_tier_on_sign_in
from backend.data.user import (
    get_or_create_user,
    get_or_create_user_with_status,
    get_user_notification_preference,
    record_signup_consent,
    update_user_notification_preference,
    update_user_timezone,
    verify_preference_token,
)
from backend.notifications.posthog_audience import mark_internal_on_sign_in
from backend.util import posthog_client
from backend.util.background import spawn_background_task
from backend.util.exceptions import NotFoundError
from backend.util.settings import Settings

settings = Settings()
logger = logging.getLogger(__name__)

# Nothing is hoisted onto this router, tags included. Every route but
# POST /auth/user/preferences/from-email takes Security(requires_user); that
# one takes none — it is reached from an email link and verifies its own
# signed token — so a router-level dependency would silently authenticate it.
router = APIRouter()


_tally_background_tasks: set[asyncio.Task] = set()
USER_CREATED_HEADER = "X-AutoGPT-User-Created"


@router.post(
    "/auth/user",
    summary="Get or create user",
    tags=["auth"],
    responses={
        200: {
            "description": "Successful Response",
            "headers": {
                USER_CREATED_HEADER: {
                    "description": "Whether this request created a new user",
                    "schema": {"type": "string", "enum": ["true", "false"]},
                }
            },
        }
    },
    dependencies=[Security(requires_user)],
)
async def get_or_create_user_route(
    response: Response,
    user_data: dict = Security(get_jwt_payload),
    cookie_consent: Annotated[
        CookieConsentReport | None,
        Body(description="The signing-in browser's Cookiebot answer, if it has one"),
    ] = None,
):
    report = _own_browser_report(cookie_consent)
    result = await get_or_create_user_with_status(
        user_data, cookie_consent=report, reports_signup=True
    )
    # True only for the call that reported the sign-up (see User.signupReported).
    response.headers[USER_CREATED_HEADER] = str(result.signup_reported).lower()
    user = result.user
    # A sign-up's Google or Microsoft connection waits for the account this
    # request sets up (integrations/sign_in_connection.py).
    await keep_held_sign_in_connection(user.id)
    # A buyer an admin set up gets their organization, plan and credits here,
    # before their first page. After account setup, so they have a personal
    # organization and the proof of their address was just read afresh.
    await apply_customer_setup_at_sign_in(user.id)
    # Every sign-in, the verification link's return included, pays a held grant,
    # after the request: a sweep that keeps failing must not fail the sign-in.
    spawn_background_task(_grant_held_rewards(user.id), name="grant-held-rewards")
    if not result.signup_reported:
        await _keep_cookie_consent_at_sign_in(user.id, report)
        # A new account was just sent its properties, `is_internal` and the
        # tier included.
        mark_internal_on_sign_in(user.id, user.email, user_data.get("role"))
        set_tier_on_sign_in(user.id, user.subscription_tier)

    # Fire-and-forget: populate business understanding from Tally form.
    age_seconds = (datetime.now(timezone.utc) - user.created_at).total_seconds()
    if age_seconds < 30:
        try:
            from backend.data.tally import populate_understanding_from_tally

            task = asyncio.create_task(
                populate_understanding_from_tally(user.id, user.email)
            )
            _tally_background_tasks.add(task)
            task.add_done_callback(_tally_background_tasks.discard)
        except Exception:
            logger.debug("Failed to start Tally population task", exc_info=True)

    return user.model_dump()


async def _grant_held_rewards(user_id: str) -> None:
    try:
        await grant_held_onboarding_rewards(user_id)
    except Exception:
        # Not spawn_background_task's warning: Sentry raises an event only at
        # ERROR, and a grant that never arrives has no other alarm.
        logger.exception(f"Failed to grant {user_id}'s held rewards")


@router.post(
    "/auth/user/cookie-consent",
    summary="Record cookie consent",
    tags=["auth"],
    status_code=204,
    dependencies=[Security(requires_user)],
)
async def record_cookie_consent_route(
    user_id: Annotated[str, Security(get_user_id)], report: CookieConsentReport
) -> None:
    """Record the signed-in browser's Cookiebot marketing answer, which the
    PostHog person carries as `marketing_consent`."""
    own_report = _own_browser_report(report)
    if own_report is None:
        return
    try:
        await apply_cookie_consent_report(user_id, own_report)
    except CookieConsentConflictError:
        # Not recorded: an error, so the browser sends it again with its next
        # answer or page instead of taking it as kept.
        logger.warning(
            "The cookie answer of %s kept changing; asked for it again", user_id
        )
        raise HTTPException(
            status_code=409,
            detail="The cookie answer changed at the same time. Send it again.",
        )


def _own_browser_report(
    report: CookieConsentReport | None,
) -> CookieConsentReport | None:
    """The browser's answer, unless an admin acting as the user sent it: the
    admin's browser speaks for nobody's account."""
    return None if posthog_client.is_impersonated() else report


async def _keep_cookie_consent_at_sign_in(
    user_id: str, report: CookieConsentReport | None
) -> None:
    """Record the signing-in browser's answer and send the account's stored
    one to PostHog again. Nothing while an admin acts as the user. A failure
    is logged and the sign-in goes on: the login action and /auth/callback
    revoke the session when this route fails."""
    if posthog_client.is_impersonated():
        return
    try:
        await send_cookie_consent_at_sign_in(user_id, report)
    except Exception:
        logger.warning(
            "Failed to keep the cookie consent of %s at sign-in", user_id, exc_info=True
        )


@router.get(
    "/auth/user/timezone",
    summary="Get user timezone",
    tags=["auth"],
    dependencies=[Security(requires_user)],
)
async def get_user_timezone_route(
    user_data: dict = Security(get_jwt_payload),
) -> TimezoneResponse:
    """Get user timezone setting."""
    user = await get_or_create_user(user_data)
    return TimezoneResponse(timezone=user.timezone)


@router.post(
    "/auth/user/timezone",
    summary="Update user timezone",
    tags=["auth"],
    dependencies=[Security(requires_user)],
)
async def update_user_timezone_route(
    user_id: Annotated[str, Security(get_user_id)], request: UpdateTimezoneRequest
) -> TimezoneResponse:
    """Update user timezone. The timezone should be a valid IANA timezone identifier."""
    user = await update_user_timezone(user_id, str(request.timezone))
    return TimezoneResponse(timezone=user.timezone)


@router.post(
    "/auth/user/consent",
    summary="Record user consent",
    tags=["auth"],
    dependencies=[Security(requires_user)],
)
async def record_user_consent_route(
    user_id: Annotated[str, Security(get_user_id)], request: RecordUserConsentRequest
) -> UserConsentResponse:
    """Record the terms version accepted at signup and, if the user refused
    marketing email, the opt-out. Idempotent; never clears an opt-out."""
    user = await record_signup_consent(
        user_id, request.terms_version, request.marketing_opt_out
    )
    return UserConsentResponse(
        terms_accepted_at=user.terms_accepted_at,
        terms_version=user.terms_version,
        marketing_opt_out_at=user.marketing_opt_out_at,
        marketing_opt_out_source=user.marketing_opt_out_source,
    )


@router.get(
    "/auth/user/preferences",
    summary="Get notification preferences",
    tags=["auth"],
    dependencies=[Security(requires_user)],
)
async def get_preferences(
    user_id: Annotated[str, Security(get_user_id)],
) -> NotificationPreference:
    preferences = await get_user_notification_preference(user_id)
    return preferences


@router.post(
    "/auth/user/preferences",
    summary="Update notification preferences",
    tags=["auth"],
    dependencies=[Security(requires_user)],
)
async def update_preferences(
    user_id: Annotated[str, Security(get_user_id)],
    preferences: NotificationPreferenceDTO = Body(...),
) -> NotificationPreference:
    output = await update_user_notification_preference(user_id, preferences)
    return output


@router.post(
    "/auth/user/preferences/from-email",
    summary="Apply a volume-knob choice from a Briefing footer link",
    tags=["auth"],
)
async def apply_email_preference_choice(
    choice: Annotated[str, Query()],
    token: Annotated[str, Query()],
) -> NotificationPreference:
    """Apply one footer choice, authorised by the token in the link.

    Deliberately not `Security(requires_user)`. The session is the wrong
    authority here: the settings page applies this on arrival, so a
    session-authenticated write would let any third party change a logged-in
    reader's preferences just by getting them to follow a link. The HMAC binds
    the choice to the recipient we sent it to, exactly as the unsubscribe link
    does, and works whether or not they happen to be signed in.
    """
    user_id = verify_preference_token(token, choice)
    if user_id is None:
        raise HTTPException(status_code=400, detail="Invalid or expired link")

    try:
        current = await get_user_notification_preference(user_id)
        updated = _preference_with_choice(current, choice)
        if updated is None:
            raise HTTPException(status_code=400, detail="Unknown preference choice")
        return await update_user_notification_preference(user_id, updated)
    except NotFoundError:
        # A deleted user's link is refused like a forged one.
        raise HTTPException(status_code=400, detail="Invalid or expired link") from None


def _preference_with_choice(
    current: NotificationPreference, choice: str
) -> NotificationPreferenceDTO | None:
    """The volume knob, server-side. "alerts" and "off" both stop the digest;
    they differ in whether alerts survive."""
    mapping: dict[str, tuple[BriefingFrequency, bool]] = {
        "daily": (BriefingFrequency.DAILY, current.alerts_enabled),
        "weekly": (BriefingFrequency.WEEKLY, current.alerts_enabled),
        "monthly": (BriefingFrequency.MONTHLY, current.alerts_enabled),
        "alerts": (BriefingFrequency.OFF, True),
        "off": (BriefingFrequency.OFF, False),
    }
    if choice not in mapping:
        return None
    frequency, alerts = mapping[choice]
    return NotificationPreferenceDTO(
        email=current.email,
        briefing_frequency=frequency,
        alerts_enabled=alerts,
        store_verdicts_enabled=current.store_verdicts_enabled,
        daily_limit=current.daily_limit,
    )
