"""What a chat user is told when a bot turn fails, and how the team finds it.

The reply names the kind of failure and ends with a short reference that is
also a Sentry tag and sits on the log line. The raw exception never reaches
chat: only the bounded category and the reference are shown.
"""

import logging
from uuid import uuid4

import sentry_sdk
from autogpt_libs.auth.dependencies import ACCOUNT_BANNED_DETAIL
from pydantic import BaseModel, ConfigDict

from backend.copilot.stream_registry import CANCELLED_MESSAGE
from backend.util.exceptions import NotFoundError, PlatformLinkUnconfirmedError
from backend.util.llm.provider_billing import PROVIDER_UNAVAILABLE_CODE

from .bot_backend import BotStreamError

logger = logging.getLogger(__name__)

AGAIN_SOON = "Try again in a moment."


class FailureCategory(BaseModel):
    model_config = ConfigDict(frozen=True)

    key: str
    reason: str
    advice: str


INTERNAL = FailureCategory(
    key="internal", reason="an internal error occurred", advice=AGAIN_SOON
)
PROVIDER_BUSY = FailureCategory(
    key="provider_busy", reason="the model provider is busy", advice=AGAIN_SOON
)
PROVIDER_LIMIT = FailureCategory(
    key="provider_limit",
    reason="the model provider's usage limit was reached",
    advice="Try again later.",
)
SERVICE_REJECTED = FailureCategory(
    key="service_rejected",
    reason="a connected service rejected the request",
    advice="Check your connected accounts in AutoGPT, then try again.",
)
REQUEST_DECLINED = FailureCategory(
    key="request_declined",
    reason="the model provider declined this request",
    advice="Try rephrasing it.",
)
MODEL_UNAVAILABLE = FailureCategory(
    key="model_unavailable",
    reason="the model isn't available right now",
    advice="Try again later.",
)
NOT_IN_PLAN = FailureCategory(
    key="not_in_plan",
    reason="your plan doesn't include this",
    advice="Check your plan in AutoGPT.",
)
TOO_LONG = FailureCategory(
    key="too_long",
    reason="the request took too long",
    advice="Try again, or break it into smaller steps.",
)
TOO_LARGE = FailureCategory(
    key="too_large",
    reason="a step was too large to complete",
    advice="Break your request into smaller parts and try again.",
)
EMPTY_REPLY = FailureCategory(
    key="empty_reply", reason="the model returned an empty reply", advice=AGAIN_SOON
)
STOPPED = FailureCategory(
    key="stopped",
    reason="the run was stopped before it finished",
    advice="Send it again to retry.",
)
START_FAILED = FailureCategory(
    key="start_failed",
    reason="the conversation couldn't be started",
    advice=AGAIN_SOON,
)
LINK_CHECK_FAILED = FailureCategory(
    key="link_check_failed",
    reason="the account link couldn't be checked",
    advice=AGAIN_SOON,
)
CONVERSATION_TOO_LONG = FailureCategory(
    key="conversation_too_long",
    reason="this conversation got too long",
    advice="Start a new conversation to continue.",
)
LIMITS_UNCHECKED = FailureCategory(
    key="limits_unchecked",
    reason="your usage limits couldn't be checked",
    advice=AGAIN_SOON,
)
# Nothing the user can retry or change, so no advice.
ACCOUNT_BANNED = FailureCategory(
    key="account_banned", reason="this account has been banned", advice=""
)

# Stream error codes, from the copilot's StreamError.code: the SDK/baseline
# codes plus ProviderFailureKind values. An unlisted code is INTERNAL.
_BY_CODE: dict[str, FailureCategory] = {
    "transient_api_error": PROVIDER_BUSY,
    "all_attempts_exhausted": CONVERSATION_TOO_LONG,
    "transient": PROVIDER_BUSY,
    "usage_limit": PROVIDER_LIMIT,
    "auth_expired": SERVICE_REJECTED,
    "invalid_credential": SERVICE_REJECTED,
    "policy_denied": REQUEST_DECLINED,
    "model_unavailable": MODEL_UNAVAILABLE,
    PROVIDER_UNAVAILABLE_CODE: MODEL_UNAVAILABLE,
    "entitlement_required": NOT_IN_PLAN,
    "idle_timeout": TOO_LONG,
    "circuit_breaker_empty_tool_calls": TOO_LARGE,
    "empty_completion": EMPTY_REPLY,
    # The executor's own refusals before a turn runs.
    "rate_limit_unavailable": LIMITS_UNCHECKED,
    ACCOUNT_BANNED_DETAIL["code"]: ACCOUNT_BANNED,
}

# BotStreamError.error_kind values raised by the bot itself.
_BY_KIND: dict[str, FailureCategory] = {
    "stream_timeout": TOO_LONG,
    "subscribe_failed": START_FAILED,
    "link_check_unanswered": LINK_CHECK_FAILED,
}


def categorize(exc: BaseException) -> FailureCategory:
    if isinstance(exc, PlatformLinkUnconfirmedError):
        return LINK_CHECK_FAILED
    if isinstance(exc, NotFoundError):
        return START_FAILED
    if not isinstance(exc, BotStreamError):
        return INTERNAL
    if exc.error_kind in _BY_KIND:
        return _BY_KIND[exc.error_kind]
    if exc.code in _BY_CODE:
        return _BY_CODE[exc.code]
    if str(exc) == CANCELLED_MESSAGE:
        return STOPPED
    return INTERNAL


def new_reference() -> str:
    return uuid4().hex[:8]


def failure_reply(category: FailureCategory, reference: str) -> str:
    advice = f"{category.advice} " if category.advice else ""
    return f"Otto couldn't finish that: {category.reason}. {advice}(ref {reference})"


def report_failure(
    exc: BaseException,
    category: FailureCategory,
    reference: str,
    *,
    platform: str,
) -> None:
    """Log the failure once, tagged so the chat reference finds it in Sentry."""
    tags = {
        "bot_error_ref": reference,
        "bot_error_category": category.key,
        "bot_platform": platform,
    }
    # Expected stream failures carry no useful traceback, only the backend's
    # own text; anything else is a bug in the bot and needs its stack.
    exc_info = None if isinstance(exc, BotStreamError) else exc
    with sentry_sdk.new_scope() as scope:
        for tag, value in tags.items():
            scope.set_tag(tag, value)
        # %-args, not an f-string: Sentry groups on the template, and a
        # formatted reference would open a new issue for every failure.
        logger.error(
            "Bot reply failed: category=%s ref=%s platform=%s error=%s",
            category.key,
            reference,
            platform,
            exc,
            exc_info=exc_info,
            extra={"json_fields": {**tags, "error_type": type(exc).__name__}},
        )
