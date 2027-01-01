"""Chats that run on the user's own xAI API key.

xAI's API speaks the OpenAI protocol, so these turns run on the baseline engine
with a client of their own. xAI bills the key's owner: AutoGPT charges nothing
for the model, and nothing here may fall back to a model the platform pays for.
"""

from typing import TypeGuard

from openai import (
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    PermissionDeniedError,
    RateLimitError,
)

from backend.copilot.config import CopilotLLMModel
from backend.data.llm_registry.llm_models import LLMModel
from backend.data.model import APIKeyCredentials, Credentials
from backend.integrations.providers import ProviderName
from backend.util.llm.providers import XAI_BASE_URL

XAI_CHAT_MODELS: dict[CopilotLLMModel, str] = {
    "standard": LLMModel.XAI_GROK_4_3.value,
    "advanced": LLMModel.XAI_GROK_4_7.value,
}


def is_usable_xai_credential(
    credentials: Credentials | None,
) -> TypeGuard[APIKeyCredentials]:
    return (
        isinstance(credentials, APIKeyCredentials)
        and credentials.provider == ProviderName.XAI
        and not credentials.is_expired()
    )


def xai_refused_key(exc: BaseException) -> bool:
    """xAI answers a wrong or revoked key with a 400 that says so, not a 401."""
    return (
        isinstance(exc, BadRequestError)
        and "incorrect api key" in str(exc.body).lower()
    )


def xai_out_of_credits(exc: BaseException) -> bool:
    """xAI reports spent credits or a reached spending limit as a 403 or a 429."""
    if not isinstance(exc, (PermissionDeniedError, RateLimitError)):
        return False
    said = str(exc.body).lower()
    return any(
        phrase in said
        for phrase in ("used all available credits", "any credits", "spending limit")
    )


def xai_error_message(exc: BaseException) -> str | None:
    """A sentence for the refusals a person can act on."""
    if xai_refused_key(exc) or isinstance(exc, AuthenticationError):
        # A chat stays on the key it started with, so a new key needs a new chat.
        return (
            "xAI rejected your API key. Connect a new one in Settings, then "
            "start a new chat."
        )
    if not isinstance(exc, (PermissionDeniedError, RateLimitError)):
        return None
    if xai_out_of_credits(exc):
        summary = (
            "Your xAI account is out of credits or at its spending limit. Add "
            "credits or raise the limit in the xAI console."
        )
    elif isinstance(exc, PermissionDeniedError):
        summary = (
            "xAI refused the request: your API key or team isn't permitted to "
            "make it, or is blocked. Check it in the xAI console."
        )
    else:
        summary = "xAI is rate limiting your API key."
    return " ".join(filter(None, (summary, _wait_asked(exc), _xai_said(exc))))


def _wait_asked(exc: PermissionDeniedError | RateLimitError) -> str | None:
    """How long xAI asked for in ``retry-after``, if it did."""
    value = exc.response.headers.get("retry-after", "")
    if not value.isdigit():
        return None
    seconds = int(value)
    for size, unit in ((3600, "hour"), (60, "minute"), (1, "second")):
        if seconds >= size:
            count = round(seconds / size)
            return f"Try again in about {count} {unit}{'' if count == 1 else 's'}."
    return None


def _xai_said(exc: PermissionDeniedError | RateLimitError) -> str | None:
    """xAI's own words, which may say more than we can, such as which limit."""
    body = exc.body
    if isinstance(body, dict):
        body = body.get("error") or body.get("message")
    if not isinstance(body, str) or not body.strip():
        return None
    return f"xAI said: “{body.strip()[:500]}”"


def xai_client(credentials: APIKeyCredentials, session_id: str) -> AsyncOpenAI:
    """A client for one turn on the user's key. The turn closes it."""
    return AsyncOpenAI(
        api_key=credentials.api_key.get_secret_value(),
        base_url=XAI_BASE_URL,
        # Routes a chat's requests to one server, where its prompt is cached.
        default_headers={"x-grok-conv-id": session_id},
    )
