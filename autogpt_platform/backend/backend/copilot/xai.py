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
from backend.data.model import APIKeyCredentials, Credentials
from backend.integrations.providers import ProviderName
from backend.util.llm.providers import XAI_BASE_URL

XAI_CHAT_MODELS: dict[CopilotLLMModel, str] = {
    "standard": "grok-4.3",
    "advanced": "grok-4.7",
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


def xai_error_message(exc: BaseException) -> str | None:
    """A sentence for the refusals a person can act on."""
    if xai_refused_key(exc) or isinstance(exc, AuthenticationError):
        return (
            "xAI rejected your API key. Connect a new one, or switch this "
            "chat's connection."
        )
    if isinstance(exc, PermissionDeniedError):
        return (
            "xAI refused the request: your API key or team isn't permitted to "
            "make it, or is blocked. Check it in the xAI console."
        )
    if isinstance(exc, RateLimitError):
        return "xAI is rate limiting your API key. Wait a moment and try again."
    return None


def xai_client(credentials: APIKeyCredentials) -> AsyncOpenAI:
    """A client for one turn on the user's key. The turn closes it."""
    return AsyncOpenAI(
        api_key=credentials.api_key.get_secret_value(), base_url=XAI_BASE_URL
    )
