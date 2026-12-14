"""What to tell the person about a provider failure, in their terms.

A Codex failure arrives carrying an internal code as its message
("codex_credential_busy"), and a spent ChatGPT quota as the raw 429 body: log
lines, not something to show a person. These say the same thing in the
person's terms, and say what to do.
"""

import sys
from datetime import UTC, datetime

from backend.integrations.codex.transport import (
    CodexCredentialBusyError,
    CodexCredentialIntegrityError,
    CodexInvocationTimeoutError,
    CodexTransportOverloadedError,
)

_CODEX_MESSAGES: dict[type[BaseException], str] = {
    # Deliberately does not say "only one chat at a time". Measured against a
    # live ChatGPT connection, concurrent chats do NOT contend: three
    # simultaneous turns all completed in ~8s, and a short turn fired six
    # seconds into a 42s one answered in 4s, with no busy error in either
    # case. The five-second timeout is on the *credential* lease, which is
    # contended when something needs to write the credential -- a token
    # refresh -- not by ordinary turns sharing it.
    #
    # So this is rarer than "you have two chats open", and wording it that
    # way would send the user to close a chat that is not the problem.
    CodexCredentialBusyError: (
        "This ChatGPT connection is briefly unavailable. " "Try again in a moment."
    ),
    CodexCredentialIntegrityError: (
        "This ChatGPT connection can't be used. Reconnect the account in "
        "Settings, then send this again."
    ),
    CodexTransportOverloadedError: (
        "ChatGPT is busy right now. Try again in a moment."
    ),
    CodexInvocationTimeoutError: ("ChatGPT took too long to respond. Try again."),
}


# ChatGPT's refusals, whose own message is a status line and the error body.
_CHATGPT_MESSAGES_BY_NAME: dict[str, str] = {
    "AuthenticationError": (
        "This ChatGPT connection's sign-in has expired. Reconnect the account "
        "in Settings, then send this again."
    ),
    "PermissionDeniedError": (
        "ChatGPT declined this request on this account. Rewording it, or "
        "continuing on another connection, may help; sending it again "
        "unchanged won't."
    ),
    "NotFoundError": (
        "This model isn't available on this ChatGPT account. Pick another "
        "model tier, or continue on another connection."
    ),
}


def codex_message(exc: BaseException) -> str | None:
    """A sentence for a Codex failure whose own message is a code."""
    return _CODEX_MESSAGES.get(type(exc))


def chatgpt_message(exc: BaseException) -> str | None:
    """A sentence for a refusal ChatGPT itself sent."""
    openai = sys.modules.get("openai")
    if openai is None:
        return None
    exc_type = type(exc)
    for attr, message in _CHATGPT_MESSAGES_BY_NAME.items():
        if exc_type is getattr(openai, attr, None):
            return message
    return None


def chatgpt_usage_limit_message(resets_at: int | None) -> str:
    """A spent ChatGPT quota, with when it lifts if ChatGPT said.

    In UTC: the sentence is kept on the chat and read later, by whoever opens
    it, wherever they are.
    """
    if resets_at is None:
        return (
            "This ChatGPT account has used up its plan's usage limit. Continue "
            "on another connection, or wait for the limit to reset."
        )
    when = datetime.fromtimestamp(resets_at, UTC)
    return (
        "This ChatGPT account has used up its plan's usage limit. It resets "
        f"on {when:%A} {when.day} {when:%B} at {when:%H:%M} UTC; until then, "
        "continue on another connection."
    )
