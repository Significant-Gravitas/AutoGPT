"""What Microsoft Graph's refusals mean, worded for the person whose mailbox it is.

Error replies: https://learn.microsoft.com/graph/errors
Permission refusals: https://learn.microsoft.com/graph/resolve-auth-errors
"""

import re

from pydantic import BaseModel, Field, ValidationError

from backend.integrations.oauth.microsoft_identity import microsoft_identity
from backend.integrations.oauth.microsoft_recovery import MESSAGES, microsoft_recovery
from backend.integrations.oauth.microsoft_services import (
    MICROSOFT_SERVICE_SCOPES,
    MicrosoftService,
)
from backend.util.request import HTTPClientError, HTTPServerError, Response

from ._auth import MicrosoftCredentials


class OutlookError(HTTPClientError, ValueError):
    """A refusal from Microsoft, worded for the user. Keeps the shared HTTP
    error contract, so a 401 still offers a reconnect, and is a ValueError so
    a block run reports it as the user's to fix, not as a platform fault."""


class OutlookUnavailableError(ValueError):
    """Microsoft did not answer at all."""


CHECK_OUTLOOK = "Check Outlook to see whether it was done before trying again."
_TRY_LATER = "Try again in a few minutes."

_BY_CODE = {
    "ErrorItemNotFound": (
        "Outlook could not find that item. It may have been deleted, or its ID "
        "may be from another account."
    ),
    "ErrorInvalidIdMalformed": (
        "Outlook does not recognize that ID. Use one that another Outlook block "
        "gave you."
    ),
    "ErrorInvalidRecipients": (
        "Outlook refused one of the email addresses. Check each one and try again."
    ),
    "ErrorMessageSizeExceeded": (
        "This message is larger than the mailbox allows, attachments included. "
        "Send fewer or smaller files, or a link to them."
    ),
    "ErrorQuotaExceeded": (
        "The mailbox is full. Free up some space in Outlook, then try again."
    ),
    "ErrorExceededMessageLimit": (
        "Microsoft has paused sending from this account. Open Outlook and follow "
        "the message in the inbox to verify the account."
    ),
    "MailboxNotEnabledForRESTAPI": (
        "This Microsoft account has no Outlook mailbox that can be reached "
        "online. Connect the account you use for Outlook."
    ),
    "ErrorDuplicateTransactionId": (
        "Outlook has already made this event. Check your calendar before creating "
        "it again."
    ),
    "ErrorOccurrenceCrossingBoundary": (
        "Outlook can't move one event of a repeating series onto or past the day "
        "of the one before or after it."
    ),
}


def raise_for_status(
    response: Response,
    credentials: MicrosoftCredentials,
    service: MicrosoftService,
    unknown: str | None,
) -> None:
    """Raises unless the call worked. `unknown` is the advice for a write that
    may have happened anyway, and None for a read."""
    if response.ok:
        return
    status = response.status
    if status == 408:
        raise unanswered(unknown)
    if status >= 500:
        raise HTTPServerError(
            f"Outlook's service failed (HTTP {status}). {unknown or _TRY_LATER}",
            status,
            body=response.content,
        )
    raise OutlookError(
        _refusal(response, credentials, service), status, body=response.content
    )


def unanswered(unknown: str | None) -> OutlookUnavailableError:
    return OutlookUnavailableError(f"Microsoft did not answer. {unknown or _TRY_LATER}")


def retry_after(response: Response) -> float | None:
    """The seconds Microsoft asks callers to wait, if it says."""
    value = response.headers.get("Retry-After") or ""
    return float(value) if value.isdecimal() else None


def _refusal(
    response: Response, credentials: MicrosoftCredentials, service: MicrosoftService
) -> str:
    status = response.status
    error = _error_detail(response)
    if status == 401:
        return MESSAGES["reconnect_required"]
    if message := _BY_CODE.get(error.code):
        return message
    if status == 403:
        return _forbidden(error, credentials, service)
    if status == 404:
        return _BY_CODE["ErrorItemNotFound"]
    if status == 413:
        return _BY_CODE["ErrorMessageSizeExceeded"]
    if status == 429:
        wait = retry_after(response)
        when = f"about {wait:.0f} seconds" if wait else "a few minutes"
        return (
            "Microsoft is limiting requests to this mailbox for now. Wait "
            f"{when}, then try again."
        )
    # Microsoft's message is written for developers and can quote the request.
    reason = error.code if re.fullmatch(r"\w{1,64}", error.code) else f"HTTP {status}"
    return f"Outlook refused the request ({reason})."


def _forbidden(
    error: "_ErrorDetail", credentials: MicrosoftCredentials, service: MicrosoftService
) -> str:
    recovery = microsoft_recovery(error.code, error.message)
    if recovery.reason == "admin_consent_required":
        return recovery.message
    if set(MICROSOFT_SERVICE_SCOPES[service]) - set(credentials.scopes):
        return (
            f"This Microsoft connection does not allow {service} access. Connect "
            f"Microsoft again and approve {service}."
        )
    identity = microsoft_identity(credentials)
    if identity and identity.account_type == "personal":
        return (
            "Microsoft refused this for your account. Sign in to Outlook on the "
            "web to see whether the account needs attention."
        )
    return (
        "Your organization's Microsoft settings block this. Ask your Microsoft "
        f"administrator to allow AutoGPT to use {service}."
    )


class _ErrorDetail(BaseModel):
    code: str = ""
    message: str = ""


class _ErrorReply(BaseModel):
    error: _ErrorDetail = Field(default_factory=_ErrorDetail)


def _error_detail(response: Response) -> _ErrorDetail:
    try:
        return _ErrorReply.model_validate_json(response.content).error
    except ValidationError:
        return _ErrorDetail()
