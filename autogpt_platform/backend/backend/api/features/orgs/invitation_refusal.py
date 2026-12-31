"""Why an answer to an invitation is refused, as a code beside the sentence, so
that a page can say it in words of its own."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.api.utils.exceptions import CodedHTTPException

InvitationRefusalCode = Literal[
    # The invitation itself can't be answered any more.
    "already_accepted",
    "revoked",
    "expired",
    "no_longer_available",
    # The account can't answer it, as it is.
    "sent_to_another_address",
    "email_not_proven",
    "already_a_member",
    "too_many_organizations",
    # The organization can't take them in now.
    "not_open_to_account",
    "no_plan",
    "no_free_seat",
    "sender_may_not_give_role",
    "personal_organization",
]


class InvitationRefusal(BaseModel):
    """The body of a refused answer. One that isn't found is a plain 404."""

    detail: str
    code: InvitationRefusalCode = Field(
        description="`no_plan`: the organization's plan has ended, was canceled or "
        "was never set up. `no_free_seat`: its plan's seats are all taken. "
        "`sender_may_not_give_role`: whoever sent it can't give that role any more. "
        "`not_open_to_account`: organizations aren't on for this account."
    )


class InvitationNotSent(BaseModel):
    """The body when an invitation can't be sent, or sent again, as things are."""

    detail: str
    code: Literal["no_plan", "no_free_seat"] | None = Field(
        default=None,
        description="Set when the organization's plan is the reason: it has ended, was "
        "canceled or was never set up, or its seats are all taken",
    )


NOT_SENT: dict[int | str, dict[str, Any]] = {
    409: {"model": InvitationNotSent, "description": "Not sent, with why"}
}


class InvitationRefusedError(CodedHTTPException):
    def __init__(
        self, status_code: int, detail: str, code: InvitationRefusalCode
    ) -> None:
        super().__init__(status_code, detail=detail, code=code)


def refused_with(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """The `responses` of a route that refuses with a code."""
    return {
        status: {"model": InvitationRefusal, "description": "Refused, with why"}
        for status in statuses
    }
