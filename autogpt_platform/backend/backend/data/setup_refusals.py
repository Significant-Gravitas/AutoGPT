"""Why a customer's setup, or the credits of their invoice, can't be saved as staff
asked, as a code beside the sentence: the sentence is for them to read, the code for the
page to know which step and field it is about."""

from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.util.exceptions import (
    CodedError,
    ConflictError,
    NotFoundError,
    PrivateConflictError,
)

SetupRefusalCode = Literal[
    # The payment reference: its credits were added already, or a setup waits with it.
    "invoice_used",
    "invoice_on_a_setup",
    # The account of the address.
    "account_changed",
    "several_accounts",
    "account_being_erased",
    "account_cannot_sign_in",
    # The setup itself.
    "setup_already_waiting",
    "setup_has_that_address",
    "setup_changed",
    "setup_gone",
    "last_day_passed",
    "plan_not_known",
    # Where it would go.
    "owns_that_name",
    "owns_one_with_a_plan",
    "owns_one_somebody_else_created",
    "organization_unavailable",
]
# In the `type` of a 422's own detail, as a field's check has no other place for one.
CHARACTER_IN_ADDRESS = "character_in_address"


class SetupRefusal(BaseModel):
    """The common error answer, with the code."""

    detail: str
    code: SetupRefusalCode | None = Field(
        default=None,
        description="Absent or null for a request that is wrong in itself.",
    )
    message: str | None = Field(default=None, description="What failed: the call.")
    hint: str | None = None


class SetupConflictError(CodedError, ConflictError):
    def __init__(self, message: str, code: SetupRefusalCode) -> None:
        super().__init__(message, code)


class PrivateSetupConflictError(SetupConflictError, PrivateConflictError):
    """One whose message names a person or their organization: never logged."""


class SetupGoneError(CodedError, NotFoundError):
    def __init__(
        self,
        message: str = "This setup isn't waiting any more: it was applied or canceled.",
        code: SetupRefusalCode = "setup_gone",
    ) -> None:
        super().__init__(message, code)


class LastDayPassedError(CodedError, ValueError):
    def __init__(
        self,
        message: str = "The plan's last day has already passed",
        code: SetupRefusalCode = "last_day_passed",
    ) -> None:
        super().__init__(message, code)


def refused_with(*statuses: int) -> dict[int | str, dict[str, Any]]:
    """The `responses` of a route that refuses with a code."""
    return {
        status: {"model": SetupRefusal, "description": "Refused, with why"}
        for status in statuses
    }
