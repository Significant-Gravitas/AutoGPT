"""What an organization says about its members' own computers in it.

A team organization's owner and admins decide two things (Settings,
Organization, General): whether members may use their own computers in it, and
whether Otto may see and control those computers' screens, which a recording
captures too. A personal organization restricts nobody.

:func:`organization_rule` alone answers both, and everything that reaches a
member's computer goes by it, through one of the gates below. What counts is
the organization the chat is in, never the one a request names. Before there is
a chat it is the person's active one, and making the chat asks again. A
computer's own connection is the person's, not an organization's, and asks
nothing here.

Nothing is kept: one turned off holds from a chat's next message for files and
commands, and from the next call for the screen. One that can't be read refuses
too, in words that say so. It never sends a chat to the cloud instead.
"""

import logging
from typing import Literal

from fastapi import HTTPException, status
from pydantic import BaseModel, ConfigDict

from backend.copilot.constants import AUTOPILOT_NAME
from backend.copilot.local_pc_name import one_line
from backend.data.db_accessors import orgs_db
from backend.data.entitlement import team_org_snapshot

logger = logging.getLogger(__name__)

Answer = Literal["on", "off", "unknown"]
RefusalCode = Literal[
    "local_pc_off_in_organization",
    "local_pc_screens_off_in_organization",
    "local_pc_organization_unchecked",
]

_RETRY_AFTER_SECONDS = "5"
_UNNAMED = "This organization"
_COMPUTERS_OFF = "{organization} doesn't allow members' own computers"
_CHAT_OFF = (
    f"{_COMPUTERS_OFF}, so this chat can't reach yours. An owner or admin can "
    "change that in the organization's settings."
)
_SCREENS_OFF = "{organization} doesn't let " + AUTOPILOT_NAME + " use members' screens."
_UNCHECKED = (
    "Whether this organization allows members' own computers could not be checked "
    "just now. Try again."
)
# What Otto is told. The organization's name is its admins' text, so it stays
# out of what the model reads.
_OTTO_SCREENS_OFF = (
    "COMPUTER_USE_OFF_IN_ORGANIZATION",
    f"The organization this chat is in doesn't let {AUTOPILOT_NAME} see or control "
    "its members' screens, so nothing ran. Don't look for another way to the "
    "screen. If the user asked for it, tell them that an owner or admin can change "
    "this in the organization's settings.",
)
_OTTO_UNCHECKED = (
    "COMPUTER_USE_ORGANIZATION_UNCHECKED",
    f"Whether the organization this chat is in lets {AUTOPILOT_NAME} use its "
    "members' screens could not be checked just now, so nothing ran. Try once "
    "more. If it still can't be checked, tell the user and go on without the "
    "screen.",
)


class OrganizationRefusedError(HTTPException):
    """The organization doesn't allow it (403), or whether it does can't be told
    just now (503). A route raises it as it is, and a turn that it ends says
    :attr:`message` in the chat."""

    def __init__(
        self, code: RefusalCode, message: str, *, organization: str = ""
    ) -> None:
        self.code = code
        self.message = message
        # As the person reads it, empty where it could not be read.
        self.organization = organization
        self.unchecked = code == "local_pc_organization_unchecked"
        super().__init__(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
                if self.unchecked
                else status.HTTP_403_FORBIDDEN
            ),
            detail={"code": code, "message": message},
            headers={"Retry-After": _RETRY_AFTER_SECONDS} if self.unchecked else None,
        )


class OrganizationRule(BaseModel):
    """What one organization says, as it was read just now."""

    model_config = ConfigDict(frozen=True)

    organization: str = _UNNAMED
    computers: Answer = "on"
    screens: Answer = "on"

    def computers_refusal(
        self, *, in_chat: bool = False
    ) -> OrganizationRefusedError | None:
        """Why a member's computer can't be used here, or None. *in_chat*: a
        chat already runs on one, and what it says is what the person can do."""
        if self.computers == "on":
            return None
        if self.computers == "unknown":
            return OrganizationRefusedError(
                "local_pc_organization_unchecked", _UNCHECKED
            )
        words = _CHAT_OFF if in_chat else f"{_COMPUTERS_OFF}."
        return OrganizationRefusedError(
            "local_pc_off_in_organization",
            words.format(organization=self.organization),
            organization=self.organization,
        )

    def screens_refusal(self) -> OrganizationRefusedError | None:
        """Why Otto may not use the screen of a chat's computer, or None. Where
        the whole computer is out of reach, that is why."""
        if self.computers != "on":
            return self.computers_refusal(in_chat=True)
        if self.screens == "on":
            return None
        return OrganizationRefusedError(
            "local_pc_screens_off_in_organization",
            _SCREENS_OFF.format(organization=self.organization),
            organization=self.organization,
        )


async def organization_rule(organization_id: str | None) -> OrganizationRule:
    """Whether members may use their own computers in *organization_id*, and
    whether Otto may use those computers' screens. The one check of both."""
    try:
        if not organization_id or await team_org_snapshot(organization_id) is None:
            return OrganizationRule()
        found = await orgs_db().get_org_computers(organization_id)
    except Exception:
        logger.warning(
            f"Could not read what organization {organization_id} says about its "
            "members' computers",
            exc_info=True,
        )
        found = None
    if found is None:
        return OrganizationRule(computers="unknown", screens="unknown")
    return OrganizationRule(
        organization=one_line(found.name) or _UNNAMED,
        computers="on" if found.computers else "off",
        screens="on" if found.screens else "off",
    )


async def require_computers(
    organization_id: str | None, *, in_chat: bool = False
) -> None:
    """Refuse a member's computer where the organization doesn't allow it."""
    rule = await organization_rule(organization_id)
    if (refusal := rule.computers_refusal(in_chat=in_chat)) is not None:
        raise refusal


async def require_screens(organization_id: str | None) -> None:
    """Refuse the screen of a member's computer where the organization keeps
    Otto off it."""
    rule = await organization_rule(organization_id)
    if (refusal := rule.screens_refusal()) is not None:
        raise refusal


async def screens_refused_to_otto(
    organization_id: str | None,
) -> tuple[str, str] | None:
    """The code and the words that answer Otto's call to the screen where the
    organization doesn't let it through, or None."""
    rule = await organization_rule(organization_id)
    if rule.screens == "on":
        return None
    return _OTTO_UNCHECKED if rule.screens == "unknown" else _OTTO_SCREENS_OFF
