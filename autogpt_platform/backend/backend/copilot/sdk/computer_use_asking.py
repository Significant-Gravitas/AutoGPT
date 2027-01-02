"""How a chat asks the user before Otto uses their computer.

One of two ways, which :func:`asks_on_a_card` alone tells apart:

- On the approval system's card, where approvals are enforced for the chat.
  The computer-use tools are there from the chat's first turn, and a call runs
  only on the gate's word on what it acts on (``computer_use_approval``).
- In Local PC's own pop-up, everywhere else: approvals off for the account or
  only in shadow, or a chat in which nobody can answer a card. Its answer is
  stored per chat, for the machine, the driver release and the exact tools it
  listed (``local_executor/consent.py``), and the tools are there once it is a
  yes.

Approvals can be switched on or off in the middle of a chat, so nothing is
kept: the start of a turn, every call, a recorded skill's replay and the
status the web page polls each ask again.
"""

import logging
from typing import Any

from pydantic import BaseModel, ConfigDict

from backend.api.features.local_executor.consent import (
    ComputerUseConsent,
    get_computer_use_consent,
)
from backend.copilot import gate
from backend.copilot.context import get_execution_context
from backend.copilot.gate.mcp_seam import CallRefused
from backend.copilot.model import ChatSession
from backend.copilot.sdk.computer_use_approval import Computer, Place
from backend.copilot.sdk.computer_use_policy import ComputerUseScope
from backend.copilot.tools.local_pc_shim import LocalPCShim, ShimConnectionGuard
from backend.data.db_accessors import org_plan_db
from backend.data.entitlement import team_org_snapshot
from backend.util.cache import cached

logger = logging.getLogger(__name__)

_TEAM_NAME_SECONDS = 5 * 60


class Asking(BaseModel):
    """How a chat asks right now."""

    model_config = ConfigDict(frozen=True)

    on_a_card: bool
    # Otto may call the computer-use tools: a card then asks about each call, or
    # the pop-up was answered with a yes.
    may_use: bool
    # Where a card asks, the pop-up has nothing to wait for, so this reads
    # "approved" for what the computer offers. That keeps the pop-up shut, in
    # a page from before cards asked as well: it opens on anything but an answer.
    consent: ComputerUseConsent


async def asks_on_a_card(user_id: str | None, session: ChatSession) -> bool:
    return await gate.gate_active(user_id, session)


async def how_it_asks(
    user_id: str | None, session: ChatSession, offered: ComputerUseScope | None
) -> Asking:
    """*offered* is what the connected computer offers now, None for no
    computer use. *user_id* is whose turn it is: the computer is that of the
    person who made the chat, so nobody else in it may use it, nor allow it."""
    if session.is_on_someone_elses_computer(user_id):
        return Asking(on_a_card=False, may_use=False, consent="pending")
    if await asks_on_a_card(user_id, session):
        consent = "approved" if offered else "pending"
        return Asking(on_a_card=True, may_use=offered is not None, consent=consent)
    scope = offered.model_dump() if offered else {}
    consent = await get_computer_use_consent(session.session_id, user_id, **scope)
    return Asking(on_a_card=False, may_use=consent == "approved", consent=consent)


async def answer_unasked(refusal: dict[str, Any]) -> None:
    """Answer a call that cannot run with *refusal*, where a card asks: nobody
    is then asked about a call that would not run on their yes. Where approvals
    only shadow nobody is asked, and the call's handler answers it."""
    user_id, session = get_execution_context()
    if session is not None and await asks_on_a_card(user_id, session):
        raise CallRefused(refusal)


def place_of(guard: ShimConnectionGuard, session: ChatSession) -> Place:
    """Where a yes given in this chat counts."""
    return Place(
        machine_id=guard.machine_id,
        # Only in the organization it was given in, which the card's menu names.
        organization_id=session.organization_id,
    )


async def computer_of(
    shim: LocalPCShim, guard: ShimConnectionGuard, session: ChatSession
) -> Computer:
    """The chat's computer, on the connection *guard* was taken on."""
    place = place_of(guard, session)
    return Computer(
        place=place,
        name=shim.display_name,
        team=await _team_shown(place.organization_id),
        several_folders=bool(session.metadata.local_folders),
    )


def not_what_was_approved(called: str) -> str:
    """What a call the gate's word does not cover is answered with, in a chat
    where a card asks: the gate ruled on what the call was when it was asked
    about, and it is something else now. *called* is the tool Otto named."""
    return (
        f"`{called}` did not run: the call no longer matches what was approved, "
        "so nothing approved it as it stands. Make the call again."
    )


async def _team_shown(organization_id: str | None) -> str:
    """What a card calls the chat's organization: nothing for the person's own,
    nor where it cannot be read. A rule is keyed to the id either way."""
    if not organization_id:
        return ""
    try:
        return await _team_name(organization_id)
    except Exception:
        logger.warning(
            f"Could not read the name of organization {organization_id}", exc_info=True
        )
        return ""


@cached(maxsize=1024, ttl_seconds=_TEAM_NAME_SECONDS)
async def _team_name(organization_id: str) -> str:
    if await team_org_snapshot(organization_id) is None:
        return ""
    return await org_plan_db().query_org_name(organization_id) or "this organization"
