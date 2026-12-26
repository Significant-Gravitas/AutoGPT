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

The user can take a yes back from the chat's page (:func:`stop_allowing`),
whichever way it was given.
"""

import logging
import time
from typing import Any

from pydantic import BaseModel, ConfigDict

from backend.api.features.local_executor.consent import (
    ComputerUseConsent,
    ComputerUseStands,
    get_computer_use_consent,
    set_computer_use_consent,
)
from backend.copilot import gate
from backend.copilot.context import get_execution_context
from backend.copilot.gate import chat_rules
from backend.copilot.gate.mcp_seam import CallRefused
from backend.copilot.gate.review import review_id_for
from backend.copilot.model import ChatSession
from backend.copilot.sdk.computer_use_approval import Computer, Place, use_key
from backend.copilot.sdk.computer_use_policy import (
    LOCAL_PC_COMPUTER_TOOL,
    ComputerUseScope,
)
from backend.copilot.tools.local_pc_shim import LocalPCShim, ShimConnectionGuard
from backend.data.db_accessors import org_plan_db
from backend.data.entitlement import team_org_snapshot
from backend.data.redis_client import get_redis_async
from backend.util.cache import cached

logger = logging.getLogger(__name__)

_ASKED_KEY = "copilot:local-pc:asked:"
# As long as the gate keeps the call that a card holds.
_ASKED_TTL_SECONDS = 30 * 24 * 60 * 60
_ASKED_ABOUT_KEY = "copilot:local-pc:asked-about:"
# Longer than a yes can last: its card waits that long for an answer, which then
# lasts as long as one of the gate's rules does.
_ASKED_ABOUT_TTL_SECONDS = 150 * 24 * 60 * 60
_TEAM_NAME_SECONDS = 5 * 60


class Asking(BaseModel):
    """How a chat asks right now, and the pop-up's answer."""

    model_config = ConfigDict(frozen=True)

    on_a_card: bool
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
    computer use."""
    if await asks_on_a_card(user_id, session):
        return Asking(on_a_card=True, consent="approved" if offered else "pending")
    scope = offered.model_dump() if offered else {}
    consent = await get_computer_use_consent(session.session_id, user_id, **scope)
    return Asking(on_a_card=False, consent=consent)


async def answer_unasked(refusal: dict[str, Any]) -> None:
    """Answer a call that cannot run with *refusal*, where a card asks: nobody
    is then asked about a call that would not run on their yes. Where approvals
    only shadow nobody is asked, and the call's handler answers it."""
    user_id, session = get_execution_context()
    if session is not None and await asks_on_a_card(user_id, session):
        raise CallRefused(refusal)


class _AskedAbout(BaseModel):
    """What the user may have said yes to: a subject, in a chat, with whom."""

    model_config = ConfigDict(frozen=True)

    session_id: str
    expert_id: str | None
    subject_key: str


async def how_it_stands(
    user_id: str, session: ChatSession, asking: Asking, *, offered: bool
) -> ComputerUseStands | None:
    """What the chat's page says of computer use, and how much of a yes "Stop
    allowing" would take back. *offered*: the computer is connected and offers it.
    Where it isn't, there is only a yes on a card to speak of."""
    if not asking.on_a_card:
        if not offered:
            return None
        if asking.consent == "approved":
            return ComputerUseStands(how="allowed", reach="chat")
        return ComputerUseStands(how="refused" if asking.consent == "denied" else "asks")
    place = _place_of_the_chat(session)
    subjects = _subjects(await _asked_about(user_id, place), place)
    reach = await _yes_reaches(user_id, session, subjects)
    if not offered and reach is None:
        return None
    hit = await chat_rules.rule_for(
        session.session_id,
        use_key(place),
        user_id,
        session.expert_id,
        this_chat_only=session.metadata.team_expert,
    )
    if hit is None:
        unasked = gate.resolve_mode(session) == "unsupervised"
        return ComputerUseStands(how="unsupervised" if unasked else "asks", reach=reach)
    if hit.rule == "allow":
        return ComputerUseStands(how="allowed", reach=reach)
    return ComputerUseStands(how="judged" if hit.rule == "judge" else "asks", reach=reach)


async def stop_allowing(user_id: str, session: ChatSession) -> None:
    """Take back what the user allowed on this computer, so that the next call asks:
    in this chat, or in every chat that a yes given from now on reaches. The clipboard
    and calls that reach the disk end with it. A call that is already running finishes.

    Of the two ways to ask, neither keeps a yes, as approvals can be switched later.
    The pop-up's becomes a no: it opens by itself on anything but an answer, so it
    would ask again the moment it was stopped.

    Raises where it can't be done, as the user is told that it was."""
    place = _place_of_the_chat(session)
    asked_about = await _asked_about(user_id, place)
    subjects = _subjects(asked_about, place)
    reach = await _yes_reaches(user_id, session, subjects) or "chat"
    chats = {(session.session_id, session.expert_id)}
    # One given from now on is kept as the yes of the chat it was given in as well,
    # and a chat can have had one of its own before.
    if reach != "chat":
        chats |= {
            (one.session_id, one.expert_id)
            for one in asked_about
            if reach == "team" or one.expert_id == session.expert_id
        }
    for session_id, expert_id in chats:
        await chat_rules.take_back(
            session_id, subjects, user_id, expert_id, up_to=reach
        )
    await set_computer_use_consent(session.session_id, user_id, approved=False)


def _place_of_the_chat(session: ChatSession) -> Place:
    target = session.metadata.execution_target
    if target.kind != "local":
        raise ValueError(f"Chat {session.session_id} runs on no computer of the user's")
    return place_of(target.machine_id, session)


def _subjects(asked_about: list[_AskedAbout], place: Place) -> set[str]:
    """All that a yes can be on record for on this computer."""
    return {use_key(place)} | {one.subject_key for one in asked_about}


async def _yes_reaches(
    user_id: str, session: ChatSession, subjects: set[str]
) -> chat_rules.Scope | None:
    return await chat_rules.yes_reaches(
        session.session_id,
        subjects,
        user_id,
        session.expert_id,
        this_chat_only=session.metadata.team_expert,
    )


def place_of(machine_id: str, session: ChatSession) -> Place:
    """Where a yes given in this chat counts."""
    return Place(
        machine_id=machine_id,
        # Only in the organization it was given in. Without this line it counts
        # in every one of the user's, and the card's menu stops naming it.
        organization_id=session.organization_id,
    )


async def computer_of(
    shim: LocalPCShim, guard: ShimConnectionGuard, session: ChatSession
) -> Computer:
    """The chat's computer, on the connection *guard* was taken on."""
    place = place_of(guard.machine_id, session)
    return Computer(
        place=place,
        name=shim.display_name,
        team=await _team_shown(place.organization_id),
        several_folders=bool(session.metadata.local_folders),
    )


async def note_what_is_asked(
    user_id: str,
    session: ChatSession,
    args: dict[str, Any],
    place: Place,
    subject_key: str,
) -> bool:
    """Keep what the gate is asked about this very call as. False where that can't
    be done: nobody is to be asked then.

    An approval is for the exact call. What that call is, only the computer's
    list of tools says, and the list can change while a card waits (the app
    there is updated): a call asked about as computer use could come to reach
    the disk. So a call that is the clipboard's or reaches the disk runs only
    as the subject it was last asked about as (:func:`was_asked_as`), and one
    asked about as computer use forgets what it was asked about as before."""
    if not await note_what_may_be_allowed(user_id, session, place, subject_key):
        return False
    try:
        redis = await get_redis_async()
        key = _asked_key(user_id, session, args)
        if subject_key == use_key(place):
            await redis.delete(key)
        else:
            await redis.set(key, subject_key, ex=_ASKED_TTL_SECONDS)
        return True
    except Exception:
        logger.warning(
            f"Could not keep what a computer-use call of {session.session_id} "
            "was asked about",
            exc_info=True,
        )
        return False


async def note_what_may_be_allowed(
    user_id: str, session: ChatSession, place: Place, subject_key: str
) -> bool:
    """Keep that the user is asked about this subject in this chat, by which
    :func:`stop_allowing` finds a yes to it. False where that can't be done: a yes
    that nothing could take back is not to be asked for."""
    asked = _AskedAbout(
        session_id=session.session_id,
        expert_id=session.expert_id,
        subject_key=subject_key,
    )
    key, now = _asked_about_key(user_id, place), time.time()
    try:
        pipeline = (await get_redis_async()).pipeline(transaction=True)
        pipeline.zadd(key, {asked.model_dump_json(): now})
        pipeline.zremrangebyscore(key, "-inf", now - _ASKED_ABOUT_TTL_SECONDS)
        pipeline.expire(key, _ASKED_ABOUT_TTL_SECONDS)
        await pipeline.execute()
        return True
    except Exception:
        logger.warning(
            f"Could not keep what the user is asked about in {session.session_id}",
            exc_info=True,
        )
        return False


async def _asked_about(user_id: str, place: Place) -> list[_AskedAbout]:
    redis = await get_redis_async()
    kept = await redis.zrange(_asked_about_key(user_id, place), 0, -1)
    return [_AskedAbout.model_validate_json(one) for one in kept]


def _asked_about_key(user_id: str, place: Place) -> str:
    where = f"{place.machine_id}@{place.organization_id or ''}"
    return f"{_ASKED_ABOUT_KEY}{user_id}:{where}"


async def was_asked_as(
    user_id: str, session: ChatSession, args: dict[str, Any], subject_key: str
) -> bool | None:
    """Whether this very call was last asked about as *subject_key*, None where
    that cannot be read."""
    try:
        redis = await get_redis_async()
        asked = await redis.get(_asked_key(user_id, session, args))
    except Exception:
        logger.warning(
            f"Could not read what a computer-use call of {session.session_id} "
            "was asked about",
            exc_info=True,
        )
        return None
    return (asked.decode() if isinstance(asked, bytes) else asked) == subject_key


def not_what_was_approved(called: str) -> str:
    """What a call the gate's word does not cover is answered with, in a chat
    where a card asks: the gate ruled on what the call was when it was asked
    about, and it is something else now. *called* is the tool Otto named."""
    return (
        f"`{called}` did not run: the call no longer matches what was approved, "
        "so nothing approved it as it stands. Make the call again."
    )


def could_not_be_checked(called: str) -> str:
    """What it is answered with where that cannot be read. Not "make it again":
    the user would be asked again, and the call refused again."""
    return (
        f"`{called}` did not run: what the user approved could not be checked "
        "just now. Tell the user and stop."
    )


def _asked_key(user_id: str, session: ChatSession, args: dict[str, Any]) -> str:
    # The id of the call's own card: the chat, the user, the tool and the exact
    # arguments.
    card = review_id_for(session.session_id, user_id, LOCAL_PC_COMPUTER_TOOL, args)
    return f"{_ASKED_KEY}{card}"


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
