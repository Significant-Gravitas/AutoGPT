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
from datetime import timedelta
from time import time
from typing import Any

from pydantic import BaseModel, ConfigDict

from backend.api.features.local_executor.consent import (
    ComputerUseConsent,
    ComputerUseStands,
    approval_on_record,
    get_computer_use_consent,
    set_computer_use_consent,
)
from backend.copilot import gate
from backend.copilot.context import get_execution_context
from backend.copilot.gate import chat_rules
from backend.copilot.gate.mcp_seam import CallRefused, let_run_since
from backend.copilot.gate.review import APPROVAL_TTL
from backend.copilot.model import ChatSession
from backend.copilot.sdk.computer_use_approval import Computer, Place, use_key
from backend.copilot.sdk.computer_use_policy import ComputerUseScope
from backend.copilot.tools.local_pc_relay_protocol import as_text
from backend.copilot.tools.local_pc_shim import (
    LocalPCShim,
    ShimComputerUseError,
    ShimConnectionGuard,
)
from backend.data.db_accessors import org_plan_db
from backend.data.entitlement import team_org_snapshot
from backend.data.redis_client import get_redis_async
from backend.util.cache import cached

logger = logging.getLogger(__name__)

_STOPPED_KEY = "copilot:local-pc:stopped:"
# Longer than an approval counts: a call that is taken up in its last second can still
# have to wait for the computer.
_STOPPED_TTL = APPROVAL_TTL + timedelta(minutes=5)
_ASKED_ABOUT_KEY = "copilot:local-pc:asked-about:"
# Longer than a yes can last: the gate keeps a card for 30 days, and an answer to it
# then lasts as long as its rules do.
_ASKED_ABOUT_TTL_SECONDS = 150 * 24 * 60 * 60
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
    if user_id != session.user_id:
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


class _AskedAbout(BaseModel):
    """What the user may have said yes to: a subject, in a chat, with whom."""

    model_config = ConfigDict(frozen=True)

    session_id: str
    expert_id: str | None
    subject_key: str


async def how_it_stands(
    user_id: str, session: ChatSession, asking: Asking, *, offered: bool
) -> ComputerUseStands | None:
    """What the chat's page says of computer use, and whether "Stop allowing" has a yes
    to take back. *offered*: the computer is connected and offers it. Where it isn't,
    there is only such a yes to speak of."""
    if not asking.on_a_card:
        if asking.consent == "approved" or (
            not offered and await approval_on_record(session.session_id, user_id)
        ):
            return ComputerUseStands(how="allowed", scope="chat", can_stop=True)
        if not offered:
            return None
        return ComputerUseStands(
            how="refused" if asking.consent == "denied" else "asks"
        )
    place, can_stop = _place_of_the_chat(session), False
    if not _asks_nothing(session):
        subjects = _subjects(await _asked_about(user_id, place), place)
        can_stop = await _yes_reaches(user_id, session, subjects) is not None
    if not offered and not can_stop:
        return None
    on_use = (session.session_id, use_key(place), user_id, session.expert_id)
    this_chat_only = session.metadata.team_expert
    hit = await chat_rules.rule_for(*on_use, this_chat_only=this_chat_only)
    rule = hit.rule if hit else None
    if _asks_nothing(session) and rule in (None, "allow"):
        return ComputerUseStands(how="unsupervised")
    if rule not in ("allow", "judge"):
        return ComputerUseStands(how="asks", can_stop=can_stop)
    return ComputerUseStands(
        how="allowed" if rule == "allow" else "judged",
        scope=await chat_rules.rule_reaches(*on_use, this_chat_only=this_chat_only),
        can_stop=can_stop,
    )


async def stop_allowing(user_id: str, session: ChatSession) -> bool:
    """Take back what the user allowed on this computer, so that the next call asks:
    in this chat, or in every chat that a yes given from now on reaches. The clipboard
    and calls that reach the disk end with it. A call that is already running finishes.

    Of the two ways to ask, neither keeps a yes, as approvals can be switched later.
    The pop-up's becomes a no: it opens by itself on anything but an answer, so it
    would ask again the moment it was stopped.

    False, with nothing taken back, in a chat that would not ask then either. Raises
    where it can't be done. The answer that counts now goes last, so that computer use
    is still allowed then, as the user is told."""
    on_a_card = await asks_on_a_card(user_id, session)
    if on_a_card and _asks_nothing(session):
        return False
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
    # While the yes still says how far the stop reaches: what fails after this can leave
    # less of it for the next try to go by.
    await _note_the_stop(user_id, session, place, reach)
    if on_a_card:
        await set_computer_use_consent(session.session_id, user_id, approved=False)
    await chat_rules.take_back(chats, subjects, user_id, up_to=reach)
    if not on_a_card:
        await set_computer_use_consent(session.session_id, user_id, approved=False)
    try:
        # And once it is gone, as it let calls run until then.
        await _note_the_stop(user_id, session, place, reach)
    except Exception:
        # It is taken back all the same, so the user is not told that it is still allowed.
        logger.warning(
            f"Could not keep when it was taken back in {session.session_id}",
            exc_info=True,
        )
    return True


async def end_if_stopped(
    user_id: str, session: ChatSession, place: Place, called: str
) -> None:
    """Raise where the user pressed "Stop allowing" since the call now running was let
    run. That can be long ago: a card can wait an hour for its turn after it was
    approved, the supervisor takes seconds to decide, and the computer can be busy. Asked
    right before anything is sent there. *called* is the tool Otto named."""
    why = await _stopped_since_it_was_let_run(user_id, session, place, called)
    if why:
        raise ShimComputerUseError("APPROVAL_REQUIRED", why, {"tool": called})


async def _stopped_since_it_was_let_run(
    user_id: str, session: ChatSession, place: Place, called: str
) -> str | None:
    since = let_run_since()
    if since is None:
        return None
    try:
        redis = await get_redis_async()
        stops = await redis.zmscore(
            _stopped_key(user_id, place), list(_covering(session).values())
        )
    except Exception:
        logger.warning(
            f"Could not read whether it was stopped in {session.session_id}",
            exc_info=True,
        )
        return could_not_be_checked(called)
    if all(stop is None or stop <= since.timestamp() for stop in stops):
        return None
    return (
        f"`{called}` was stopped: the user pressed Stop allowing for computer use. If the "
        "task still needs it, make the call again: it asks them anew."
    )


async def _note_the_stop(
    user_id: str, session: ChatSession, place: Place, reach: chat_rules.Scope
) -> None:
    """Keep when it was, for as long as a call that was approved before can still start
    (:func:`end_if_stopped`)."""
    key = _stopped_key(user_id, place)
    pipeline = (await get_redis_async()).pipeline(transaction=True)
    # Of two at once the later in time counts, in whichever order they are written.
    pipeline.zadd(key, {_covering(session)[reach]: time()}, gt=True)
    pipeline.expire(key, _STOPPED_TTL)
    await pipeline.execute()


def _covering(session: ChatSession) -> dict[chat_rules.Scope, str]:
    """What a stop is kept under that covers this chat, by how far it reaches."""
    return {
        "chat": f"chat:{session.session_id}",
        "expert": f"expert:{session.expert_id or ''}",
        "team": "team",
    }


def _asks_nothing(session: ChatSession) -> bool:
    """An Unsupervised chat, where a card would ask: a call runs without a yes too.
    Taking one back changes nothing there, or lets more run, since one kind of yes has
    the supervisor look first."""
    return gate.resolve_mode(session) == "unsupervised"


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
        # Only in the organization it was given in, which the card's menu names.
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


async def note_what_may_be_allowed(
    user_id: str, session: ChatSession, place: Place, subject_key: str
) -> bool:
    """Keep that a card asks the user about this subject in this chat, by which
    :func:`stop_allowing` finds a yes to it. False where that can't be done: they are
    not to be asked for a yes that nothing could take back."""
    asked = _AskedAbout(
        session_id=session.session_id,
        expert_id=session.expert_id,
        subject_key=subject_key,
    )
    key, now = _asked_about_key(user_id, place), time()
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
    return [_AskedAbout.model_validate_json(as_text(one)) for one in kept]


def _asked_about_key(user_id: str, place: Place) -> str:
    return f"{_ASKED_ABOUT_KEY}{user_id}:{_where(place)}"


def _stopped_key(user_id: str, place: Place) -> str:
    return f"{_STOPPED_KEY}{user_id}:{_where(place)}"


def _where(place: Place) -> str:
    return f"{place.machine_id}@{place.organization_id or ''}"


def not_what_was_approved(called: str) -> str:
    """What a call the gate's word does not cover is answered with, in a chat
    where a card asks: the gate ruled on what the call was when it was asked
    about, and it is something else now. *called* is the tool Otto named."""
    return (
        f"`{called}` did not run: the call no longer matches what was approved, "
        "so nothing approved it as it stands. Make the call again."
    )


def could_not_be_checked(called: str) -> str:
    """What a call is answered with where nobody can be asked about it just now. Not
    "make it again", which would end the same way."""
    return (
        f"`{called}` did not run: approvals could not be checked just now. Tell the "
        "user and stop."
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
