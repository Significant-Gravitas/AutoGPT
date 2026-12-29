"""Framing and chain policy shared by the two cross-expert handoff tools.

``delegate_to_expert`` and ``handoff_to_expert`` both open their prompt with a
``[...]`` preamble that interpolates the calling expert's name. Those names are
user-authored, so the sanitiser below is a safety invariant, not formatting —
and it lived in both files until a hardening landed in one and not the other,
leaving the twin forgeable. It lives here now so there is one place to fix.

The same is true of the chain bound: both tools write the same
``delegated_by_session_id`` provenance and both mint a session that runs a full
turn, so a bound that lives in only one of them is no bound at all — the model
just passes the task on with the other tool.
"""

import logging
import re
from typing import Any

from backend.api.features.experts.models import Expert
from backend.copilot.context import is_unattended_turn
from backend.copilot.expert_reach import (
    OWN_TEAM_ONLY_KEY,
    own_team_only,
    reaches_expert,
    why_own_team_only,
)
from backend.copilot.model import ChatSession, get_chat_session, get_user_sessions
from backend.copilot.tree import MAX_DEPTH
from backend.data.db_accessors import experts_db

logger = logging.getLogger(__name__)

# Long enough for a real name, short enough that a crafted one cannot bury the
# preamble's own instructions under padding.
CALLER_NAME_LIMIT = 80

# How many hops a single task may travel between experts, whether delegated or
# handed over. The turn envelope enforces the same bound for every spawn kind;
# this walk stays as the loop check and as belt-and-braces on the depth.
MAX_DELEGATION_DEPTH = MAX_DEPTH

# The preamble delimits itself with square brackets, so a name containing them
# can close the framing early and open a block of its own.
_FRAMING_DELIMITERS = str.maketrans("", "", "[]")


# On the message that hands over a task, next to who sent it: a message sent with
# ``message_session`` names its sender too, and can land in anyone's turn.
DELEGATED_TASK_KEY = "delegated_task"  # Its value names the task; True on old ones.
# What every such message starts with.
SESSION_MESSAGE_OPENING = "<session_message from_session_id="


def delegation_call_id(session_id: str) -> str:
    """What the turn of a task delegated from *session_id* is registered under."""
    return f"delegate:{session_id}"


def sent_from_metadata(
    session: ChatSession, expert_name: str | None = None, spawn: str | None = None
) -> dict[str, Any]:
    """Provenance stamped on the message a spawn tool sends to another thread.

    The receiving thread renders it as a "Sent from <expert>" badge that links
    back to the session the work came from. ``from_expert_id`` is ``None``
    for a plain Otto session; the name is a display hint only, the frontend
    falls back to its expert roster (or "Otto") when it is absent.

    *spawn* (``delegate``, ``sub`` or ``handoff``) marks the row as a new spawn
    on the thread with ``tool_call_id`` ``<spawn>:<parent>``, the same value the
    queued path writes, so a poll can tell a later spawn from a plain message
    whether the turn was queued or dispatched at once.
    """
    metadata: dict[str, Any] = {
        "from_session_id": session.session_id,
        "from_expert_id": session.expert_id,
    }
    if expert_name:
        metadata["from_expert_name"] = expert_name
    if spawn:
        metadata["tool_call_id"] = (
            f"{spawn}:{session.session_id}" if session.session_id else spawn
        )
    if own_team_only(session):
        metadata[OWN_TEAM_ONLY_KEY] = True
    return metadata


def handles(sub_session_id: str | None, task_id: str | None) -> str:
    """What to pass to ``get_sub_session_result`` to ask for a task."""
    named = f", task_id: {task_id}" if task_id else ""
    return f"(sub_session_id: {sub_session_id}{named})"


def unconfirmed_send(task: str, where: str, asks: str) -> str:
    """What to say of a send that failed when the task may have gone out."""
    return (
        f"{task} was sent to {where}, but whether it started could not be confirmed. "
        f"Check it with tool:get_sub_session_result {asks} before anything else, and "
        "don't hand it over again: it may already be running."
    )


def safe_caller_name(caller: str) -> str:
    """Collapse *caller* to a single bracket-free line, capped and non-empty.

    Truncating after stripping matters: a name that is all brackets must not
    spend the budget and then collapse to nothing.
    """
    one_line = " ".join(caller.split()).translate(_FRAMING_DELIMITERS)
    return one_line[:CALLER_NAME_LIMIT].strip() or "a teammate"


async def is_first_task(user_id: str, expert_id: str) -> bool:
    """Whether a task delegated to *expert_id* now opens as their first.

    That turn opens with a one-line introduction, which is for the user
    reading the new expert's chat. A scheduled or automated turn has nobody
    reading, so its task starts with the work.
    """
    if is_unattended_turn():
        return False
    return not await has_chat_with(user_id, expert_id)


def is_card_retry(session: ChatSession, expert_name: str) -> bool:
    """Whether the turn answers the hire card's Try again for *expert_name*.

    Try again reaches the new expert through Otto and ``delegate_to_expert``,
    so this is how that path tells the card's hand-off from any other
    delegation. The text is the one ``HandoffRetry.tsx`` sends; keep the two
    in step.
    """
    for message in reversed(session.messages):
        if message.role == "user":
            pattern = rf"Try handing .+ to {re.escape(expert_name)} again\."
            return re.fullmatch(pattern, (message.content or "").strip()) is not None
    return False


async def has_chat_with(user_id: str, expert_id: str) -> bool:
    """Whether the user has any chat with *expert_id* yet, delegated ones
    included: until they do, the expert's next turn is their first.

    A read that fails counts as "yes", the claim that can't mislead: a first
    turn without its introduction is a missed hello, while a "no chat yet"
    that isn't true sends the expert into a chat already under way.
    """
    try:
        sessions, _ = await get_user_sessions(
            user_id, limit=1, expert_id=expert_id, pinned_first=False
        )
    except Exception:
        logger.warning("Could not read whether an expert has a chat", exc_info=True)
        return True
    return bool(sessions)


async def resolve_target_expert(
    user_id: str, reference: str, session: ChatSession
) -> Expert | None:
    """Resolve a teammate by id, falling back to a unique name match.

    The roster block that carries expert ids is injected only into the first
    user message, so a session opened before the team was hired knows its
    teammates by name alone. An id miss therefore retries as a
    case-insensitive name lookup; an ambiguous name stays unresolved so the
    model is told of both (``unknown_target_message``) instead of the tool
    guessing between twins.

    ``Expert.id`` is a plain string column, so a bare name simply misses here
    rather than raising — which leaves any exception meaning a real database
    failure. Those propagate to the caller, whose handler says "try again"
    instead of the flat lie that the teammate does not exist.
    """
    expert = await experts_db().get_expert(user_id, reference, include_workflows=False)
    if expert is not None:
        return expert if await reaches_expert(user_id, expert, session) else None
    if not reference.strip():
        return None
    matches = await _named(
        user_id,
        reference,
        await experts_db().list_experts(
            user_id, with_metrics=False, organization_id=session.organization_id
        ),
        session,
    )
    return matches[0] if len(matches) == 1 else None


async def _named(
    user_id: str, name: str, experts: list[Expert], session: ChatSession
) -> list[Expert]:
    """The active ones called *name* that *session* may work with."""
    wanted = name.strip().casefold()
    return [
        expert
        for expert in experts
        if not expert.is_archived
        and expert.name.strip().casefold() == wanted
        and await reaches_expert(user_id, expert, session)
    ]


async def unknown_target_message(
    user_id: str,
    reference: str,
    exclude_expert_id: str | None,
    session: ChatSession,
) -> str:
    """A lookup-failure message that carries the roster the model is missing.

    Sessions older than the team never saw a ``<team_context>`` block, so a
    bare "no such expert" leaves the model with nothing to retry with.

    Only teammates who can actually take work are offered: a paused expert is
    refused by both delegation tools, so naming one here would just buy
    another failed call.
    """
    unknown = f"No active expert matching {reference!r} you can work with here."
    if why := why_own_team_only(session):
        unknown += (
            f" This chat can only work with its own team's experts, because {why}. "
            "If the user has such an expert elsewhere, they can ask it in a chat of "
            "their own in the AutoGPT app."
        )
    fallback = f"{unknown} Pick a teammate from your team context."
    try:
        experts = await experts_db().list_experts(
            user_id, with_metrics=False, organization_id=session.organization_id
        )
    except Exception as e:
        logger.warning(f"Roster lookup for delegation error failed: {e}")
        return fallback
    twins = await _named(user_id, reference, experts, session)
    if len(twins) > 1:
        return await _which_one(user_id, reference, twins)
    teammates = []
    for candidate in experts:
        if (
            not candidate.is_archived
            and candidate.id != exclude_expert_id
            and candidate.schedules_paused_at is None
            and await reaches_expert(user_id, candidate, session)
        ):
            teammates.append(candidate)
    if not teammates:
        return fallback
    roster = "; ".join(f"{e.name} (expert_id: {e.id})" for e in teammates)
    return f"{unknown} Use one of these expert_ids: {roster}."


async def _which_one(user_id: str, name: str, twins: list[Expert]) -> str:
    try:
        teams = await experts_db().expert_team_names(user_id, [e.id for e in twins])
    except Exception as e:
        logger.warning(f"Team names for a name two experts share failed: {e}")
        teams = {}
    each = "; ".join(
        f"{e.name}, {e.role}"
        f"{f', in the team {teams[e.id]}' if e.id in teams else ''}"
        f" (expert_id: {e.id})"
        for e in twins
    )
    return (
        f"The user has {len(twins)} experts called {name.strip()!r}: {each}. "
        "Unless it's clear from the chat which one is meant, ask them, naming the "
        "teams. Then use that expert_id."
    )


async def chain_refusal(
    user_id: str, session: ChatSession, target: Expert
) -> str | None:
    """Why *session* may not pass its task to *target*, or ``None`` if it may.

    Refuses a hop that would push the chain past its bound, and one that hands
    work to an expert already holding it further up the chain.

    Depth is read off the ``delegated_by_session_id`` provenance rather than a
    stored counter: a plain session pays nothing, and a delegated one pays at
    most ``MAX_DELEGATION_DEPTH`` cache-backed session reads. The ``seen`` set
    is belt-and-braces — provenance is written once at creation, but a
    traversal that trusts stored ids must not be able to spin.
    """
    seen = {session.session_id}
    parent_id = session.metadata.delegated_by_session_id
    depth = 0
    while parent_id and parent_id not in seen:
        depth += 1
        if depth >= MAX_DELEGATION_DEPTH:
            return (
                "This task has already been passed between teammates "
                f"{depth} times. Do as much as you can with it yourself "
                "instead of passing it on again."
            )
        seen.add(parent_id)
        parent = await get_chat_session(parent_id, user_id)
        if parent is None:
            break
        if parent.expert_id == target.id:
            return (
                f"{target.name} already has this task further up the chain, "
                "so passing it back would loop. Do what you can with it "
                "yourself instead."
            )
        parent_id = parent.metadata.delegated_by_session_id
    return None
