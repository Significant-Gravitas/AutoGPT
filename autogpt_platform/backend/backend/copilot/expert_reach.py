"""Which of a person's own experts, and of their chats with them, a chat may work
with.

A chat is in one place: an organization, and one of its teams or the
organization's own space, where the app opens. The person's experts are in a team
of the organization, General as a rule, or in that space too. So in a chat that
only its person is in, Otto works with their active experts anywhere in the same
organization. The expert works in its own place wherever it was asked from, since
a chat with an expert takes its place from the expert (`model.create_chat_session`).

In a chat with other people, what Otto brings in is read by all of them, so there
it is only the experts of the chat's own team (`own_team_only`). The same goes for
an API credential restricted to a team, and for whatever such a chat hands on.
"""

import asyncio

from backend.api.features.experts.models import Expert
from backend.copilot.context import get_current_envelope, set_current_envelope
from backend.copilot.db import MAX_LOADED_CHAT_MESSAGES
from backend.copilot.expert_context import works_in_organization
from backend.copilot.model import ChatSession, ChatSessionInfo
from backend.copilot.tree import TurnEnvelope
from backend.data.db_accessors import chat_db, credit_db, experts_db

# On a message one chat sends another: its answer is read by more than the person.
OWN_TEAM_ONLY_KEY = "own_team_only"


def own_team_only(session: ChatSession, envelope: TurnEnvelope | None = None) -> bool:
    """Whether *session* works with its own team's experts only: other people are
    in it, its credential is restricted to a team, or it works for a chat like
    that, however many hand-overs ago.

    A turn a tool starts carries the limit in its envelope, whichever tool that
    is, and a message to another chat says so itself. Before the turn's context is
    set, pass its *envelope*."""
    return why_own_team_only(session, envelope) is not None


def why_own_team_only(
    session: ChatSession, envelope: TurnEnvelope | None = None
) -> str | None:
    """The reason for `own_team_only`, to go on after "because"; None without one."""
    envelope = envelope or get_current_envelope()
    if session.external_team_id_restriction is not None:
        return "the access it was opened with is limited to that team"
    if session.is_multiplayer:
        return "more people than the user read it"
    if (envelope is not None and envelope.own_team_only) or any(
        (m.metadata or {}).get(OWN_TEAM_ONLY_KEY) for m in session.messages
    ):
        return "it works for a chat with that limit"
    return None


def carry_own_team_only(session: ChatSession) -> None:
    """Put the limit of *session* on the running turn, for the turns it starts.
    Asked before every tool call, as a message can bring it in the middle of one."""
    envelope = get_current_envelope()
    if envelope is None or envelope.own_team_only or not own_team_only(session):
        return
    set_current_envelope(envelope.model_copy(update={"own_team_only": True}))


async def reaches_expert(user_id: str, expert: Expert, session: ChatSession) -> bool:
    """Whether *session*, a chat of *user_id*'s, may work with *expert*, one of
    their own."""
    if expert.team_id != session.team_id and own_team_only(session):
        return False
    return await works_in_organization(user_id, expert, session.organization_id)


async def experts_elsewhere(
    user_id: str, session: ChatSession, *, expert_id: str | None = None
) -> dict[str, str | None]:
    """The experts *session* may work with that are in another place than its own,
    or the one *expert_id* names, if it is: expert id to team id, None for one in
    the organization's own space. The same experts `reaches_expert` lets it hand
    work to, or their answers could not be read."""
    if session.organization_id is None or own_team_only(session):
        return {}
    if expert_id is None:
        experts = await experts_db().list_experts(
            user_id, with_metrics=False, organization_id=session.organization_id
        )
    else:
        one = await experts_db().get_expert(user_id, expert_id, include_workflows=False)
        experts = [one] if one else []
    others = [expert for expert in experts if expert.team_id != session.team_id]
    reached = await asyncio.gather(
        *(
            works_in_organization(user_id, expert, session.organization_id)
            for expert in others
        )
    )
    return {
        expert.id: expert.team_id for expert, reaches in zip(others, reached) if reaches
    }


def chat_in_reach(
    chat: ChatSessionInfo, session: ChatSession, elsewhere: dict[str, str | None]
) -> bool:
    """Whether what *session* does may touch *chat*, another chat of its person's:
    one in the same place, or one that only they are in, with an expert *elsewhere*
    (`experts_elsewhere`), in that expert's place. Never one with an expert a team
    owns, also once that is gone: it holds what the team's accounts answered."""
    if chat.organization_id != session.organization_id or chat.metadata.team_expert:
        return False
    if chat.team_id == session.team_id:
        return True
    return (
        chat.expert_id is not None
        and not chat.is_multiplayer
        and chat.expert_id in elsewhere
        and elsewhere[chat.expert_id] == chat.team_id
    )


async def reaches_chat(
    user_id: str, chat: ChatSessionInfo, session: ChatSession
) -> bool:
    """`chat_in_reach` for one chat."""
    if chat_in_reach(chat, session, {}):
        return True
    if chat.organization_id != session.organization_id or chat.expert_id is None:
        return False
    elsewhere = await experts_elsewhere(user_id, session, expert_id=chat.expert_id)
    return chat_in_reach(chat, session, elsewhere)


async def still_reaches(user_id: str, chat_id: str, session: ChatSession) -> bool:
    """`reaches_chat`, asked again once an answer was waited for: the person can
    lose the expert's team meanwhile, and others can join *session*."""
    chat, now = await asyncio.gather(
        chat_db().get_chat_session_metadata(chat_id),
        chat_db().get_chat_session_metadata(session.session_id),
    )
    if chat is None or now is None:
        return False
    return await reaches_chat(
        user_id, chat, session.model_copy(update={"is_multiplayer": now.is_multiplayer})
    )


async def may_answer(user_id: str, chat: ChatSessionInfo, session: ChatSession) -> bool:
    """Whether *session* may write back to *chat*, which it could not reach by
    itself: Otto's in another place, say, that asked an expert something. Only the
    chat a message *session* received came from, by the server's stamp on it, and
    only while the person can still work where that chat is."""
    return (
        chat.organization_id is not None
        and chat.organization_id == session.organization_id
        and not chat.is_multiplayer
        and not own_team_only(session)
        and await _was_written_to_by(chat, session)
        and await credit_db().has_live_resource_access(
            user_id, chat.organization_id, chat.team_id, "execute"
        )
    )


async def _was_written_to_by(chat: ChatSessionInfo, session: ChatSession) -> bool:
    if any(
        message.role == "user"
        and (message.metadata or {}).get("from_session_id") == chat.session_id
        for message in session.messages
    ):
        return True
    # A longer chat is loaded from its end, and the message can lie before that.
    if len(session.messages) < MAX_LOADED_CHAT_MESSAGES:
        return False
    return await chat_db().has_message_from_session(session.session_id, chat.session_id)
