"""Which of a person's own experts a chat may work with.

A chat is in one place: an organization, and one of its teams or the
organization's own space, where the app opens. The person's experts are in a team
of the organization, General as a rule. So in a chat that only its person is in,
Otto works with their active experts anywhere in the same organization. The
expert works in its own team wherever it was asked from, since a chat with an
expert takes its place from the expert (`model.create_chat_session`).

In a chat with other people, what Otto brings in is read by all of them, so there
it is only the experts of the chat's own team. An API credential restricted to a
team reaches only that team's.
"""

from backend.api.features.experts.models import Expert
from backend.copilot.expert_context import works_in_organization
from backend.copilot.model import ChatSession, ChatSessionInfo
from backend.data.db_accessors import credit_db, experts_db


async def reaches_expert(user_id: str, expert: Expert, session: ChatSession) -> bool:
    """Whether *session*, a chat of *user_id*'s, may work with *expert*, one of
    their own."""
    return _reaches_team(expert.team_id, session) and await works_in_organization(
        user_id, expert, session.organization_id
    )


async def reaches_chat(
    user_id: str, chat: ChatSessionInfo, session: ChatSession
) -> bool:
    """Whether what *session* does may touch *chat*, another chat of *user_id*'s:
    one in the same place, or one with an expert *session* may work with, unless
    others are in it."""
    if chat.organization_id != session.organization_id:
        return False
    if chat.team_id == session.team_id:
        return True
    if chat.expert_id is None or not _alone_in_both(chat, session):
        return False
    expert = await experts_db().get_expert(
        user_id, chat.expert_id, include_workflows=False
    )
    return expert is not None and await reaches_expert(user_id, expert, session)


async def may_answer(user_id: str, chat: ChatSessionInfo, session: ChatSession) -> bool:
    """Whether *session* may write back to *chat*, which it could not reach by
    itself: Otto's in another place, say, that asked an expert something. Only the
    chat a message *session* received came from, by the server's stamp on it, and
    only while the person can still work where that chat is."""
    return (
        chat.organization_id is not None
        and chat.organization_id == session.organization_id
        and _alone_in_both(chat, session)
        and any(
            message.role == "user"
            and (message.metadata or {}).get("from_session_id") == chat.session_id
            for message in session.messages
        )
        and await credit_db().has_live_resource_access(
            user_id, chat.organization_id, chat.team_id, "execute"
        )
    )


async def experts_elsewhere(user_id: str, session: ChatSession) -> dict[str, str]:
    """The experts *session* may work with that are in another team than its own:
    expert id to team id."""
    if session.organization_id is None or session.is_multiplayer:
        return {}
    experts = await experts_db().list_experts(
        user_id, with_metrics=False, organization_id=session.organization_id
    )
    return {
        expert.id: expert.team_id
        for expert in experts
        if expert.team_id is not None
        and expert.team_id != session.team_id
        and await reaches_expert(user_id, expert, session)
    }


def _alone_in_both(chat: ChatSessionInfo, session: ChatSession) -> bool:
    """Nobody but their person reads either, and no credential keeps *session*
    to a team that isn't *chat*'s."""
    return not chat.is_multiplayer and _reaches_team(chat.team_id, session)


def _reaches_team(team_id: str | None, session: ChatSession) -> bool:
    if team_id == session.team_id:
        return True
    return not session.is_multiplayer and session.external_team_id_restriction in (
        None,
        team_id,
    )
