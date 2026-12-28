"""Finding a user's chat, and whether they may still send to it."""

from fastapi import HTTPException

from backend.api.features.experts import experts_db
from backend.copilot.chats.models import ChatScope
from backend.copilot.chats.team_expert import require_team_expert
from backend.copilot.constants import ANOTHER_PERSONS_COMPUTER
from backend.copilot.model import ChatSessionInfo, get_chat_session_metadata
from backend.data.tenancy import ResourceAccess, has_live_resource_access
from backend.util.exceptions import NotFoundError


async def get_owned_chat(
    session_id: str,
    user_id: str,
    scope: ChatScope | None = None,
    access: ResourceAccess = "view",
    *,
    participants: bool = False,
) -> ChatSessionInfo:
    """The chat's metadata, if the chat is *user_id*'s, or, with
    *participants*, a multiplayer chat they are in.

    With *scope*, the chat must also be in the workspace the request names,
    and *user_id* must still have *access* to the chat's workspace. A chat with
    a team's expert always needs that access: it holds what the team's accounts
    answered, and leaving the team ends it.

    Metadata only: a caller that needs the messages loads them with
    ``get_chat_session``, so an ownership check skips a multi-KB cache read.
    Raises :class:`NotFoundError` for a missing chat, for another user's, and
    for one outside *scope*.
    """
    session = await get_chat_session_metadata(
        session_id, user_id, participants=participants
    )
    if not session:
        raise NotFoundError(f"Session {session_id} not found.")
    if scope is None and session.metadata.team_expert:
        scope = _own_scope(session)
    if scope is not None and not await _in_scope(session, user_id, scope, access):
        raise NotFoundError(f"Session {session_id} not found.")
    return session


async def get_chat_for_its_computer(session_id: str, user_id: str) -> ChatSessionInfo:
    """The user's chat, for what shows its computer or the screen.

    A chat with a team's expert stays readable for its person while they are in
    the team, but its computer is the expert's at work: it's shown only while they
    may go on with the chat. Raises :class:`NotFoundError` otherwise.
    """
    session = await get_owned_chat(session_id, user_id)
    if session.metadata.team_expert:
        try:
            await _refuse_unwritable_expert(session, user_id)
        except HTTPException as refusal:
            raise NotFoundError(f"Session {session_id} not found.") from refusal
    return session


async def get_writable_chat(
    session_id: str,
    user_id: str,
    scope: ChatScope | None = None,
    *,
    participants: bool = False,
) -> ChatSessionInfo:
    """The user's chat, if they may still send to it.

    A chat of a reset expert is archived and closed. An expert's chat is
    writable only while the user still owns the expert and has it hired. A chat
    on someone's computer is writable by the person who started it only, and a
    run of a team expert's routine by nobody.
    *scope* and *participants* as in :func:`get_owned_chat`; sending needs
    ``execute`` access.
    """
    session = await get_owned_chat(
        session_id, user_id, scope, access="execute", participants=participants
    )
    _refuse_archived(session)
    if session.is_on_someone_elses_computer(user_id):
        raise HTTPException(status_code=409, detail=ANOTHER_PERSONS_COMPUTER)
    _refuse_a_routines_run(session)
    await _refuse_unwritable_expert(session, user_id)
    return session


def _own_scope(session: ChatSessionInfo) -> ChatScope:
    if session.organization_id is None:
        raise NotFoundError(f"Session {session.session_id} not found.")
    return ChatScope(organization_id=session.organization_id, team_id=session.team_id)


async def _in_scope(
    session: ChatSessionInfo, user_id: str, scope: ChatScope, access: ResourceAccess
) -> bool:
    """Whether the chat is in the workspace *scope* names, and *user_id* may
    still take *access* in the chat's own."""
    if session.organization_id != scope.organization_id:
        return False
    if scope.team_id is not None and session.team_id != scope.team_id:
        return False
    return await has_live_resource_access(
        user_id, scope.organization_id, session.team_id, access
    )


def _refuse_archived(session: ChatSessionInfo) -> None:
    """A reset expert's archived chat cannot be continued."""
    if session.archived_at is not None:
        raise NotFoundError(f"Session {session.session_id} not found.")


A_ROUTINES_RUN = (
    "This chat is a run of a routine, so nobody can write in it. Start a chat of your "
    "own with the expert instead."
)


def _refuse_a_routines_run(session: ChatSessionInfo) -> None:
    metadata = session.metadata
    if metadata.team_expert and metadata.team_routine_id is not None:
        raise HTTPException(status_code=409, detail=A_ROUTINES_RUN)


async def _refuse_unwritable_expert(session: ChatSessionInfo, user_id: str) -> None:
    """Refuse writes to an expert's chat that *user_id* may no longer write to.

    A plain (non-expert) chat is always writable and returns early. For an
    expert's chat the expert has to still be owned by *user_id* and still be
    hired: fired, template, deleted, and other people's experts all fail, and
    all fail as the same non-enumerable 404. A chat with a team's expert needs
    *user_id* to be in that team still, and never turns into a plain one.
    """
    if session.metadata.team_expert:
        if session.expert_id is None:
            raise HTTPException(status_code=404, detail="Expert not found")
        await require_team_expert(user_id, session.expert_id)
        return
    if session.expert_id is None:
        return
    if not await experts_db.owns_active_expert(user_id, session.expert_id):
        raise HTTPException(status_code=404, detail="Expert not found")
