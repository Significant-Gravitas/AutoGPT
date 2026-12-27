"""HTTP routes for the people in a chat.

Adding someone makes a chat multiplayer: they see it in their own list, read
all of it, and talk to Otto in it. Anyone in the chat may add people from its
organization (and its team, when it has one). Its creator may take anyone
out; everyone else may only leave. See ``backend.copilot.participants_db``.
"""

from contextlib import asynccontextmanager
from typing import Annotated, AsyncIterator, Literal

from autogpt_libs import auth
from fastapi import APIRouter, Depends, HTTPException, Path, Query, Security
from pydantic import BaseModel, Field

from backend.copilot import participants_db, shared_copy
from backend.copilot.model import (
    ChatSessionInfo,
    get_chat_session_metadata,
    invalidate_session_cache,
)
from backend.copilot.onboarding_interview import is_onboarding_interview
from backend.copilot.participants_db import MAX_CHAT_PARTICIPANTS, ChatParticipant
from backend.data.db_accessors import (
    LiveResourceAccessRevoked,
    chat_db,
    require_exact_chat_session_scope,
)
from backend.data.entitlement import enforce_payment_paywall
from backend.data.tenancy import (
    has_live_resource_access,
    live_resource_permission_barrier,
)
from backend.util.text_limits import IDText

router = APIRouter(tags=["chat", "participants"])

_view_resource_context = auth.requires_resource_permission(
    auth.OrgAction.VIEW_RESOURCES,
    auth.TeamAction.VIEW_AGENTS,
)
_execute_resource_context = auth.requires_resource_permission(
    auth.OrgAction.EXECUTE_RESOURCES,
    auth.TeamAction.EXECUTE_AGENTS,
)


class ChatParticipantsResponse(BaseModel):
    is_multiplayer: bool
    owner_user_id: str
    participants: list[ChatParticipant] = Field(
        description="Everyone in the chat now, its creator first; empty while "
        "it is still only its creator's."
    )
    max_participants: int = MAX_CHAT_PARTICIPANTS


class AddChatParticipantsRequest(BaseModel):
    user_ids: list[IDText] = Field(min_length=1, max_length=MAX_CHAT_PARTICIPANTS)


class SharedCopyRequest(BaseModel):
    user_ids: list[IDText] = Field(min_length=1, max_length=MAX_CHAT_PARTICIPANTS)
    history: shared_copy.History = "all"
    from_sequence: int | None = Field(
        default=None, ge=0, description="The user message to start from."
    )


class SharedCopyResponse(BaseModel):
    session_id: str


@router.get("/sessions/{session_id}/participants")
async def list_participants(
    session_id: Annotated[str, Path],
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_view_resource_context)],
) -> ChatParticipantsResponse:
    """Who is in the chat."""
    async with _live_chat_people_action(session_id, user_id, ctx, "view") as session:
        return await _participants_response(session)


@router.post(
    "/sessions/{session_id}/participants",
    responses={
        404: {"description": "Chat not found"},
        409: {"description": "The chat is full, or is private with messages in it"},
        422: {"description": "The chat or these people can't be added to"},
    },
)
async def add_participants(
    session_id: Annotated[str, Path],
    request: AddChatParticipantsRequest,
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_execute_resource_context)],
) -> ChatParticipantsResponse:
    """Add people to a multiplayer chat, or to a new chat with nothing in it
    yet. A private chat that has messages is shared as a copy instead
    (``POST .../shared-copies``), so its history goes only as far as its
    creator chooses."""
    async with _live_chat_people_action(session_id, user_id, ctx, "execute") as session:
        _refuse_unshareable(session)
        if not session.is_multiplayer and await chat_db().get_next_sequence(session_id):
            raise HTTPException(
                status_code=409,
                detail="This chat already has messages. Share a copy of it "
                "instead, so you choose how much of it they see.",
            )
        await refuse_people_outside(session, request.user_ids)
        try:
            await participants_db.add_chat_participants(
                session_id, session.user_id, user_id, request.user_ids
            )
        except participants_db.ChatFullError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        # The cached copy of the chat still says it is only its creator's.
        await invalidate_session_cache(session_id)
        updated = session.model_copy(update={"is_multiplayer": True})
        return await _participants_response(updated)


@router.get("/sessions/{session_id}/shared-copies/preview")
async def preview_shared_copy(
    session_id: Annotated[str, Path],
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_view_resource_context)],
    history: shared_copy.History = Query(default="all"),
    from_sequence: int | None = Query(default=None, ge=0),
) -> shared_copy.SharedCopyPreview:
    """What a shared copy of the chat would show the people added to it."""
    async with _live_chat_people_action(session_id, user_id, ctx, "view"):
        try:
            return await shared_copy.preview_shared_copy(
                session_id, history, from_sequence
            )
        except shared_copy.HistoryChoiceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post(
    "/sessions/{session_id}/shared-copies",
    # A new chat holding a copy of this one's history, like a workflow's fork.
    dependencies=[Depends(enforce_payment_paywall)],
    responses={
        404: {"description": "Chat not found"},
        409: {"description": "Too many people"},
        422: {"description": "These people or this history can't be shared"},
    },
)
async def create_shared_copy(
    session_id: Annotated[str, Path],
    request: SharedCopyRequest,
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_execute_resource_context)],
) -> SharedCopyResponse:
    """Start a multiplayer chat with these people from this chat, carrying as
    much of its history as asked. This chat itself stays as it was."""
    async with _live_chat_people_action(session_id, user_id, ctx, "execute") as session:
        _refuse_unshareable(session)
        await refuse_people_outside(session, request.user_ids)
        try:
            new_session_id = await shared_copy.share_as_copy(
                session,
                user_id,
                request.user_ids,
                request.history,
                request.from_sequence,
            )
        except shared_copy.HistoryChoiceError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except participants_db.ChatFullError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
    return SharedCopyResponse(session_id=new_session_id)


@router.delete(
    "/sessions/{session_id}/participants/{participant_user_id}",
    responses={404: {"description": "Not in this chat"}},
)
async def remove_participant(
    session_id: Annotated[str, Path],
    participant_user_id: Annotated[str, Path],
    user_id: Annotated[str, Security(auth.get_user_id)],
    ctx: Annotated[auth.RequestContext, Security(_view_resource_context)],
) -> ChatParticipantsResponse:
    """Take someone out of the chat. Its creator may take out anyone else;
    everyone else may only take themselves out."""
    async with _live_chat_people_action(session_id, user_id, ctx, "view") as session:
        if participant_user_id == session.user_id:
            raise HTTPException(
                status_code=422,
                detail="The person who started a chat can't leave it.",
            )
        if user_id not in (session.user_id, participant_user_id):
            raise HTTPException(
                status_code=403,
                detail="Only the person who started this chat can remove others.",
            )
        if not await participants_db.remove_chat_participant(
            session_id, participant_user_id
        ):
            raise HTTPException(status_code=404, detail="Not in this chat")
        if participant_user_id == user_id:
            return ChatParticipantsResponse(
                is_multiplayer=True, owner_user_id=session.user_id, participants=[]
            )
        return await _participants_response(session)


@asynccontextmanager
async def _live_chat_people_action(
    session_id: str,
    user_id: str,
    ctx: auth.RequestContext,
    access: Literal["view", "execute"],
) -> AsyncIterator[ChatSessionInfo]:
    """The chat, once this person is shown to be in it, within the request's
    organization and team and still allowed *access* there."""
    session = await get_chat_session_metadata(session_id, user_id, participants=True)
    if (
        session is None
        or session.organization_id != ctx.org_id
        or (ctx.team_id is not None and session.team_id != ctx.team_id)
    ):
        raise HTTPException(status_code=404, detail="Chat not found")
    org_action, team_action = _PERMISSIONS[access]
    try:
        async with live_resource_permission_barrier(
            user_id,
            session.organization_id,
            session.team_id,
            org_action,
            team_action,
        ) as allowed:
            if not allowed:
                raise LiveResourceAccessRevoked("workspace_access_revoked")
            await require_exact_chat_session_scope(
                session_id,
                user_id,
                session.organization_id,
                session.team_id,
                participants=True,
            )
            yield session
    except LiveResourceAccessRevoked as exc:
        raise HTTPException(status_code=404, detail="Chat not found") from exc


_PERMISSIONS = {
    "view": (auth.OrgAction.VIEW_RESOURCES, auth.TeamAction.VIEW_AGENTS),
    "execute": (auth.OrgAction.EXECUTE_RESOURCES, auth.TeamAction.EXECUTE_AGENTS),
}


async def refuse_people_outside(session: ChatSessionInfo, user_ids: list[str]) -> None:
    """422 unless everyone can run things in the chat's organization and team."""
    for person in set(user_ids):
        if not await has_live_resource_access(
            person, session.organization_id, session.team_id, "execute"
        ):
            raise HTTPException(
                status_code=422,
                detail="Everyone you add has to be a member of this chat's "
                "organization, and of its team if it has one.",
            )


def _refuse_unshareable(session: ChatSessionInfo) -> None:
    # An onboarding interview belongs to sign-up and takes only its owner's
    # own messages, so nobody joins it or gets a copy, as no link shares it.
    if session.archived_at is not None or is_onboarding_interview(session):
        raise HTTPException(status_code=404, detail="Chat not found")
    # `team_expert` stays when the expert is gone, and `expert_id` doesn't.
    if session.expert_id is not None or session.metadata.team_expert:
        raise HTTPException(
            status_code=422,
            detail="Chats with an expert can't have other people in them yet.",
        )
    if session.metadata.execution_target.kind == "local":
        raise HTTPException(
            status_code=422,
            detail="Chats on someone's computer can't have other people in them yet.",
        )
    if session.organization_id is None:
        raise HTTPException(
            status_code=422,
            detail="This chat isn't in an organization, so it can't have other "
            "people in it.",
        )


async def _participants_response(session: ChatSessionInfo) -> ChatParticipantsResponse:
    participants = (
        await participants_db.list_chat_participants(session.session_id)
        if session.is_multiplayer
        else []
    )
    return ChatParticipantsResponse(
        is_multiplayer=session.is_multiplayer,
        owner_user_id=session.user_id,
        participants=participants,
    )
