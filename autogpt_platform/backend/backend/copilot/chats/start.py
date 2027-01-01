"""Starting a chat: who may start one with which expert and connection, and
making it."""

import asyncio

from fastapi import HTTPException

from backend.api.features.chat.admission import admit_chat_turn
from backend.api.features.experts import experts_db
from backend.api.features.experts.models import Expert
from backend.copilot.chats.models import (
    ChatCaller,
    ChatRoute,
    NewChat,
    OutgoingMessage,
    StartedChat,
)
from backend.copilot.chats.send import send_message
from backend.copilot.chats.team_expert import (
    refuse_looser_mode,
    require_team_expert,
    team_expert_route,
)
from backend.copilot.config import CopilotLlmAuthProvider
from backend.copilot.model import (
    AutopilotMode,
    ChatSession,
    SessionIdConflictError,
    create_chat_session,
    get_or_create_client_chat_session,
)
from backend.copilot.transports import (
    ChatTransportResponse,
    automatic_default,
    get_chat_transports,
    is_deployment_chat_available,
)
from backend.integrations.codex.access import enforce_codex_access_http


async def start_chat(
    caller: ChatCaller, new: NewChat, first_message: OutgoingMessage
) -> StartedChat:
    """Start a cloud chat, as the web chat's create does, and send it its
    first message, as the web chat's send does, in the workspace the chat was
    made in: a private expert's chat is made in its expert's."""
    route = await prepare_new_chat(
        caller, new.expert_id, new.route, autopilot_mode=new.autopilot_mode
    )
    chat = await create_cloud_chat(caller, new, route)
    sender = caller.model_copy(
        update={
            "organization_id": chat.organization_id or caller.organization_id,
            "team_id": chat.team_id,
        }
    )
    outcome = await send_message(sender, chat.session_id, first_message)
    return StartedChat(chat=chat, outcome=outcome)


async def prepare_new_chat(
    caller: ChatCaller,
    expert_id: str | None,
    route: ChatRoute | None,
    *,
    builder: bool = False,
    autopilot_mode: AutopilotMode | None = None,
    local: bool = False,
    kickoff: bool = False,
) -> ChatRoute:
    """Check a new chat may be made, and resolve the connection it runs on.

    The expert and the connection don't depend on each other, so they are
    looked up side by side. Both lookups end before either is acted on, and
    the expert's failures come first: a failed lookup, then a missing or
    archived expert (404, or 409 saying why when the id is a team's expert the
    caller may see and not chat with), then the connection's error. The plan of
    the organization the chat will run in then admits it.

    A chat with a team's expert runs on the platform's connection, and what it
    can't be is refused with a 409: one on the caller's own computer (*local*),
    a private expert's first chat (*kickoff*), or one on a looser approval mode
    than the team's managers set (``team_expert.py``).
    """
    user_id = caller.user_id
    expert, resolved = await asyncio.gather(
        _new_chat_expert(user_id, expert_id),
        resolve_chat_route(user_id, route, builder=builder),
        return_exceptions=True,
    )
    if isinstance(expert, BaseException):
        raise expert
    if expert is not None and expert.is_archived:
        raise HTTPException(status_code=404, detail="Expert not found")
    # Asked only for an id that isn't one of their own experts.
    team_expert = (
        await require_team_expert(user_id, expert_id)
        if expert_id is not None and expert is None
        else None
    )
    if team_expert is not None:
        # Never the person's default sign-in, which *resolved* may be.
        resolved = team_expert_route(route, local=local, kickoff=kickoff)
        if autopilot_mode:
            await refuse_looser_mode(user_id, team_expert.expert_id, autopilot_mode)
    if isinstance(resolved, BaseException):
        raise resolved
    if local and resolved.auth_provider == "xai":
        # Grok runs on the baseline engine, which can't reach the computer.
        if route is not None:
            raise HTTPException(status_code=422, detail="xai_local_pc_unsupported")
        resolved = await _local_pc_route(user_id)
    # A private expert's chat runs in the organization the expert was hired
    # into, so that one's plan decides, as for every message after it,
    # whichever organization the request names.
    theirs = team_expert or expert
    await admit_chat_turn(
        user_id,
        theirs.organization_id if theirs is not None else caller.organization_id,
        route=resolved.auth_provider,
        action="start chats",
        on_screen=caller.organization_id,
    )
    return resolved


async def _local_pc_route(user_id: str) -> ChatRoute:
    """What a Local PC chat runs on when the saved default is an xAI key: the
    connection the user would have had without it, among those that can reach
    the computer."""
    others = [
        transport
        for transport in await get_chat_transports(user_id)
        if transport.auth_provider not in ("xai", "microsoft_365_copilot")
    ]
    fallback = automatic_default(others)
    if fallback is None:
        raise HTTPException(status_code=422, detail="xai_local_pc_unsupported")
    return await resolve_chat_route(
        user_id,
        ChatRoute(
            auth_provider=fallback.auth_provider,
            credential_id=fallback.credential_id,
        ),
    )


async def create_cloud_chat(
    caller: ChatCaller, new: NewChat, route: ChatRoute
) -> ChatSession:
    """Make the chat: a plain one, or one scoped to the user's expert.

    ``new.chat_id`` makes the create idempotent: a retry after a lost
    response adopts the chat the first attempt committed (409 if the id is
    someone else's or scoped to another expert).
    """
    try:
        if new.chat_id:
            return await get_or_create_client_chat_session(
                caller.user_id,
                new.chat_id,
                dry_run=new.dry_run,
                organization_id=caller.organization_id,
                team_id=caller.team_id,
                llm_auth_provider=route.auth_provider,
                llm_credential_id=route.credential_id,
                expert_id=new.expert_id,
                autopilot_mode=new.autopilot_mode,
            )
        return await create_chat_session(
            caller.user_id,
            dry_run=new.dry_run,
            organization_id=caller.organization_id,
            team_id=caller.team_id,
            llm_auth_provider=route.auth_provider,
            llm_credential_id=route.credential_id,
            expert_id=new.expert_id,
            autopilot_mode=new.autopilot_mode,
        )
    except SessionIdConflictError as e:
        raise HTTPException(status_code=409, detail="Session id already in use") from e
    except experts_db.ExpertNotFoundError as e:
        raise HTTPException(status_code=404, detail="Expert not found") from e
    except experts_db.ExpertPrivateTenancyNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail="Your expert workspace is still being set up. Try again shortly.",
        ) from e


async def resolve_chat_route(
    user_id: str, route: ChatRoute | None, *, builder: bool = False
) -> ChatRoute:
    """The connection a new chat runs on: *route* if the caller picked one,
    else the user's default. A builder chat runs on the platform only."""
    chosen = route or ChatRoute()
    if chosen.auth_provider == "codex":
        await enforce_codex_access_http(user_id)
    if builder:
        if chosen.auth_provider != "platform" or chosen.credential_id is not None:
            raise HTTPException(
                status_code=422,
                detail=f"{chosen.auth_provider}_builder_session_unsupported",
            )
        if not is_deployment_chat_available():
            raise HTTPException(
                status_code=503,
                detail="chat_transport_not_configured",
            )
        return ChatRoute()

    transports = await get_chat_transports(user_id)
    if route is not None:
        return _picked_route(route, transports)
    default_route = next(
        (transport for transport in transports if transport.default),
        None,
    )
    if default_route is not None:
        return ChatRoute(
            auth_provider=default_route.auth_provider,
            credential_id=default_route.credential_id,
        )
    if any(transport.available for transport in transports):
        raise HTTPException(
            status_code=409,
            detail="chat_transport_selection_required",
        )
    raise HTTPException(
        status_code=503,
        detail="chat_transport_not_configured",
    )


def _picked_route(
    route: ChatRoute, transports: list[ChatTransportResponse]
) -> ChatRoute:
    auth_provider: CopilotLlmAuthProvider = route.auth_provider
    credential_id = route.credential_id
    if auth_provider == "platform" and credential_id is not None:
        raise HTTPException(
            status_code=422,
            detail="codex_credential_not_allowed",
        )
    if auth_provider != "platform" and credential_id is None:
        raise HTTPException(
            status_code=422,
            detail=f"{auth_provider}_credential_required",
        )
    selected_route = next(
        (
            transport
            for transport in transports
            if transport.auth_provider == auth_provider
            and transport.credential_id == credential_id
            and transport.available
        ),
        None,
    )
    if selected_route is None:
        if auth_provider != "platform":
            raise HTTPException(
                status_code=404,
                detail=f"{auth_provider}_credential_not_found",
            )
        raise HTTPException(
            status_code=503,
            detail="chat_transport_not_configured",
        )
    return route


async def _new_chat_expert(user_id: str, expert_id: str | None) -> Expert | None:
    if expert_id is None:
        return None
    return await experts_db.get_expert(user_id, expert_id)
