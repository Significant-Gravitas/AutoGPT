"""Starting a chat: who may start one with which expert, connection and
approval mode, and making it."""

import asyncio

from backend.api.features.experts import experts_db
from backend.api.features.experts.models import Expert
from backend.copilot.chats.models import (
    ChatCaller,
    ChatRoute,
    NewChat,
    OutgoingMessage,
    StartedChat,
)
from backend.copilot.chats.plan import admit_chat_turn, require_chatgpt_plan
from backend.copilot.chats.refusals import ChatNotMade, ChatRefusal
from backend.copilot.chats.send import send_message
from backend.copilot.chats.sessions import in_scope
from backend.copilot.chats.team_expert import (
    refuse_looser_mode,
    require_team_expert,
    team_expert_route,
)
from backend.copilot.config import CopilotLlmAuthProvider
from backend.copilot.gate.policy import DEFAULT_MODE, strictest_mode
from backend.copilot.model import (
    AutopilotMode,
    ChatSession,
    SessionIdConflictError,
    create_chat_session,
    get_or_create_client_chat_session,
)
from backend.copilot.transports import (
    ChatTransportResponse,
    get_chat_transports,
    is_deployment_chat_available,
)
from backend.util.exceptions import NewChatUnavailableError


async def start_chat(
    caller: ChatCaller, new: NewChat, first_message: OutgoingMessage
) -> StartedChat:
    """Start a cloud chat on the user's default connection, as the web
    chat's create does, and send it its first message, as the web chat's
    send does.

    A first message the chat refuses leaves the chat made: the refusal names
    it in ``details["chat_id"]``, and a retry with the same ``new.chat_id``
    adopts it and sends the message again.
    """
    route = await prepare_new_chat(
        caller, new.expert_id, None, autopilot_mode=new.autopilot_mode
    )
    chat = await create_cloud_chat(caller, new, route)
    try:
        outcome = await send_message(
            _first_sender(caller, chat), chat.session_id, first_message
        )
    except ChatRefusal as refusal:
        refusal.details["chat_id"] = chat.session_id
        raise
    return StartedChat(chat=chat, outcome=outcome)


def _first_sender(caller: ChatCaller, chat: ChatSession) -> ChatCaller:
    """Who sends the new chat its first message. An outside app's caller,
    as it is: its chat is in the workspace its credential acts in. AutoGPT's
    own caller, from the workspace the chat was made in: a private expert's
    chat is made in its expert's."""
    if caller.client is not None:
        return caller
    return caller.model_copy(
        update={
            "organization_id": chat.organization_id or caller.organization_id,
            "team_id": chat.team_id,
        }
    )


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

    An outside app starts chats only with its credential's workspace's
    experts, and its *autopilot_mode* is held to the mode the chat would start
    on without it.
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
        raise ChatRefusal("expert_not_found", 404, "Expert not found")
    if caller.client is not None and expert is not None:
        await _refuse_an_expert_of_another_workspace(caller, expert)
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
    if caller.client is not None and autopilot_mode is not None:
        _refuse_a_looser_mode(autopilot_mode, expert)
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


async def _refuse_an_expert_of_another_workspace(
    caller: ChatCaller, expert: Expert
) -> None:
    """An expert's chat is made, and runs, in its expert's organization and
    team, on their plan, memory, files and logins. So an outside app starts
    one only with an expert of the workspace its credential acts in, checked
    as a chat of that workspace is (``sessions.in_scope``). Any other expert
    is answered as one that doesn't exist."""
    if not await in_scope(
        caller.user_id, caller, expert.organization_id, expert.team_id, "execute"
    ):
        raise ChatRefusal("expert_not_found", 404, "Expert not found")


def _refuse_a_looser_mode(requested: AutopilotMode, expert: Expert | None) -> None:
    """An outside app may start a chat in the mode it would start on anyway,
    the expert's own default or the platform's, or in a stricter one; never
    in a looser one. Only the person changes a mode, in AutoGPT."""
    default = (expert.autopilot_mode if expert is not None else None) or DEFAULT_MODE
    if strictest_mode(requested, default) != requested:
        raise ChatRefusal(
            "mode_looser_than_default",
            403,
            f"The chat would start in {default}; an outside app can't start it "
            f"in the looser {requested}.",
        )


async def create_cloud_chat(
    caller: ChatCaller, new: NewChat, route: ChatRoute
) -> ChatSession:
    """Make the chat on *route*: a plain one, or one scoped to the user's
    expert, marked with the outside app the caller acts through, if any.

    ``new.chat_id`` makes the create idempotent: a retry after a lost
    response adopts the chat the first attempt committed (409 if the id is
    someone else's, scoped to another expert, or made by another kind of
    caller: another app's connection, or AutoGPT's own app).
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
                client=caller.client,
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
            client=caller.client,
        )
    except SessionIdConflictError as e:
        raise ChatRefusal("chat_id_in_use", 409, "Session id already in use") from e
    except experts_db.ExpertNotFoundError as e:
        raise ChatRefusal("expert_not_found", 404, "Expert not found") from e
    except experts_db.ExpertPrivateTenancyNotFoundError as e:
        raise ChatRefusal(
            "temporarily_unavailable",
            503,
            "Your expert workspace is still being set up. Try again shortly.",
        ) from e
    except NewChatUnavailableError as e:
        raise ChatNotMade(str(e)) from e


async def resolve_chat_route(
    user_id: str, route: ChatRoute | None, *, builder: bool = False
) -> ChatRoute:
    """The connection a new chat runs on: *route* if the caller picked one,
    else the user's default. A builder chat runs on the platform only."""
    chosen = route or ChatRoute()
    if chosen.auth_provider == "codex":
        await require_chatgpt_plan(user_id)
    if builder:
        if chosen.auth_provider != "platform" or chosen.credential_id is not None:
            raise ChatRefusal(
                "invalid_request",
                422,
                f"{chosen.auth_provider}_builder_session_unsupported",
            )
        if not is_deployment_chat_available():
            raise ChatRefusal(
                "connection_not_available", 503, "chat_transport_not_configured"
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
        raise ChatRefusal(
            "connection_choice_needed", 409, "chat_transport_selection_required"
        )
    raise ChatRefusal("connection_not_available", 503, "chat_transport_not_configured")


def _picked_route(
    route: ChatRoute, transports: list[ChatTransportResponse]
) -> ChatRoute:
    auth_provider: CopilotLlmAuthProvider = route.auth_provider
    credential_id = route.credential_id
    if auth_provider == "platform" and credential_id is not None:
        raise ChatRefusal("invalid_request", 422, "codex_credential_not_allowed")
    if auth_provider != "platform" and credential_id is None:
        raise ChatRefusal(
            "invalid_request", 422, f"{auth_provider}_credential_required"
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
            raise ChatRefusal(
                "connection_not_available",
                404,
                f"{auth_provider}_credential_not_found",
            )
        raise ChatRefusal(
            "connection_not_available", 503, "chat_transport_not_configured"
        )
    return route


async def _new_chat_expert(user_id: str, expert_id: str | None) -> Expert | None:
    if expert_id is None:
        return None
    return await experts_db.get_expert(user_id, expert_id)
