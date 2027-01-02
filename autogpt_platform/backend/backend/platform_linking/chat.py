"""Chat-turn orchestration for the platform bot bridge."""

import logging
from functools import partial
from typing import Awaitable, NamedTuple, TypeVar
from uuid import uuid4

from backend.api.features.store.exceptions import VirusDetectedError, VirusScanError
from backend.api.org_rollout import (
    background_start_refusal,
    count_refused_background_start,
)
from backend.copilot.active_turns import (
    ConcurrentTurnLimitError,
    ExpertAdmitLockTimeout,
    TurnSlot,
    acquire_turn_slot,
    get_inflight_turn_limit,
)
from backend.copilot.chat_platform_header import (
    bridge_lines,
    strip_chat_platform_header,
)
from backend.copilot.config import ChatConfig, CopilotLLMModel
from backend.copilot.executor.utils import dispatch_turn
from backend.copilot.limit_tracking import (
    LimitReading,
    track_chat_blocked,
    track_limit_exceeded,
)
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    append_and_save_message,
    create_chat_session,
    get_chat_session,
    get_user_sessions,
)
from backend.copilot.rate_limit import RateLimitExceeded, RateLimitUnavailable
from backend.copilot.service import EmptyUserMessage, normalise_user_message
from backend.copilot.transports import resolve_default_chat_route
from backend.copilot.tree import root_envelope
from backend.copilot.turn_queue import count_inflight_turns
from backend.data.acting_for import acting_for
from backend.data.db_accessors import (
    LiveResourceAccessRevoked,
    PlatformLinkLost,
    PlatformLinkOwnerGuard,
    credit_db,
    orgs_db,
    platform_linking_db,
    workspace_db,
)
from backend.data.entitlement import is_user_paywalled
from backend.data.entitlement_limits import check_rate_limit, get_global_rate_limits
from backend.data.scoped_writes import ScopedWriteRefused
from backend.data.tenancy import ResourceAccess
from backend.data.user import is_user_banned
from backend.util.exceptions import (
    DuplicateChatMessageError,
    NotFoundError,
    PlatformLinkUnconfirmedError,
)
from backend.util.settings import Settings
from backend.util.workspace import WorkspaceManager

from .chat_experts import (
    list_owner_experts,
    require_turn_expert,
    resolve_turn_model,
    session_reusable,
)
from .models import (
    BotChatRequest,
    BotExpert,
    ChatSessionSummary,
    ChatTurnHandle,
    EnsureSessionResult,
    ListUserChatsResponse,
    Platform,
    TurnDenial,
    WorkspaceUploadRequest,
    WorkspaceUploadResult,
)

logger = logging.getLogger(__name__)

CHAT_TOOL_CALL_ID = "chat_stream"
CHAT_TOOL_NAME = "chat"
T = TypeVar("T")


def _session_matches_scope(
    session: ChatSession | None,
    organization_id: str | None,
    team_id: str | None,
) -> bool:
    return session is not None and (
        session.organization_id,
        session.team_id,
    ) == (organization_id, team_id)


async def _default_scope(user_id: str) -> tuple[str | None, str | None]:
    return await orgs_db().get_user_default_team(user_id)


def _billing_url() -> str | None:
    """The platform billing page, or None when no frontend URL is configured
    (Discord rejects relative URLs on link buttons, so callers fall back to a
    plain-text message in that case)."""
    base = Settings().config.frontend_base_url
    return f"{base.rstrip('/')}/settings/billing" if base else None


def _unavailable_denial() -> TurnDenial:
    """The gate couldn't be evaluated (tier lookup or Redis unreachable). Fail
    closed with a retry nudge rather than letting an unmetered turn through —
    mirrors the web route's 503-on-lookup-failure behaviour."""
    return TurnDenial(
        reason="unavailable",
        message="Chat is temporarily unavailable — please try again in a moment.",
    )


def _organizations_off_denial() -> TurnDenial:
    """The organization rollout refused the turn in its chat's scope
    (`_start_refusal`)."""
    return TurnDenial(
        reason="organizations_off",
        message=(
            "Otto can't start this chat here because organizations aren't "
            "turned on for your account. Start a new chat to continue."
        ),
    )


def _empty_message_denial() -> TurnDenial:
    """The message has no text of its own once server-only blocks are removed."""
    return TurnDenial(
        reason="empty_message",
        message="That message is empty. Please send it again with some text.",
    )


def _rewritten_message_denial() -> TurnDenial:
    """Removing the message's server-only blocks would change the bot's lines."""
    return TurnDenial(
        reason="invalid_message",
        message="That message can't be sent as written. Please rephrase it and send it again.",
    )


def _normalise_bot_message(text: str) -> tuple[str, TurnDenial | None]:
    """``text`` as the engines read it, or why the turn is refused.

    Removing a server-only block may change the sender's words, never the
    bot's own header, labels or sections, and a turn needs something left
    beyond those.
    """
    try:
        message = normalise_user_message(text)
    except EmptyUserMessage:
        return text, _empty_message_denial()
    if bridge_lines(message) != bridge_lines(text):
        return text, _rewritten_message_denial()
    if not strip_chat_platform_header(message, bridge_origin=True).strip():
        return text, _empty_message_denial()
    return message, None


async def _check_ban(user_id: str) -> TurnDenial | None:
    """Fail closed on lookup failure, as the paywall check does."""
    try:
        banned = await is_user_banned(user_id)
    except Exception:
        logger.warning(
            f"evaluate_turn_gate: ban lookup failed for ...{user_id[-8:]}",
            exc_info=True,
        )
        return _unavailable_denial()
    if not banned:
        return None
    return TurnDenial(reason="banned", message="This account has been banned.")


async def _check_paywall(user_id: str, org_id: str | None) -> TurnDenial | None:
    """Subscription paywall check — fail closed on lookup failure."""
    try:
        paywalled = await is_user_paywalled(user_id, org_id)
    except Exception:
        # Tier lookup blip (Supabase / LD). The web maps this to a 503; fail
        # closed here too so a transient error can't bypass the paywall.
        logger.warning(
            "evaluate_turn_gate: paywall lookup failed for ...%s",
            user_id[-8:],
            exc_info=True,
        )
        return _unavailable_denial()
    if not paywalled:
        return None
    billing = _billing_url()
    return TurnDenial(
        reason="paywalled",
        message=(
            "Chatting with experts requires an active subscription. "
            "Upgrade your plan to start chatting."
        ),
        button_label="Subscribe" if billing else None,
        button_url=billing,
    )


async def _check_usage_limits(user_id: str, org_id: str | None) -> TurnDenial | None:
    """Daily/weekly USD-cap check — fail closed on any lookup failure."""
    cfg = ChatConfig()
    try:
        daily, weekly, _tier = await get_global_rate_limits(
            user_id,
            cfg.daily_cost_limit_microdollars,
            cfg.weekly_cost_limit_microdollars,
            org_id,
        )
        await check_rate_limit(
            user_id=user_id,
            daily_cost_limit=daily,
            weekly_cost_limit=weekly,
            expected_tier=_tier,
            org_id=org_id,
        )
    except RateLimitExceeded as exc:
        track_limit_exceeded(user_id, exc, surface="chat_bot")
        # str(exc) already reads e.g. "You've reached your daily usage limit.
        # Resets in 5h 30m." — exactly the window + countdown we want to show.
        billing = _billing_url()
        return TurnDenial(
            reason="rate_limited",
            message=str(exc),
            button_label="Upgrade for higher limits" if billing else None,
            button_url=billing,
        )
    except RateLimitUnavailable:
        return _unavailable_denial()
    except Exception:
        # Same fail-closed treatment as the paywall lookup: an unexpected
        # error (LD, config, Redis client) must not bypass the USD caps.
        logger.warning(
            "evaluate_turn_gate: rate limit check failed for ...%s",
            user_id[-8:],
            exc_info=True,
        )
        return _unavailable_denial()
    return None


async def evaluate_turn_gate(user_id: str) -> TurnDenial | None:
    """Apply the same ban, subscription paywall and usage limits as the web UI.

    The bot enqueues turns directly into the executor, bypassing the
    route-level paywall dependency and the dispatcher's rate-limit check, so
    without this a NO_TIER / over-cap user would get unmetered free usage.
    Returns a :class:`TurnDenial` to surface, or None when the turn may run.
    A bot conversation runs in the owner's personal organization (its default
    team, or a private expert's), so the owner's own plan decides.
    """
    return (
        await _check_ban(user_id)
        or await _check_paywall(user_id, None)
        or await _check_usage_limits(user_id, None)
    )


async def resolve_owner(
    platform: str, platform_server_id: str | None, platform_user_id: str
) -> str:
    """Resolve the AutoGPT user that owns a platform conversation.

    Server context → server owner. DM context → the DM-linked user.

    A closed account's links count as unlinked (``open_only``): account
    deletion unlinks the chat platforms only best effort, and the bot's turn
    gate checks the plan and usage, not a closed account, so a link that
    outlived the close must not run turns as the deleted user.
    """
    db = platform_linking_db()

    if platform_server_id:
        owner = await db.find_server_link_owner(
            platform, platform_server_id, open_only=True
        )
        if owner is None:
            raise NotFoundError("This server is not linked to an AutoGPT account.")
        return owner

    owner = await db.find_user_link_owner(platform, platform_user_id, open_only=True)
    if owner is None:
        raise NotFoundError("Your DMs are not linked to an AutoGPT account.")
    return owner


async def resolve_chat_owner(request: BotChatRequest) -> str:
    """Return the AutoGPT user ID that owns the platform conversation."""
    return await resolve_owner(
        request.platform.value,
        request.platform_server_id,
        request.platform_user_id,
    )


async def _has_live_access(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    access: ResourceAccess,
) -> bool:
    """Whether *user_id* may still act with *access* there, asked of the
    database manager. This process has no database of its own
    (`AppService.lifespan` connects Redis only), so a check from
    `backend.data.tenancy` would reach a client that isn't connected; and
    the writes that follow go through the database manager too, checked in
    their own call where they name a scope (`acting_for`)."""
    return await credit_db().has_live_resource_access(
        user_id, organization_id, team_id, access
    )


async def _link_still_owned(
    platform: str,
    platform_server_id: str | None,
    platform_user_id: str,
    owner_user_id: str,
) -> bool:
    """Whether the platform link still belongs to *owner_user_id*, read as
    `resolve_owner` reads it: a closed account's link counts as unlinked."""
    db = platform_linking_db()
    if platform_server_id:
        owner = await db.find_server_link_owner(
            platform, platform_server_id, open_only=True
        )
    else:
        owner = await db.find_user_link_owner(
            platform, platform_user_id, open_only=True
        )
    return owner == owner_user_id


async def _while_linked(
    platform: str,
    platform_server_id: str | None,
    platform_user_id: str,
    owner_user_id: str,
    action: Awaitable[T],
) -> T:
    """*action*, done for a platform link's owner only while the link is still
    theirs: checked before it starts, once a second while it runs, and after
    it ends (`PlatformLinkOwnerGuard`). Nothing is held, so an unlink waits for
    nothing; the action is stopped within a check of it. A link no longer
    theirs is a `NotFoundError`; a check that got no answer a
    `PlatformLinkUnconfirmedError`, which the bot is sent as such over the
    RPC, not as a bare `RuntimeError`."""
    link = PlatformLinkOwnerGuard(
        partial(
            _link_still_owned,
            platform,
            platform_server_id,
            platform_user_id,
            owner_user_id,
        ),
        f"{platform}:{platform_server_id or platform_user_id}",
    )
    try:
        return await link.run(action)
    except PlatformLinkLost as lost:
        raise NotFoundError("The platform link is no longer active.") from lost
    except LiveResourceAccessRevoked as unconfirmed:
        raise PlatformLinkUnconfirmedError(
            "The platform link couldn't be checked."
        ) from unconfirmed


async def upload_workspace_file(
    request: WorkspaceUploadRequest,
) -> WorkspaceUploadResult:
    """Store a user-attached file in the conversation owner's workspace.

    Runs the same machinery as the web upload endpoint
    (``WorkspaceManager.write_file`` → ClamAV scan → storage), so Otto can
    read the file during the turn. Failures map to a stable ``error`` code
    rather than raising, so one bad file doesn't sink the whole message.
    """
    owner_user_id = await resolve_owner(
        request.platform.value,
        request.platform_server_id,
        request.platform_user_id,
    )
    org_id, team_id = await _default_scope(owner_user_id)
    if request.session_id:
        # Same guard as ensure_chat_session / start_chat_turn: the session
        # must exist and belong to the owner, and a shared-server upload must
        # never land inside an expert-scoped session's folder.
        session = await get_chat_session(request.session_id, owner_user_id)
        if not _session_matches_scope(session, org_id, team_id) or (
            request.platform_server_id is not None
            and session is not None
            and session.expert_id is not None
        ):
            raise NotFoundError("The session for the uploaded files no longer exists.")
    # Reduce the filename to its basename so a (possibly hostile) client can't
    # traverse the workspace path or leak ".."/separators into the storage
    # backend. Workspace paths are POSIX, so split on "/" (after normalising
    # backslashes) rather than os.path. Reject "."/".." which survive that.
    safe_name = request.filename.replace("\\", "/").rsplit("/", 1)[-1]
    if safe_name in {"", ".", ".."}:
        safe_name = "file"
    try:

        async def write_upload():
            if not await _has_live_access(owner_user_id, org_id, team_id, "create"):
                raise NotFoundError(
                    "The session for the uploaded files no longer exists."
                )
            with acting_for(owner_user_id, org_id, team_id, "create"):
                workspace = await workspace_db().get_or_create_workspace(owner_user_id)
                manager = WorkspaceManager(
                    owner_user_id,
                    workspace.id,
                    request.session_id,
                    organization_id=org_id,
                    team_id=team_id,
                    access="create",
                )
                return await manager.write_file(
                    content=request.content,
                    filename=safe_name,
                    mime_type=request.mime_type,
                    metadata={"origin": "user-upload"},
                    overwrite=True,
                )

        stored = await _while_linked(
            request.platform.value,
            request.platform_server_id,
            request.platform_user_id,
            owner_user_id,
            write_upload(),
        )
    except VirusDetectedError:
        return WorkspaceUploadResult(filename=request.filename, error="virus_detected")
    except VirusScanError:
        return WorkspaceUploadResult(
            filename=request.filename, error="scan_unavailable"
        )
    except NotFoundError:
        # NotFoundError subclasses ValueError; let a missing user/workspace
        # propagate as a linking error instead of being mislabelled "rejected".
        raise
    except ValueError:
        # write_file raises ValueError for size / storage-quota limits.
        return WorkspaceUploadResult(filename=request.filename, error="rejected")
    except Exception:
        logger.exception("Workspace upload failed for %s", request.filename)
        return WorkspaceUploadResult(filename=request.filename, error="upload_failed")
    return WorkspaceUploadResult(filename=request.filename, file_id=stored.id)


class _SessionPlace(NamedTuple):
    """Where a bot conversation goes on: its session, or None when a new one
    is to be made (`_new_session`), and the organization and team it runs in.
    Named, so the two ids can't be swapped unnoticed."""

    session: ChatSession | None
    organization_id: str | None
    team_id: str | None


async def _reusable_session(
    owner_user_id: str,
    session_id: str | None,
    *,
    allow_expert_session: bool = True,
    expert_id: str | None = None,
) -> _SessionPlace:
    """The bot's cached session, when the conversation may go on in it, with
    the org and team it runs in; or no session, with the owner's default team,
    where the caller makes a new one (`_new_session`) once it knows the work
    may start there.

    The bot caches session IDs across turns and a cached session can be
    deleted from the web app in between: none is returned then, so the caller
    makes a new one and the conversation self-heals instead of erroring. Nor
    is a session bound to another expert than ``expert_id`` (or one this
    context may not reach), or one outside the owner's default team (see
    ``_session_in_scope``).
    """
    org_id, team_id = await _default_scope(owner_user_id)
    session = None
    if session_id:
        session = await get_chat_session(session_id, owner_user_id)
        if session is not None and not (
            _session_in_scope(session, org_id, team_id)
            and await session_reusable(
                session, owner_user_id, expert_id, allow_expert_session
            )
        ):
            session = None
    if session is None:
        return _SessionPlace(session=None, organization_id=org_id, team_id=team_id)
    if not await _has_live_access(
        owner_user_id, session.organization_id, session.team_id, "execute"
    ):
        raise NotFoundError("The selected workspace is no longer available.")
    runs_in_org, runs_in_team = await _turn_tenancy(owner_user_id, session)
    return _SessionPlace(
        session=session, organization_id=runs_in_org, team_id=runs_in_team
    )


async def _new_session(
    owner_user_id: str,
    org_id: str | None,
    team_id: str | None,
    source_platform: str,
    expert_id: str | None,
) -> ChatSession:
    """A new session for a bot conversation, in the owner's default team
    (`_reusable_session`)."""
    if not await _has_live_access(owner_user_id, org_id, team_id, "create"):
        raise NotFoundError("The selected workspace is no longer available.")
    llm_auth_provider, llm_credential_id = await resolve_default_chat_route(
        owner_user_id, organization_id=org_id
    )
    session = await create_chat_session(
        owner_user_id,
        dry_run=False,
        organization_id=org_id,
        team_id=team_id,
        source_platform=source_platform,
        llm_auth_provider=llm_auth_provider,
        llm_credential_id=llm_credential_id,
        expert_id=expert_id,
    )
    if not _session_in_scope(session, org_id, team_id):
        raise NotFoundError("The selected workspace is no longer available.")
    return session


def _session_in_scope(
    session: ChatSession | None,
    organization_id: str | None,
    team_id: str | None,
) -> bool:
    """Whether a bot conversation in the owner's default team may use this
    session: one of that team's own, or an expert session, which lives where
    its expert was hired (see ``_turn_tenancy``) and is checked for live
    access there."""
    return session is not None and (
        session.expert_id is not None
        or _session_matches_scope(session, organization_id, team_id)
    )


async def ensure_chat_session(
    platform: Platform,
    platform_user_id: str,
    platform_server_id: str | None,
    session_id: str | None,
    expert_id: str | None = None,
) -> EnsureSessionResult:
    """Resolve (or create) the session for a bot conversation.

    Called before uploading attachments so they can be written into the
    session folder — mirroring the web UI, which uploads into an already-open
    session so files land at /sessions/<id>/ where Otto reads them.

    Evaluates the turn gate first: a capped/paywalled user gets the denial
    back *before* any file is scanned or stored (the caller renders it and
    skips the upload + turn). ``start_chat_turn`` re-checks the gate as the
    authoritative enforcement point; this early check exists purely to spare
    the wasted upload.
    """
    owner_user_id = await resolve_owner(
        platform.value, platform_server_id, platform_user_id
    )

    async def ensure_linked_session() -> EnsureSessionResult:
        denial = await evaluate_turn_gate(owner_user_id)
        if denial is not None:
            logger.info(
                "Bot session request denied (%s) for user ...%s",
                denial.reason,
                owner_user_id[-8:],
            )
            return EnsureSessionResult(denial=denial)
        await require_turn_expert(owner_user_id, expert_id, platform_server_id)
        place = await _reusable_session(
            owner_user_id,
            session_id,
            allow_expert_session=platform_server_id is None,
            expert_id=expert_id,
        )
        # Asked before a session is made or a file stored, as the turn will
        # be (`start_chat_turn`), so a refused one leaves nothing behind.
        denial = await _start_refusal(
            owner_user_id, place.organization_id, place.team_id
        )
        if denial is not None:
            return EnsureSessionResult(denial=denial)
        session = place.session
        if session is None:
            session = await _new_session(
                owner_user_id,
                place.organization_id,
                place.team_id,
                platform.value.lower(),
                expert_id,
            )
        return EnsureSessionResult(session_id=session.session_id)

    return await _while_linked(
        platform.value,
        platform_server_id,
        platform_user_id,
        owner_user_id,
        ensure_linked_session(),
    )


async def start_chat_turn(request: BotChatRequest) -> ChatTurnHandle:
    """Prepare a copilot turn; caller subscribes via the returned handle.

    ``subscribe_from="0-0"`` on the handle means a late subscriber replays
    the full stream (Redis Streams, not pub/sub).
    """
    owner_user_id = await resolve_chat_owner(request)

    # Gate before touching the session / enqueue so a refused turn neither
    # persists a message nor runs the LLM.
    denial = await evaluate_turn_gate(owner_user_id)
    if denial is not None:
        logger.info(
            "Bot chat turn denied (%s) for user ...%s",
            denial.reason,
            owner_user_id[-8:],
        )
        return ChatTurnHandle(
            session_id="", turn_id="", user_id=owner_user_id, denial=denial
        )

    # The message is stored and run as the engines read it, the same as a
    # message sent from the web app; one that can't be is refused before any
    # session is touched.
    message, denial = _normalise_bot_message(request.message)
    if denial is not None:
        return ChatTurnHandle(
            session_id="", turn_id="", user_id=owner_user_id, denial=denial
        )
    request = request.model_copy(update={"message": message})

    async def start_linked_turn() -> ChatTurnHandle:
        # Bot turns share the owner's in-flight cap with every other turn source.
        inflight_cap = get_inflight_turn_limit()
        inflight = await count_inflight_turns(owner_user_id)
        if inflight >= inflight_cap:
            return _busy_handle(owner_user_id, inflight_cap, used=inflight)

        await require_turn_expert(
            owner_user_id, request.expert_id, request.platform_server_id
        )
        place = await _turn_session(request, owner_user_id)
        denial = await _start_refusal(
            owner_user_id, place.organization_id, place.team_id
        )
        if denial is not None:
            return ChatTurnHandle(
                session_id="", turn_id="", user_id=owner_user_id, denial=denial
            )
        session = place.session
        if session is None:
            # Made only once the turn may start there, so a refused turn
            # leaves no empty chat behind.
            session = await _new_session(
                owner_user_id,
                place.organization_id,
                place.team_id,
                request.platform.value.lower(),
                request.expert_id,
            )
        session_id = session.session_id
        model, notice = await resolve_turn_model(owner_user_id, request.model, session)

        if not await _has_live_access(
            owner_user_id, session.organization_id, session.team_id, "execute"
        ):
            raise NotFoundError("The selected workspace is no longer available.")
        with acting_for(
            owner_user_id, session.organization_id, session.team_id, "execute"
        ):
            try:
                async with acquire_turn_slot(
                    owner_user_id,
                    session_id,
                    capacity=inflight_cap,
                    expert_id=session.expert_id,
                ) as slot:
                    turn_id = await _persist_and_dispatch(
                        request, slot, session, owner_user_id, model
                    )
            except ConcurrentTurnLimitError as exc:
                return _busy_handle(owner_user_id, inflight_cap, used=exc.used)
            except ExpertAdmitLockTimeout as exc:
                return ChatTurnHandle(
                    session_id="",
                    turn_id="",
                    user_id=owner_user_id,
                    denial=TurnDenial(reason="unavailable", message=str(exc)),
                )
            except ScopedWriteRefused as refused:
                # The check above passed, and the access went before the
                # message was written: answered as that check would have.
                raise NotFoundError(
                    "The selected workspace is no longer available."
                ) from refused

        logger.info(
            f"Bot chat turn started: {request.platform.value} "
            f"(server {request.platform_server_id or 'DM'}, session {session_id}, "
            f"turn {turn_id}, owner ...{owner_user_id[-8:]})"
        )

        return ChatTurnHandle(
            session_id=session_id,
            turn_id=turn_id,
            user_id=owner_user_id,
            notice=notice,
        )

    return await _while_linked(
        request.platform.value,
        request.platform_server_id,
        request.platform_user_id,
        owner_user_id,
        start_linked_turn(),
    )


async def _turn_session(request: BotChatRequest, owner_user_id: str) -> _SessionPlace:
    """The session a bot turn runs in, with the org and team it runs in; None
    for the session when a new one is to be made there (`_new_session`)."""
    if not (request.file_ids and request.session_id):
        return await _reusable_session(
            owner_user_id,
            request.session_id,
            allow_expert_session=request.platform_server_id is None,
            expert_id=request.expert_id,
        )
    # Attachment turn: the files were already uploaded into this session
    # (ensure_chat_session ran first). It must still exist — silently
    # switching to a new session would orphan those files. Fail instead.
    session = await get_chat_session(request.session_id, owner_user_id)
    org_id, team_id = await _default_scope(owner_user_id)
    if (
        session is None
        or not _session_in_scope(session, org_id, team_id)
        or not await session_reusable(
            session,
            owner_user_id,
            request.expert_id,
            allow_expert_session=request.platform_server_id is None,
        )
    ):
        raise NotFoundError("The session for the uploaded files no longer exists.")
    runs_in_org, runs_in_team = await _turn_tenancy(owner_user_id, session)
    return _SessionPlace(
        session=session, organization_id=runs_in_org, team_id=runs_in_team
    )


async def _persist_and_dispatch(
    request: BotChatRequest,
    slot: TurnSlot,
    session: ChatSession,
    owner_user_id: str,
    model: CopilotLLMModel | None,
) -> str:
    """Save the message and dispatch its turn inside the held slot; returns the
    turn id."""
    session_id = session.session_id
    # Persist the user message before enqueueing, mirroring the REST chat
    # endpoint — otherwise the executor runs against empty history.
    # A DM's sender is the owner; anyone in a linked server can send one.
    author = owner_user_id if request.platform_server_id is None else None
    is_duplicate = (
        await append_and_save_message(
            session_id,
            ChatMessage(role="user", content=request.message, author_user_id=author),
        )
    ) is None
    if is_duplicate:
        # Matches REST chat behaviour: skip create_session + enqueue so we
        # don't create an orphan stream with no producer. Caller subscribes
        # to the in-flight turn via its own retry logic, or drops.
        logger.info(
            "Duplicate bot message for session %s (platform %s, user ...%s)",
            session_id,
            request.platform.value,
            owner_user_id[-8:],
        )
        raise DuplicateChatMessageError("Message already in flight.")

    turn_id = str(uuid4())
    org_id, team_id = await _turn_tenancy(owner_user_id, session)
    await dispatch_turn(
        slot,
        session_id=session_id,
        user_id=owner_user_id,
        turn_id=turn_id,
        message=request.message,
        tool_call_id=CHAT_TOOL_CALL_ID,
        tool_name=CHAT_TOOL_NAME,
        is_user_message=True,
        organization_id=org_id,
        team_id=team_id,
        file_ids=request.file_ids or None,
        model=model,
        llm_auth_provider=session.metadata.llm_auth_provider,
        llm_credential_id=session.metadata.llm_credential_id,
        # Roots its own tree, and born tainted: the message was written on a
        # chat platform by someone who need not be the account owner, so
        # anything this turn spawns inherits the bit.
        envelope=root_envelope(turn_id, tainted=True, session_id=session_id),
    )
    return turn_id


def _busy_handle(
    owner_user_id: str, inflight_cap: int, *, used: int | None
) -> ChatTurnHandle:
    track_chat_blocked(
        owner_user_id,
        limit="concurrency",
        outcome="refused",
        surface="chat_bot",
        reading=LimitReading(used=used, cap=inflight_cap),
    )
    return ChatTurnHandle(
        session_id="",
        turn_id="",
        user_id=owner_user_id,
        denial=TurnDenial(
            reason="rate_limited",
            message=(
                f"The linked account is already running its limit of {inflight_cap} "
                "tasks at once. Try again once one of them finishes."
            ),
        ),
    )


async def _turn_tenancy(
    owner_user_id: str, session: ChatSession
) -> tuple[str | None, str | None]:
    """A turn runs in its session's org/team, the scope the turn was checked
    in: the one an expert session is pinned to (the owner's personal one), or
    the owner's default team any other session was matched against. A session
    from before org tagging runs in the owner's default team."""
    if session.organization_id:
        return session.organization_id, session.team_id
    return await orgs_db().get_user_default_team(owner_user_id)


async def _start_refusal(
    owner_user_id: str, organization_id: str | None, team_id: str | None
) -> TurnDenial | None:
    """Why a bot turn may not start in this scope, its session's or the one a
    new session would be made in, or None when it may. A chat platform's
    message starts work its owner isn't there for, so it asks what a
    schedule or a trigger asks (`background_start_refusal`). A bot chat runs
    in its owner's personal scope, which that always lets through, so this
    refuses only a session from elsewhere. A scope that names no
    organization is its owner's own."""
    if organization_id is None:
        return None
    try:
        refusal = await background_start_refusal(
            owner_user_id, organization_id, team_id
        )
    except Exception:
        logger.warning(
            f"Bot chat turn for ...{owner_user_id[-8:]} refused: could not read "
            f"whether its owner may start work in {organization_id}/{team_id}",
            exc_info=True,
        )
        count_refused_background_start("bot_turn", "unreadable")
        return _unavailable_denial()
    if refusal is None:
        return None
    count_refused_background_start("bot_turn", refusal)
    logger.info(
        f"Bot chat turn for ...{owner_user_id[-8:]} refused in "
        f"{organization_id}/{team_id}: the organization rollout said {refusal}"
    )
    if refusal == "flag_unanswered":
        # The rollout couldn't say; one that could might allow it.
        return _unavailable_denial()
    return _organizations_off_denial()


async def list_user_experts(
    platform: Platform, platform_user_id: str, platform_server_id: str | None
) -> list[BotExpert]:
    """The experts a bot conversation can route a turn to.

    The owner resolves exactly like a chat turn. A server gets none: expert
    sessions are DM-only, and listing the server owner's hires to every
    member would leak them for nothing.
    """
    owner_user_id = await resolve_owner(
        platform.value, platform_server_id, platform_user_id
    )
    if platform_server_id is not None:
        return []
    return await list_owner_experts(owner_user_id)


LIST_USER_CHATS_MAX_LIMIT = 25


async def list_user_chats(
    platform: Platform,
    platform_user_id: str,
    limit: int = 25,
    offset: int = 0,
) -> ListUserChatsResponse:
    """List a DM-linked user's own copilot chats, most recent first.

    Ownership is resolved server-side from the user's own DM link — never a
    server — so a caller can only ever see their own conversations.
    """
    owner_user_id = await platform_linking_db().find_user_link_owner(
        platform.value, platform_user_id, open_only=True
    )
    if owner_user_id is None:
        raise NotFoundError("Your DMs are not linked to an AutoGPT account.")

    # Clamp pagination — negative values would crash the DB driver, and an
    # unbounded `limit` would fan out into a giant query. The cap also lines
    # up with Discord's 25-option select-menu limit used by /resume.
    safe_limit = max(0, min(limit, LIST_USER_CHATS_MAX_LIMIT))
    safe_offset = max(0, offset)

    async def list_linked_chats() -> ListUserChatsResponse:
        org_id, team_id = await _default_scope(owner_user_id)
        if not await _has_live_access(owner_user_id, org_id, team_id, "view"):
            raise NotFoundError("The selected workspace is no longer available.")
        sessions, total = await get_user_sessions(
            owner_user_id,
            limit=safe_limit,
            offset=safe_offset,
            organization_id=org_id,
            team_id=team_id,
            team_ids=[team_id] if team_id is not None else [],
        )
        visible_sessions = [
            session
            for session in sessions
            if (session.organization_id, session.team_id) == (org_id, team_id)
            # A chat app can't go on with one.
            and not session.metadata.team_expert
        ]
        if len(visible_sessions) != len(sessions):
            total = len(visible_sessions)
        return ListUserChatsResponse(
            sessions=[
                ChatSessionSummary(
                    session_id=s.session_id,
                    title=s.title,
                    updated_at=s.updated_at,
                )
                for s in visible_sessions
            ],
            total=total,
        )

    return await _while_linked(
        platform.value, None, platform_user_id, owner_user_id, list_linked_chats()
    )
