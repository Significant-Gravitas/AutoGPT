"""Bot-side facade over `PlatformLinkingManagerClient` + `stream_registry`.

The `BotBackend` class is the bot's single entry point into the AutoGPT
backend — it wraps the linking RPC client and the copilot stream registry
behind plain string-typed methods. Adapters import this directly so the
discord/telegram/slack code never touches Pyro / Redis Streams plumbing.
"""

import asyncio
import json
import logging
import time
from dataclasses import dataclass
from datetime import datetime
from functools import partial
from typing import Any, AsyncGenerator, Awaitable, Callable, Optional

from pydantic import BaseModel

from backend.copilot import stream_registry, woken_turns
from backend.copilot.config import CopilotLLMModel
from backend.copilot.response_model import (
    StreamError,
    StreamFinish,
    StreamTextDelta,
    StreamToolOutputAvailable,
    StreamTurnPaused,
)
from backend.copilot.turn_pause import TurnPause
from backend.data.lease_mode import is_unheld
from backend.data.redis_client import get_redis_async
from backend.platform_linking.models import (
    MAX_BOT_MESSAGE_CHARS,
    BotChatRequest,
    BotEventInput,
    BotExpert,
    BotGuildInput,
    CardAnswer,
    CardTurn,
    ChannelCard,
    ChatTurnHandle,
    CreateLinkTokenRequest,
    CreateUserLinkTokenRequest,
    EnsureSessionResult,
    Platform,
    TurnDenial,
    WorkspaceArtifact,
    WorkspaceUploadRequest,
    WorkspaceUploadResult,
)
from backend.util.clients import get_platform_linking_manager_client
from backend.util.dropped_cancel import raise_a_dropped_cancel
from backend.util.exceptions import (
    DuplicateChatMessageError,
    LinkAlreadyExistsError,
    NotFoundError,
)

from .adapters.base import InboundAttachment
from .pauses import pause_note
from .prompt import clamp_prompt

# How long to wait for a single chunk from the copilot stream before giving
# up. Covers the case where the backend crashes mid-stream and never sends
# ``StreamFinish`` — without this, the bot would hang forever on ``queue.get()``.
STREAM_CHUNK_TIMEOUT_SECONDS = 120
PLATFORM_LINK_REVOKED_CANCEL_MESSAGE = "platform_link_revoked"

# A card answered mid-reply is woken by that turn's end, so a follow waits out
# any running turn, up to the life of a turn's stream.
_WAKE_POLL_SECONDS = 0.5
_WAKE_WAIT_SECONDS = 60 * 60
# Between a turn's end and the wake it starts, the chat briefly reads idle.
_WAKE_GRACE_SECONDS = 15
_FOLLOWED_KEY = "copilot-bot:followed-turn:"

logger = logging.getLogger(__name__)


class BotStreamError(Exception):
    """A copilot stream couldn't produce a successful reply.

    Carries a bounded ``error_kind`` so the handler can attribute analytics
    accurately instead of guessing from the inline text, and the backend's
    ``code`` (when the stream sent one) so the user can be told what kind of
    failure it was.
    """

    def __init__(self, error_kind: str, message: str, code: str | None = None):
        super().__init__(message)
        self.error_kind = error_kind
        self.code = code


class PlatformLinkRevokedError(Exception):
    pass


class ChatTurnDeniedError(Exception):
    """The turn was refused before running (subscription paywall / rate limit).

    Carries the :class:`TurnDenial` so the handler can show the user-facing
    message and, when present, a CTA button (e.g. Subscribe / Upgrade).
    """

    def __init__(self, denial: TurnDenial):
        super().__init__(denial.message)
        self.denial = denial


__all__ = [
    "BotBackend",
    "BotStreamError",
    "ChatSummary",
    "ChatTurnDeniedError",
    "DuplicateChatMessageError",
    "LinkAlreadyExistsError",
    "LinkTokenResult",
    "NotFoundError",
    "ResolveResult",
]


@dataclass
class ResolveResult:
    linked: bool
    account_hint: str | None = None


@dataclass
class LinkTokenResult:
    token: str
    link_url: str
    expires_at: str


class ChatSummary(BaseModel):
    session_id: str
    title: str | None
    updated_at: datetime


SetupRequiredCallback = Callable[
    [str, dict[str, Any], str | None],
    Awaitable[None],
]

# Fired when a setup_requirements payload arrives corrupted and is dropped, so
# the adapter can surface a user-facing notice instead of leaving the user
# staring at a sign-in prompt that never renders. Args: (session_id, tool_name).
SetupDroppedCallback = Callable[
    [str, str | None],
    Awaitable[None],
]

# Fired when AutoPilot's ask_question tool asks the user something and pauses
# the turn for an answer. Args: (session_id, clarification_output, tool_name).
# Without this, the question is parked on the session for the web "Needs You"
# UI but never reaches a bot conversation, so the user sees the turn end with
# nothing to reply to.
ClarificationNeededCallback = Callable[
    [str, dict[str, Any], str | None],
    Awaitable[None],
]

# Fired when the approval gate holds a call for the user. Args: (session_id,
# review_id). The card goes to the channel as well as the web app's queue.
ApprovalNeededCallback = Callable[[str, str], Awaitable[None]]


class BotBackend:
    """Bot-side linking + chat operations, routed over cluster-internal RPC."""

    def __init__(self):
        self._client = get_platform_linking_manager_client()
        self._analytics_tasks: set[asyncio.Task] = set()

    async def close(self) -> None:
        # The client's lifecycle is owned by the thread-cached factory; nothing
        # to close here. Kept for API compatibility with older bot code.
        pass

    # ── Analytics (fire-and-forget) ──────────────────────────────────────
    # Usage telemetry must never block or break a user's reply, so every
    # write is scheduled as a background task that swallows its own errors.
    # No message content is ever sent — only counts, enums and metrics.

    def _fire_and_forget(self, coro: Awaitable[None]) -> None:
        task = asyncio.ensure_future(coro)
        self._analytics_tasks.add(task)
        task.add_done_callback(self._on_analytics_done)

    def _on_analytics_done(self, task: asyncio.Task) -> None:
        self._analytics_tasks.discard(task)
        if task.cancelled():
            return
        exc = task.exception()
        if exc is not None:
            logger.warning("Bot analytics write failed: %s", exc)

    # NOTE: each track method defers Platform() and Pydantic construction into
    # the background coroutine — that way a bad platform string or validation
    # error fails the analytics task (which is swallowed) instead of leaking
    # back into the caller's reply path.

    def track_event(
        self,
        *,
        platform: str,
        event_type: str,
        server_id: str | None = None,
        channel_type: str | None = None,
        command_name: str | None = None,
        error_kind: str | None = None,
        char_count: int | None = None,
        duration_ms: int | None = None,
    ) -> None:
        async def _send() -> None:
            await self._client.record_bot_event(
                event=BotEventInput(
                    platform=Platform(platform.upper()),
                    event_type=event_type,
                    server_id=server_id,
                    channel_type=channel_type,
                    command_name=command_name,
                    error_kind=error_kind,
                    char_count=char_count,
                    duration_ms=duration_ms,
                )
            )

        self._fire_and_forget(_send())

    def track_guild_joined(
        self, platform: str, server_id: str, name: str | None = None
    ) -> None:
        async def _send() -> None:
            await self._client.record_guild_joined(
                guild=BotGuildInput(
                    platform=Platform(platform.upper()),
                    server_id=server_id,
                    name=name,
                )
            )

        self._fire_and_forget(_send())

    def track_guild_left(self, platform: str, server_id: str) -> None:
        async def _send() -> None:
            await self._client.mark_guild_left(
                platform=Platform(platform.upper()),
                server_id=server_id,
            )

        self._fire_and_forget(_send())

    def sync_guilds(self, platform: str, guilds: list[tuple[str, str | None]]) -> None:
        async def _send() -> None:
            platform_enum = Platform(platform.upper())
            await self._client.sync_guild_presence(
                platform=platform_enum,
                guilds=[
                    BotGuildInput(
                        platform=platform_enum,
                        server_id=server_id,
                        name=name,
                    )
                    for server_id, name in guilds
                ],
            )

        self._fire_and_forget(_send())

    async def resolve_server(
        self, platform: str, platform_server_id: str
    ) -> ResolveResult:
        resp = await self._client.resolve_server_link(
            platform=Platform(platform.upper()),
            platform_server_id=platform_server_id,
        )
        return ResolveResult(linked=resp.linked)

    async def resolve_user(
        self, platform: str, platform_user_id: str, include_account: bool = False
    ) -> ResolveResult:
        """Check a DM link; ``include_account`` also fetches the masked email
        of the linked account (an extra lookup, so only for user-facing copy).
        """
        resp = await self._client.resolve_user_link(
            platform=Platform(platform.upper()),
            platform_user_id=platform_user_id,
            include_account=include_account,
        )
        return ResolveResult(linked=resp.linked, account_hint=resp.account_hint)

    async def list_linked_server_ids(self, platform: str, user_id: str) -> list[str]:
        """Return the platform server (guild) IDs ``user_id`` has linked.

        Backs the proactive-output authorization check: a scheduled/autopilot
        post is only allowed into a channel whose server appears in this list.
        """
        return await self._client.list_user_server_ids(
            platform=Platform(platform.upper()),
            user_id=user_id,
        )

    async def get_dm_user_id(self, platform: str, user_id: str) -> str | None:
        """Return the platform user ID behind ``user_id``'s DM link, or None.

        Backs proactive DM delivery: the target is always the caller's own
        linked account, so authorization is the link itself.
        """
        return await self._client.get_user_dm_id(
            platform=Platform(platform.upper()),
            user_id=user_id,
        )

    async def acquire_platform_link_lease(
        self,
        platform: str,
        platform_server_id: str | None,
        platform_user_id: str,
    ) -> str:
        return await self._client.acquire_platform_link_lease(
            platform=Platform(platform.upper()),
            platform_server_id=platform_server_id,
            platform_user_id=platform_user_id,
        )

    async def release_platform_link_lease(self, lease_id: str) -> bool:
        # A lease granted unheld (`backend.data.lease_mode`) has nothing to
        # release or to lose, so it takes no call.
        if is_unheld(lease_id):
            return True
        return await self._client.release_platform_link_lease(lease_id=lease_id)

    async def is_platform_link_lease_active(self, lease_id: str) -> bool:
        if is_unheld(lease_id):
            return True
        return await self._client.is_platform_link_lease_active(lease_id=lease_id)

    async def is_platform_link_owner(
        self,
        platform: str,
        platform_server_id: str | None,
        platform_user_id: str,
        expected_owner_user_id: str,
    ) -> bool:
        return await self._client.is_platform_link_owner(
            platform=Platform(platform.upper()),
            platform_server_id=platform_server_id,
            platform_user_id=platform_user_id,
            expected_owner_user_id=expected_owner_user_id,
        )

    async def _deliver_while_linked(
        self,
        platform: str,
        platform_server_id: str | None,
        platform_user_id: str,
        owner_user_id: str,
        deliver: Callable[[], Awaitable[None]],
    ) -> None:
        """Run ``deliver`` holding the platform link's lease, and only while
        the link still belongs to ``owner_user_id``: the guard every streamed
        chunk passes in ``stream_turn``, for a one-off send outside it."""
        lease_id = await self.acquire_platform_link_lease(
            platform,
            platform_server_id,
            platform_user_id,
        )
        try:
            if not await self.is_platform_link_owner(
                platform,
                platform_server_id,
                platform_user_id,
                owner_user_id,
            ):
                raise PlatformLinkRevokedError
            await deliver()
        finally:
            released = await self.release_platform_link_lease(lease_id)
            if not released:
                raise PlatformLinkRevokedError

    async def _cancel_on_platform_link_loss(
        self,
        lease_id: str,
        delivery_task: asyncio.Task,
    ) -> None:
        """Ends when the link's lease is lost, or when it is cancelled, even
        by a cancel a check dropped: `stream_turn` waits for it to end before
        it releases the lease."""
        while True:
            raise_a_dropped_cancel()
            await asyncio.sleep(0.1)
            try:
                active = await self.is_platform_link_lease_active(lease_id)
            except Exception:
                active = False
            if not active:
                delivery_task.cancel(PLATFORM_LINK_REVOKED_CANCEL_MESSAGE)
                return

    async def refresh_server_name(
        self, platform: str, platform_server_id: str, server_name: str
    ) -> None:
        """Push the bot's authoritative display name for a server into the DB.

        Called by adapters whenever they learn or re-learn a server's name —
        e.g. Discord's on_ready and on_guild_join. The Bots settings page
        renders whatever is in the DB, so this keeps stale or missing names
        in sync with what the bot is actually connected to. Best-effort:
        failures are logged on the manager side, never raised.
        """
        if not server_name:
            return
        await self._client.refresh_server_link_name(
            platform=Platform(platform.upper()),
            platform_server_id=platform_server_id,
            server_name=server_name,
        )

    async def create_link_token(
        self,
        platform: str,
        platform_server_id: str,
        platform_user_id: str,
        platform_username: str,
        server_name: str,
        channel_id: str = "",
    ) -> LinkTokenResult:
        resp = await self._client.create_server_link_token(
            request=CreateLinkTokenRequest(
                platform=Platform(platform.upper()),
                platform_server_id=platform_server_id,
                platform_user_id=platform_user_id,
                platform_username=platform_username or None,
                server_name=server_name or None,
                channel_id=channel_id or None,
            )
        )
        return LinkTokenResult(
            token=resp.token,
            link_url=resp.link_url,
            expires_at=resp.expires_at.isoformat(),
        )

    async def create_user_link_token(
        self,
        platform: str,
        platform_user_id: str,
        platform_username: str,
    ) -> LinkTokenResult:
        resp = await self._client.create_user_link_token(
            request=CreateUserLinkTokenRequest(
                platform=Platform(platform.upper()),
                platform_user_id=platform_user_id,
                platform_username=platform_username or None,
            )
        )
        return LinkTokenResult(
            token=resp.token,
            link_url=resp.link_url,
            expires_at=resp.expires_at.isoformat(),
        )

    async def list_user_chats(
        self, platform: str, platform_user_id: str, limit: int = 25
    ) -> list[ChatSummary]:
        resp = await self._client.list_user_chats(
            platform=Platform(platform.upper()),
            platform_user_id=platform_user_id,
            limit=limit,
        )
        return [
            ChatSummary(
                session_id=s.session_id,
                title=s.title,
                updated_at=s.updated_at,
            )
            for s in resp.sessions
        ]

    async def ensure_session(
        self,
        platform: str,
        platform_user_id: str,
        platform_server_id: str | None,
        session_id: str | None,
        expert_id: str | None = None,
    ) -> EnsureSessionResult:
        """Resolve (or create) the copilot session for this conversation.

        Called before uploading attachments so they land in the session folder
        (``/sessions/<id>/``) where Otto reads them — the same way the web
        UI uploads into an already-open session. Carries a ``denial`` instead
        of a session when the turn gate refuses the user, so the caller can
        skip the upload entirely.
        """
        return await self._client.ensure_chat_session(
            platform=Platform(platform.upper()),
            platform_user_id=platform_user_id,
            platform_server_id=platform_server_id,
            session_id=session_id,
            expert_id=expert_id,
        )

    async def list_user_experts(
        self, platform: str, platform_user_id: str, platform_server_id: str | None
    ) -> list[BotExpert]:
        """The hired experts this conversation can route a turn to (none in a
        server: expert sessions are DM-only)."""
        return await self._client.list_user_experts(
            platform=Platform(platform.upper()),
            platform_user_id=platform_user_id,
            platform_server_id=platform_server_id,
        )

    async def upload_workspace_files(
        self,
        platform: str,
        platform_user_id: str,
        platform_server_id: str | None,
        attachments: tuple[InboundAttachment, ...],
        session_id: str | None = None,
    ) -> list[WorkspaceUploadResult]:
        """Upload each attachment into the conversation owner's workspace.

        ``session_id`` scopes the files to the turn's session so Otto can
        read them, matching the web upload. Returns one result per file (with a
        ``file_id`` on success or an ``error`` code) so the caller can attach
        the successes to the turn and tell the user about any that were
        rejected.
        """
        platform_enum = Platform(platform.upper())
        results: list[WorkspaceUploadResult] = []
        for attachment in attachments:
            # Isolate each upload: a transport/RPC failure (or an unlinked-owner
            # error) on one file must not abort the rest or crash the handler.
            try:
                results.append(
                    await self._client.upload_workspace_file(
                        request=WorkspaceUploadRequest(
                            platform=platform_enum,
                            platform_server_id=platform_server_id,
                            platform_user_id=platform_user_id,
                            filename=attachment.filename,
                            mime_type=attachment.mime_type,
                            content=attachment.content,
                            session_id=session_id,
                        )
                    )
                )
            except Exception:
                logger.exception(
                    "Failed to upload inbound attachment %s", attachment.filename
                )
                results.append(
                    WorkspaceUploadResult(
                        filename=attachment.filename, error="upload_failed"
                    )
                )
        return results

    async def fetch_workspace_artifact(
        self, session_id: str, file_id: str, max_bytes: int
    ) -> WorkspaceArtifact | None:
        """Resolve a ``workspace://`` URI from the chat stream to bytes,
        scoped to the session's owning user. Returns ``None`` when the file
        is too large, missing, or doesn't belong to the session — in which
        case the caller drops a link-to-chat fallback button."""
        return await self._client.fetch_workspace_artifact(
            session_id=session_id, file_id=file_id, max_bytes=max_bytes
        )

    async def open_card(
        self,
        platform: str,
        platform_server_id: str | None,
        platform_user_id: str,
        session_id: str,
        review_id: str,
    ) -> ChannelCard | None:
        """The card for a call held in this conversation, or None when there
        is nothing in it to answer."""
        return await self._client.open_channel_card(
            platform=Platform(platform.upper()),
            platform_server_id=platform_server_id,
            platform_user_id=platform_user_id,
            session_id=session_id,
            review_id=review_id,
        )

    async def answer_card(
        self,
        platform: str,
        platform_server_id: str | None,
        clicker_id: str,
        token: str,
        index: int,
    ) -> CardAnswer:
        return await self._client.answer_channel_card(
            platform=Platform(platform.upper()),
            platform_server_id=platform_server_id,
            clicker_id=clicker_id,
            token=token,
            index=index,
        )

    async def stream_chat(
        self,
        platform: str,
        platform_user_id: str,
        message: str,
        session_id: Optional[str] = None,
        platform_server_id: Optional[str] = None,
        file_ids: Optional[list[str]] = None,
        expert_id: str | None = None,
        model: CopilotLLMModel | None = None,
        on_session_id: Optional[Callable[[str], Awaitable[None]]] = None,
        on_owner_user_id: Optional[Callable[[str], Awaitable[None]]] = None,
        on_notice: Optional[Callable[[str], Awaitable[None]]] = None,
        on_setup_required: SetupRequiredCallback | None = None,
        on_setup_dropped: SetupDroppedCallback | None = None,
        on_finish: Callable[[], Awaitable[None]] | None = None,
        on_clarification_needed: ClarificationNeededCallback | None = None,
        on_approval_needed: ApprovalNeededCallback | None = None,
    ) -> AsyncGenerator[str, None]:
        """Start a copilot turn and yield text deltas from the stream.

        Raises :class:`DuplicateChatMessageError` if the same message is
        already in flight for this session.
        """
        handle = await self._client.start_chat_turn(
            request=BotChatRequest(
                platform=Platform(platform.upper()),
                platform_user_id=platform_user_id,
                # A long conversation's history can push the assembled prompt
                # past the request cap; clamp here so it never fails validation
                # (which the turn streamer would surface as a generic error).
                message=clamp_prompt(message, MAX_BOT_MESSAGE_CHARS),
                session_id=session_id,
                platform_server_id=platform_server_id,
                file_ids=file_ids or [],
                expert_id=expert_id,
                model=model,
            )
        )
        if handle.denial is not None:
            # Refused before running (paywall / rate limit) — no stream exists
            # to subscribe to. Surface the denial for the handler to render.
            raise ChatTurnDeniedError(handle.denial)
        if on_owner_user_id:
            await on_owner_user_id(handle.user_id)
        if on_session_id:
            await on_session_id(handle.session_id)
        if handle.notice and on_notice:
            await self._deliver_while_linked(
                platform,
                platform_server_id,
                platform_user_id,
                handle.user_id,
                partial(on_notice, handle.notice),
            )
        async for chunk in self.stream_turn(
            handle,
            platform=platform,
            platform_user_id=platform_user_id,
            platform_server_id=platform_server_id,
            on_finish=on_finish,
            on_setup_required=on_setup_required,
            on_setup_dropped=on_setup_dropped,
            on_clarification_needed=on_clarification_needed,
            on_approval_needed=on_approval_needed,
        ):
            yield chunk

    async def woken_turn(self, follow: CardTurn) -> ChatTurnHandle | None:
        """The turn a wake started to carry this card, once one has; None when
        no wake carries it, or another click already follows that turn."""
        started = time.monotonic()
        idle_since: float | None = None
        while time.monotonic() - started < _WAKE_WAIT_SECONDS:
            turn_id = await woken_turns.turn_for(follow.session_id, follow.review_id)
            if turn_id is not None:
                return await _claim(follow, turn_id)
            current = await stream_registry.get_session(follow.session_id)
            if current is not None and current.status == "running":
                idle_since = None
            elif idle_since is None:
                idle_since = time.monotonic()
            elif time.monotonic() - idle_since > _WAKE_GRACE_SECONDS:
                return None
            await asyncio.sleep(_WAKE_POLL_SECONDS)
        return None

    async def stream_turn(
        self,
        handle: ChatTurnHandle,
        on_setup_required: SetupRequiredCallback | None = None,
        on_setup_dropped: SetupDroppedCallback | None = None,
        on_clarification_needed: ClarificationNeededCallback | None = None,
        on_approval_needed: ApprovalNeededCallback | None = None,
        on_finish: Callable[[], Awaitable[None]] | None = None,
        *,
        platform: str,
        platform_user_id: str,
        platform_server_id: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """Yield a running or finished turn's text deltas, from its start."""
        try:
            queue = await stream_registry.subscribe_to_turn(
                handle.session_id, handle.user_id, handle.turn_id, handle.subscribe_from
            )
        except (stream_registry.TurnStreamGone, stream_registry.TurnStreamTrimmed):
            # Trimmed: the turn ended before we subscribed and kept only its
            # tail from the last checkpoint, which holds none of its text.
            raise BotStreamError(
                "subscribe_failed",
                "failed to subscribe to response stream",
            )

        setup_notified = False
        setup_drop_notified = False
        clarification_notified = False
        # A retried held call names its card again; the channel shows it once.
        cards_posted: set[str] = set()
        # Track which text block each delta belongs to. Otto emits text in
        # separate blocks around tool calls / reasoning (each with its own id);
        # the frontend renders them as distinct parts, but here we concatenate
        # into one message, so insert a paragraph break when the block changes —
        # otherwise the end of one block and the start of the next run together
        # ("…first thought.second thought…").
        last_text_block_id: str | None = None

        try:
            while True:
                try:
                    _, chunk = await asyncio.wait_for(
                        queue.get(), timeout=STREAM_CHUNK_TIMEOUT_SECONDS
                    )
                except asyncio.TimeoutError:
                    logger.warning(
                        "Stream idle timeout after %ss for session %s",
                        STREAM_CHUNK_TIMEOUT_SECONDS,
                        handle.session_id,
                    )
                    raise BotStreamError(
                        "stream_timeout",
                        "response timed out",
                    )
                lease_id = await self.acquire_platform_link_lease(
                    platform,
                    platform_server_id,
                    platform_user_id,
                )
                try:
                    if not await self.is_platform_link_owner(
                        platform,
                        platform_server_id,
                        platform_user_id,
                        handle.user_id,
                    ):
                        raise PlatformLinkRevokedError
                    delivery_task = asyncio.current_task()
                    assert delivery_task is not None
                    loss_monitor = asyncio.create_task(
                        self._cancel_on_platform_link_loss(lease_id, delivery_task)
                    )
                    try:
                        if isinstance(chunk, StreamTextDelta):
                            if chunk.delta:
                                if (
                                    last_text_block_id is not None
                                    and chunk.id != last_text_block_id
                                ):
                                    yield "\n\n"
                                last_text_block_id = chunk.id
                                yield chunk.delta
                        elif isinstance(chunk, StreamToolOutputAvailable):
                            setup_output = _extract_setup_requirements(chunk.output)
                            if (
                                setup_output
                                and on_setup_required
                                and not setup_notified
                            ):
                                setup_notified = True
                                await on_setup_required(
                                    handle.session_id,
                                    setup_output,
                                    chunk.toolName,
                                )
                            elif (
                                setup_output is None
                                and not setup_notified
                                and not setup_drop_notified
                                and on_setup_dropped
                                and _is_corrupted_setup_requirements(chunk.output)
                            ):
                                # The link was dropped (corrupted payload).
                                # Tell the user once so they aren't left
                                # waiting on a sign-in prompt that will never
                                # arrive.
                                setup_drop_notified = True
                                await on_setup_dropped(
                                    handle.session_id, chunk.toolName
                                )
                            clarification_output = _extract_clarification_needed(
                                chunk.output
                            )
                            if (
                                clarification_output
                                and on_clarification_needed
                                and not clarification_notified
                            ):
                                clarification_notified = True
                                await on_clarification_needed(
                                    handle.session_id,
                                    clarification_output,
                                    chunk.toolName,
                                )
                            review_id = _extract_held_review_id(chunk.output)
                            if (
                                review_id
                                and on_approval_needed
                                and review_id not in cards_posted
                            ):
                                cards_posted.add(review_id)
                                await on_approval_needed(handle.session_id, review_id)
                        elif isinstance(chunk, StreamTurnPaused):
                            # The turn stopped at a limit on purpose;
                            # StreamFinish follows. Say how to pick it up,
                            # after its checkpoint.
                            if last_text_block_id is not None:
                                yield "\n\n"
                            yield pause_note(TurnPause.model_validate(chunk.pause))
                        elif isinstance(chunk, StreamFinish):
                            if on_finish is not None:
                                await on_finish()
                            return
                        elif isinstance(chunk, StreamError):
                            # Reported once, with its chat reference, by the
                            # turn streamer; logging it at error here too
                            # would double it.
                            logger.warning(
                                "Stream error from backend: %s (code=%s)",
                                chunk.errorText,
                                chunk.code,
                            )
                            raise BotStreamError(
                                "backend_stream_error",
                                chunk.errorText,
                                code=chunk.code,
                            )
                    finally:
                        loss_monitor.cancel()
                        await asyncio.gather(loss_monitor, return_exceptions=True)
                finally:
                    released = await self.release_platform_link_lease(lease_id)
                    if not released:
                        raise PlatformLinkRevokedError
                # Other StreamX types (StreamStart, StreamTextStart, tool events,
                # etc.) are emitted by the executor for the frontend UI and
                # aren't useful for the plain-text bot transcript.
        finally:
            await stream_registry.unsubscribe_from_session(
                session_id=handle.session_id,
                subscriber_queue=queue,
            )


async def _claim(follow: CardTurn, turn_id: str) -> ChatTurnHandle | None:
    """Cards answered together wake one turn; the first click carries it."""
    redis = await get_redis_async()
    if not await redis.set(
        f"{_FOLLOWED_KEY}{turn_id}", "1", nx=True, ex=_WAKE_WAIT_SECONDS
    ):
        return None
    return ChatTurnHandle(
        session_id=follow.session_id, turn_id=turn_id, user_id=follow.user_id
    )


def _is_corrupted_setup_requirements(output: str | dict[str, Any]) -> bool:
    """True when *output* names setup_requirements but doesn't parse as JSON.

    This is the truncation/corruption signature: the tool intended to surface a
    sign-in card, but the payload arrived mangled, so the user gets nothing
    unless the caller surfaces a notice.
    """
    if not isinstance(output, str):
        return False
    if '"setup_requirements"' not in output:
        return False
    try:
        json.loads(output)
    except json.JSONDecodeError:
        return True
    return False


def _extract_setup_requirements(output: str | dict[str, Any]) -> dict[str, Any] | None:
    """Return setup-requirements payloads from structured tool output."""
    if isinstance(output, str):
        try:
            parsed: Any = json.loads(output)
        except json.JSONDecodeError:
            if '"setup_requirements"' in output:
                # A payload that mentions setup_requirements but doesn't parse
                # is almost certainly a truncated/corrupted tool output — the
                # user never gets their sign-in link if we drop it silently.
                logger.warning(
                    "Dropping unparseable setup_requirements tool output "
                    "(%d chars) — sign-in link will not be sent",
                    len(output),
                )
            return None
    else:
        parsed = output

    if not isinstance(parsed, dict):
        return None
    if parsed.get("type") != "setup_requirements":
        return None
    if _needs_nothing_from_user(parsed):
        # The "you're connected" card (run_mcp_tool answers a connection check
        # with it). On the web it renders a Reconnect pill; here it would post
        # "finish setup" for a setup that is already done.
        logger.info("Not surfacing a setup card that needs no user action")
        return None
    return parsed


def _needs_nothing_from_user(card: dict[str, Any]) -> bool:
    """True when a setup_requirements card reports everything in place:
    ready to run, no missing credentials, no rejected credential. Only an
    explicit readiness block counts; a bare card still asks for setup."""
    if card.get("rejection"):
        return False
    info = card.get("setup_info")
    readiness = info.get("user_readiness") if isinstance(info, dict) else None
    if not isinstance(readiness, dict):
        return False
    return (
        readiness.get("ready_to_run") is True
        and readiness.get("has_all_credentials") is True
        and not readiness.get("missing_credentials")
    )


def _extract_clarification_needed(
    output: str | dict[str, Any],
) -> dict[str, Any] | None:
    """Return clarification-needed payloads from structured tool output.

    ``ask_question`` pauses the turn on a question for the user; if this
    returns ``None`` for well-formed output, the bot conversation ends with
    nothing to reply to and the user never sees why AutoPilot stopped.
    """
    if isinstance(output, str):
        try:
            parsed: Any = json.loads(output)
        except json.JSONDecodeError:
            if '"agent_builder_clarification_needed"' in output:
                logger.warning(
                    "Dropping unparseable clarification tool output "
                    "(%d chars) — question will not be sent",
                    len(output),
                )
            return None
    else:
        parsed = output

    if not isinstance(parsed, dict):
        return None
    if parsed.get("type") != "agent_builder_clarification_needed":
        return None
    # A truthy non-list `questions` (a bare string, say) would be handed on
    # and then iterated by the renderer, raising TypeError inside the stream
    # callback — which surfaces as the generic "something went wrong" and
    # loses the question entirely, the same failure the native-choice
    # fallback exists to prevent.
    questions = parsed.get("questions")
    if not isinstance(questions, list) or not questions:
        return None
    return parsed


def _extract_held_review_id(output: str | dict[str, Any]) -> str | None:
    """The review a held call's card answers, from the gate's refusal."""
    parsed: Any = output
    if isinstance(output, str):
        try:
            parsed = json.loads(output)
        except json.JSONDecodeError:
            return None
    if not isinstance(parsed, dict) or parsed.get("type") != "approval_required":
        return None
    review_id = parsed.get("review_id")
    return review_id if isinstance(review_id, str) and review_id else None
