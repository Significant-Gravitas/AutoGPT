"""Streaming one batched turn to a platform target.

Owns everything between "a batch of messages is ready" and "the reply is fully
delivered": the AutoGPT stream, chunked sends with a persistent typing
indicator, workspace-artifact delivery, setup-required prompts, error surfaces,
and the post-turn thread rename. The orchestration (batching, linking, target
resolution) stays in ``handler``.
"""

import asyncio
import logging
from asyncio import sleep
from time import monotonic
from typing import Any
from uuid import uuid4

from backend.copilot.constants import CARD_MARK
from backend.copilot.model import get_chat_session
from backend.copilot.prompting import NO_REPLY
from backend.data.db_accessors import PlatformLinkLost, credit_db
from backend.data.redis_client import get_redis_async
from backend.data.sharing.workspace_refs import (
    WorkspaceArtifactLink,
    extract_artifact_links,
)
from backend.platform_linking.models import ChatTurnHandle, TurnDenial
from backend.util.dropped_cancel import raise_a_dropped_cancel
from backend.util.exceptions import (
    DuplicateChatMessageError,
    NotFoundError,
    PlatformLinkUnconfirmedError,
)
from backend.util.settings import Settings
from backend.util.tenancy_urls import copilot_path

from . import choices, failures, sessions
from .adapters.base import (
    FileAttachment,
    MessageContext,
    PlatformAdapter,
    StreamDraftOutcome,
)
from .bot_backend import (
    PLATFORM_LINK_REVOKED_CANCEL_MESSAGE,
    BotBackend,
    BotStreamError,
    ChatTurnDeniedError,
    PlatformLinkRevokedError,
    platform_link_guard,
)
from .config import SESSION_TTL
from .options import TurnOptions
from .prompt import PendingMessage, clamp_thread_name, format_batch
from .setup_card_dedupe import claim_setup_card, release_setup_card, setup_card_key
from .text import iter_chunks, split_at_boundary

logger = logging.getLogger(__name__)

# What a channel shows for a held call whose card could not be opened.
_NO_CARD = f"{CARD_MARK} An action is waiting for approval."

TITLE_RENAME_ATTEMPTS = 5
TITLE_RENAME_INTERVAL_SECONDS = 1.0

# Cadence for live draft previews on platforms that support them — throttled
# so a fast stream doesn't turn every chunk into an API call.
DRAFT_UPDATE_INTERVAL_SECONDS = 1.0


class DraftStreamer:
    """Throttled live preview of the in-progress reply.

    Purely additive on top of the buffered sends: drafts are ephemeral
    previews (Telegram ``sendMessageDraft``), and the finished reply still
    arrives via the normal send path, which supersedes them. Any failure
    silently disables previews for the rest of the turn — content delivery
    is never at stake.
    """

    def __init__(self, adapter: PlatformAdapter, target_id: str):
        self._adapter = adapter
        self._target_id = target_id
        self._enabled = adapter.supports_stream_drafts
        # Telegram requires a nonzero draft id; same id per turn = animated
        # in-place updates.
        self._draft_id = (uuid4().int & 0x7FFFFFFF) or 1
        self._last_sent_at = 0.0
        self._last_text = ""

    async def update(self, text: str) -> None:
        if not self._enabled:
            return
        now = monotonic()
        if now - self._last_sent_at < DRAFT_UPDATE_INTERVAL_SECONDS:
            return
        preview = text.strip()
        if not preview or preview == self._last_text:
            return
        # A reply the model may still be spelling out as NO_REPLY must not
        # flash as a live preview: the finished reply would then be
        # suppressed, leaving the user with a draft of a word meant for us.
        if NO_REPLY.startswith(preview):
            return
        try:
            outcome = await self._adapter.send_stream_draft(
                self._target_id, self._draft_id, preview
            )
        except Exception:
            logger.debug("Stream draft update failed", exc_info=True)
            self._enabled = False
            return
        if outcome is StreamDraftOutcome.STOPPED:
            self._enabled = False
            return
        # SKIPPED = transient no-op (preview momentarily too long): leave the
        # throttle untouched so the next chunk retries instead of eating a
        # full interval of silence on a draft the user never saw.
        if outcome is StreamDraftOutcome.SHOWN:
            self._last_sent_at = now
            self._last_text = preview


async def send_denial(
    api: BotBackend,
    ctx: MessageContext,
    adapter: PlatformAdapter,
    target_id: str,
    denial: TurnDenial,
) -> None:
    """Render a turn denial: message plus CTA button when configured."""
    logger.info("Turn denied (%s) for target %s", denial.reason, target_id)
    api.track_event(
        platform=ctx.platform,
        event_type="turn_denied",
        server_id=ctx.server_id,
        channel_type=ctx.channel_type,
        error_kind=denial.reason,
    )
    if denial.button_url and denial.button_label:
        await adapter.send_link(
            target_id,
            denial.message,
            link_label=denial.button_label,
            link_url=denial.button_url,
        )
    else:
        await adapter.send_message(
            target_id, denial.message, mentionable_users=ctx.mentionable_users
        )


class TurnStreamer:
    def __init__(self, api: BotBackend):
        self._api = api
        # Strong-ref set so the GC doesn't drop fire-and-forget rename tasks.
        self._rename_tasks: set[asyncio.Task[None]] = set()

    async def stream_batch(
        self,
        batch: list[PendingMessage],
        ctx: MessageContext,
        adapter: PlatformAdapter,
        target_id: str,
        file_ids: list[str] | None = None,
        session_id: str | None = None,
        turn: ChatTurnHandle | None = None,
        options: TurnOptions | None = None,
    ) -> None:
        """Start a turn from ``batch`` and stream its reply here; with
        ``turn``, stream that one instead, which something else started."""
        options = options or TurnOptions()

        redis = await get_redis_async()
        cache_key = sessions.session_cache_key(ctx.platform, target_id)
        if session_id is not None:
            # Attachments were already uploaded to this session — use it
            # directly so the turn can't diverge from where the files went.
            active_session_id: str | None = session_id
        else:
            cached_session_id = await redis.get(cache_key)
            active_session_id = (
                cached_session_id.decode()
                if isinstance(cached_session_id, bytes)
                else cached_session_id
            )
        active_owner_user_id: str | None = None

        async def _on_session_id(sid: str) -> None:
            nonlocal active_session_id
            active_session_id = sid
            try:
                await redis.set(cache_key, sid, ex=SESSION_TTL)
            except Exception:
                logger.warning("Failed to cache session id for target %s", target_id)

        async def _on_owner_user_id(user_id: str) -> None:
            nonlocal active_owner_user_id
            active_owner_user_id = user_id

        async def _on_notice(notice: str) -> None:
            await adapter.send_message(target_id, notice)

        flush_at = adapter.chunk_flush_at
        buffer = ""
        sent_any_content = False
        setup_prompt_sent = False
        finish_flushed = False
        empty_reply_sent = False
        reply_suppressed = False
        clarification_prompt_sent = False

        async def _on_setup_required(
            session_id: str,
            setup_output: dict[str, Any],
            _tool_name: str | None,
        ) -> None:
            nonlocal active_session_id, buffer, sent_any_content, setup_prompt_sent
            if setup_prompt_sent:
                return
            setup_prompt_sent = True
            # This callback carries the authoritative session id — adopt it so
            # buffered workspace artifacts resolve instead of falling back to
            # the "no session" plain-text note.
            active_session_id = session_id
            card_key = setup_card_key(ctx.platform, target_id, session_id, setup_output)
            card_token = uuid4().hex
            if not await claim_setup_card(redis, card_key, card_token, target_id):
                # The same card is already up in this conversation and its
                # button opens the same session. Count it as shown so a turn
                # whose only output was the card doesn't report "no response".
                sent_any_content = True
                return
            try:
                # Drain any pending text first so the link button doesn't
                # render ahead of the message it belongs to.
                if buffer.strip():
                    if await self._send_text_and_artifacts(
                        adapter, target_id, buffer, ctx, session_id
                    ):
                        sent_any_content = True
                    buffer = ""
                sent_any_content = True
                await _send_setup_card(
                    adapter,
                    target_id,
                    ctx,
                    session_id,
                    setup_output,
                    active_owner_user_id,
                )
            except BaseException:
                # The card never reached the channel, so the claim must not
                # stop the next turn from posting it.
                await release_setup_card(redis, card_key, card_token)
                raise

        async def _on_setup_dropped(
            session_id: str,
            _tool_name: str | None,
        ) -> None:
            nonlocal active_session_id, buffer, sent_any_content
            active_session_id = session_id
            # Drain pending text first so the notice doesn't jump ahead of the
            # message it follows.
            if buffer.strip():
                if await self._send_text_and_artifacts(
                    adapter, target_id, buffer, ctx, session_id
                ):
                    sent_any_content = True
                buffer = ""
            sent_any_content = True
            await adapter.send_message(
                target_id,
                _setup_dropped_message(),
                mentionable_users=ctx.mentionable_users,
            )

        async def _on_finish() -> None:
            nonlocal buffer, sent_any_content, finish_flushed, empty_reply_sent
            nonlocal reply_suppressed
            if not sent_any_content and buffer.strip() == NO_REPLY:
                # The model chose silence, as its system prompt allows. This
                # is not the "didn't produce a response" case below: that is
                # for a model that emitted nothing, and this one said so.
                # Whole message only, and only when nothing was already
                # flushed mid-stream, so a long reply that happens to contain
                # the word is still delivered.
                logger.info("Reply suppressed by NO_REPLY for target %s", target_id)
                buffer = ""
                finish_flushed = True
                reply_suppressed = True
                self._api.track_event(
                    platform=ctx.platform,
                    event_type="reply_suppressed",
                    server_id=ctx.server_id,
                    channel_type=ctx.channel_type,
                    duration_ms=int((monotonic() - started_at) * 1000),
                )
                return
            if buffer.strip():
                if await self._send_text_and_artifacts(
                    adapter,
                    target_id,
                    buffer,
                    ctx,
                    active_session_id,
                ):
                    sent_any_content = True
                buffer = ""
            if not sent_any_content:
                await adapter.send_message(
                    target_id,
                    "AutoGPT didn't produce a response. Try rephrasing your question.",
                )
                self._track_stream_error(ctx, "empty_reply")
                empty_reply_sent = True
            finish_flushed = True

        async def _on_clarification_needed(
            session_id: str,
            clarification_output: dict[str, Any],
            _tool_name: str | None,
        ) -> None:
            nonlocal active_session_id, buffer, sent_any_content, clarification_prompt_sent
            if clarification_prompt_sent:
                return
            clarification_prompt_sent = True
            active_session_id = session_id
            # Drain any pending text first so the question doesn't render
            # ahead of the message it belongs to.
            if buffer.strip():
                if await self._send_text_and_artifacts(
                    adapter, target_id, buffer, ctx, session_id
                ):
                    sent_any_content = True
                buffer = ""
            sent_any_content = True
            await _send_clarification(adapter, target_id, ctx, clarification_output)

        async def _on_approval_needed(session_id: str, review_id: str) -> None:
            nonlocal active_session_id, buffer, sent_any_content
            active_session_id = session_id
            # Drain pending text so the card follows the words that led to it.
            if buffer.strip():
                if await self._send_text_and_artifacts(
                    adapter, target_id, buffer, ctx, session_id
                ):
                    sent_any_content = True
                buffer = ""
            if await _send_card(
                self._api, adapter, target_id, ctx, session_id, review_id
            ):
                sent_any_content = True

        started_at = monotonic()
        reply_chars = 0
        draft = DraftStreamer(adapter, target_id)
        typing_task = asyncio.create_task(_keep_typing(adapter, target_id))
        link_revoked = False
        try:
            if turn is not None:
                await _on_session_id(turn.session_id)
                await _on_owner_user_id(turn.user_id)
                chunks = self._api.stream_turn(
                    turn,
                    platform=ctx.platform,
                    platform_user_id=ctx.user_id,
                    platform_server_id=ctx.server_id,
                    on_setup_required=_on_setup_required,
                    on_setup_dropped=_on_setup_dropped,
                    on_clarification_needed=_on_clarification_needed,
                    on_approval_needed=_on_approval_needed,
                    on_finish=_on_finish,
                )
            else:
                chunks = self._api.stream_chat(
                    platform=ctx.platform,
                    platform_user_id=ctx.user_id,
                    message=format_batch(batch, ctx),
                    session_id=active_session_id,
                    platform_server_id=ctx.server_id,
                    file_ids=file_ids,
                    expert_id=options.expert_id,
                    model=options.model,
                    on_session_id=_on_session_id,
                    on_owner_user_id=_on_owner_user_id,
                    on_notice=_on_notice,
                    on_setup_required=_on_setup_required,
                    on_setup_dropped=_on_setup_dropped,
                    on_clarification_needed=_on_clarification_needed,
                    on_approval_needed=_on_approval_needed,
                    on_finish=_on_finish,
                )
            async for chunk in chunks:
                buffer += chunk
                reply_chars += len(chunk)
                await draft.update(buffer)
                if len(buffer) >= flush_at:
                    post, buffer = split_at_boundary(buffer, flush_at)
                    if post and post.strip():
                        if await self._send_text_and_artifacts(
                            adapter, target_id, post, ctx, active_session_id
                        ):
                            sent_any_content = True
        except ChatTurnDeniedError as exc:
            # Refused before running (paywall / rate limit). Show the message
            # and, when present, a CTA button (Subscribe / Upgrade).
            await send_denial(self._api, ctx, adapter, target_id, exc.denial)
            return
        except DuplicateChatMessageError:
            # Another in-flight turn is already processing this exact message —
            # stay quiet so the user doesn't get a double response.
            logger.info("Duplicate message dropped for target %s", target_id)
            return
        except PlatformLinkRevokedError:
            logger.info("Platform link revoked while streaming to %s", target_id)
            return
        except asyncio.CancelledError as error:
            if error.args != (PLATFORM_LINK_REVOKED_CANCEL_MESSAGE,):
                raise
            link_revoked = True
            logger.info("Platform link lost while delivering to %s", target_id)
            return
        except BotStreamError as exc:
            # Stream couldn't complete (timeout, subscribe fail, backend stream
            # error). Track the specific kind, tell the user what kind of
            # failure it was, and do NOT fire reply_sent below.
            self._track_stream_error(ctx, exc.error_kind)
            await _send_failure(adapter, target_id, ctx, exc)
            return
        except PlatformLinkUnconfirmedError as exc:
            # A NotFoundError too, but the service's link check got no answer:
            # tracked as the bot's own unanswered check is.
            self._track_stream_error(ctx, "link_check_unanswered")
            await _send_failure(adapter, target_id, ctx, exc)
            return
        except NotFoundError as exc:
            self._track_stream_error(ctx, "chat_turn_rejected")
            await _send_failure(adapter, target_id, ctx, exc)
            return
        except Exception as exc:
            self._track_stream_error(ctx, "stream_exception")
            await _send_failure(adapter, target_id, ctx, exc)
            return
        finally:
            typing_task.cancel()
            try:
                await typing_task
            except asyncio.CancelledError:
                pass
            if not link_revoked:
                await adapter.stop_typing(target_id)

        if not finish_flushed:
            logger.warning(
                "Stream ended without an authorized finish for %s", target_id
            )
            return
        if empty_reply_sent or reply_suppressed:
            return

        self._api.track_event(
            platform=ctx.platform,
            event_type="reply_sent",
            server_id=ctx.server_id,
            channel_type=ctx.channel_type,
            char_count=reply_chars,
            duration_ms=int((monotonic() - started_at) * 1000),
        )

        if (
            ctx.channel_type == "channel"
            and target_id != ctx.channel_id
            and active_session_id
            and active_owner_user_id
        ):
            # Fire-and-forget so the rename poll doesn't stall follow-up turns.
            task = asyncio.create_task(
                self._rename_thread_from_session_title(
                    adapter,
                    target_id,
                    active_session_id,
                    ctx.platform,
                    ctx.server_id,
                    ctx.user_id,
                    active_owner_user_id,
                )
            )
            self._rename_tasks.add(task)
            task.add_done_callback(self._rename_tasks.discard)

    # -- Artifact delivery --

    async def _send_text_and_artifacts(
        self,
        adapter: PlatformAdapter,
        target_id: str,
        text: str,
        ctx: MessageContext,
        session_id: str | None,
    ) -> bool:
        """Send a finished chunk of text, then any workspace artifacts it
        referenced. Returns True if anything was sent to the channel.

        Each artifact gets its own platform message — files attach inline
        when small enough, otherwise we drop a link button pointing at the
        chat on the platform so the user can grab it from there.
        """
        stripped, artifacts = extract_artifact_links(text)
        sent_any = False
        if stripped:
            await adapter.send_message(
                target_id, stripped, mentionable_users=ctx.mentionable_users
            )
            sent_any = True
        for artifact in artifacts:
            sent = await self._deliver_artifact(
                adapter, target_id, artifact, session_id
            )
            sent_any = sent_any or sent
        return sent_any

    async def _deliver_artifact(
        self,
        adapter: PlatformAdapter,
        target_id: str,
        artifact: WorkspaceArtifactLink,
        session_id: str | None,
    ) -> bool:
        """Attach the file inline when possible; otherwise drop a link to
        the chat on the platform. Returns whether anything was sent."""
        if session_id is None:
            # Can't fetch or build a link button without a session id. Surface
            # the artifact name as plain text so the user knows something was
            # produced, even if they can't grab it from here.
            logger.warning(
                "Workspace artifact %s referenced before session id known",
                artifact.file_id,
            )
            await self._send_artifact_note(adapter, target_id, artifact)
            return True
        if await self._attach_artifact(adapter, target_id, artifact, session_id):
            return True
        await self._send_artifact_fallback(adapter, target_id, artifact, session_id)
        return True

    async def _attach_artifact(
        self,
        adapter: PlatformAdapter,
        target_id: str,
        artifact: WorkspaceArtifactLink,
        session_id: str,
    ) -> bool:
        """Fetch and inline-attach the file. Returns False when it's missing,
        unowned, too large, or the fetch errored."""
        try:
            fetched = await self._api.fetch_workspace_artifact(
                session_id=session_id,
                file_id=artifact.file_id,
                max_bytes=adapter.max_attachment_bytes,
            )
        except Exception:
            logger.exception("Failed to fetch workspace artifact %s", artifact.file_id)
            return False
        if fetched is None:
            return False
        await adapter.send_file(
            target_id,
            text="",
            file=FileAttachment(
                filename=artifact.display_name or fetched.filename,
                mime_type=fetched.mime_type,
                content=fetched.content,
            ),
        )
        return True

    async def _send_artifact_fallback(
        self,
        adapter: PlatformAdapter,
        target_id: str,
        artifact: WorkspaceArtifactLink,
        session_id: str,
    ) -> None:
        """Link the user to the chat when the file can't be attached here —
        covers missing, unavailable, errored and too-large cases alike."""
        linked_session = await get_chat_session(session_id)
        session_url = copilot_session_url(
            session_id,
            linked_session.organization_id if linked_session else None,
            linked_session.team_id if linked_session else None,
        )
        if session_url is None:
            logger.warning(
                "No base URL configured; can't render fallback link for %s",
                artifact.file_id,
            )
            await self._send_artifact_note(adapter, target_id, artifact)
            return
        await adapter.send_link(
            target_id,
            f"Open AutoGPT to download `{artifact.display_name}`.",
            link_label="Open in AutoGPT",
            link_url=session_url,
        )

    async def _send_artifact_note(
        self,
        adapter: PlatformAdapter,
        target_id: str,
        artifact: WorkspaceArtifactLink,
    ) -> None:
        await adapter.send_message(
            target_id,
            f"_(produced `{artifact.display_name}` — open the chat to download)_",
        )

    # -- Post-turn --

    async def _rename_thread_from_session_title(
        self,
        adapter: PlatformAdapter,
        thread_id: str,
        session_id: str,
        platform: str,
        platform_server_id: str | None,
        platform_user_id: str,
        expected_owner_user_id: str,
    ) -> None:
        link = platform_link_guard(
            self._api,
            platform,
            platform_server_id,
            platform_user_id,
            expected_owner_user_id,
        )

        async def rename() -> bool:
            """Whether nothing is left to try: renamed, or never to be."""
            session = await get_chat_session(session_id, expected_owner_user_id)
            if session is None:
                return True
            scope = (session.organization_id, session.team_id)
            # Asked of the database manager: the bot process has no
            # database of its own, so a check from `backend.data.tenancy`
            # would reach a client that isn't connected.
            if not await credit_db().has_live_resource_access(
                expected_owner_user_id, scope[0], scope[1], "view"
            ):
                return True
            session = await get_chat_session(session_id, expected_owner_user_id)
            if session is None or (session.organization_id, session.team_id) != scope:
                return True
            if not session.title:
                return False
            await adapter.rename_thread(
                thread_id,
                clamp_thread_name(session.title, adapter.max_thread_name_length),
            )
            return True

        for attempt in range(TITLE_RENAME_ATTEMPTS):
            try:
                # Only while the link is still the owner's: checked before,
                # during and after (`PlatformLinkOwnerGuard`). A check that
                # gets no answer is tried again on the next attempt.
                if await link.run(rename()):
                    return
            except (PlatformLinkLost, ValueError):
                return
            except Exception:
                logger.warning(
                    "Failed to fetch or apply generated title for %s (attempt %d/%d)",
                    session_id,
                    attempt + 1,
                    TITLE_RENAME_ATTEMPTS,
                    exc_info=True,
                )
            if attempt < TITLE_RENAME_ATTEMPTS - 1:
                await sleep(TITLE_RENAME_INTERVAL_SECONDS)

    def _track_stream_error(self, ctx: MessageContext, error_kind: str) -> None:
        self._api.track_event(
            platform=ctx.platform,
            event_type="stream_error",
            server_id=ctx.server_id,
            channel_type=ctx.channel_type,
            error_kind=error_kind,
        )


async def _send_setup_card(
    adapter: PlatformAdapter,
    target_id: str,
    ctx: MessageContext,
    session_id: str,
    setup_output: dict[str, Any],
    owner_user_id: str | None,
) -> None:
    # The button opens the session in its own organization and team.
    linked_session = await get_chat_session(session_id, owner_user_id)
    session_url = copilot_session_url(
        session_id,
        linked_session.organization_id if linked_session else None,
        linked_session.team_id if linked_session else None,
    )
    message = _setup_required_message(setup_output)
    if session_url is None:
        # No base URL configured — fall back to plain text since
        # Discord rejects relative URLs on link buttons.
        logger.warning(
            "No frontend/platform base URL configured; "
            "sending setup-required prompt without a button"
        )
        await adapter.send_message(
            target_id, message, mentionable_users=ctx.mentionable_users
        )
        return
    await adapter.send_link(
        target_id,
        message,
        link_label="Open AutoGPT",
        link_url=session_url,
    )


async def _send_failure(
    adapter: PlatformAdapter,
    target_id: str,
    ctx: MessageContext,
    exc: BaseException,
) -> None:
    category = failures.categorize(exc)
    reference = failures.new_reference()
    failures.report_failure(exc, category, reference, platform=ctx.platform)
    await adapter.send_message(target_id, failures.failure_reply(category, reference))


async def _keep_typing(adapter: PlatformAdapter, target_id: str) -> None:
    """Re-fire the typing indicator so it doesn't expire mid-stream.

    Cadence is the adapter's ``typing_refresh_interval`` — platform indicators
    auto-expire at different rates. Ends when it is cancelled, even by a
    cancel a call dropped: the turn waits for it to end. A cancel the typing
    call dropped ends it as that call returns, not one interval (up to 8 s)
    later.
    """
    try:
        while True:
            raise_a_dropped_cancel()
            await adapter.start_typing(target_id)
            raise_a_dropped_cancel()
            await sleep(adapter.typing_refresh_interval)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.debug("Typing loop error", exc_info=True)


def copilot_session_url(
    session_id: str,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> str | None:
    """Absolute URL to the live copilot session, or None if no base URL set."""
    config = Settings().config
    base_url = (config.frontend_base_url or config.platform_base_url).rstrip("/")
    if not base_url:
        return None
    return f"{base_url}{copilot_path(session_id, organization_id, team_id)}"


def _setup_dropped_message() -> str:
    return (
        "⚠️ AutoGPT tried to send you a sign-in link, but the data arrived "
        "corrupted so the button couldn't be shown. Please ask it to try that "
        "step again."
    )


def _setup_required_message(setup_output: dict[str, Any]) -> str:
    message = str(setup_output.get("message") or "").strip()
    if not message:
        message = (
            "AutoGPT needs you to sign in or authorize an integration "
            "before it can continue."
        )

    return (
        f"{message}\n\n"
        "Click the button below to open your AutoGPT chat and finish setup "
        "there. Reply here when you're done."
    )


async def _send_clarification(
    adapter: PlatformAdapter,
    target_id: str,
    ctx: MessageContext,
    clarification_output: dict[str, Any],
) -> None:
    """Send the questions as native choice buttons/select, or as the existing
    numbered-text rendering chunked to the adapter's message cap.

    All-or-nothing per payload. Native sends happen one question at a time
    while text questions are batched into a single numbered message, so
    mixing the two in one payload would deliver them out of order (Q1, Q3,
    then Q2) and the user would answer against the wrong numbering. If any
    question can't go native, the whole payload goes as text — which is
    ordered, and is the rendering that already worked.
    """
    questions = list(clarification_output.get("questions") or [])
    if questions and all(_fits_native(adapter, q) for q in questions):
        if await _send_native_choices(adapter, target_id, ctx, questions):
            return
        # A native send failed part-way; fall through and render the whole
        # payload as text so no question is silently lost.

    if not questions:
        return
    message = _clarification_message(clarification_output)
    for chunk in iter_chunks(message, adapter.chunk_flush_at):
        await adapter.send_message(
            target_id, chunk, mentionable_users=ctx.mentionable_users
        )


async def _send_card(
    api: BotBackend,
    adapter: PlatformAdapter,
    target_id: str,
    ctx: MessageContext,
    session_id: str,
    review_id: str,
) -> bool:
    """Post a held call's card as buttons; with no card, or buttons that fail,
    a link to answer it in AutoGPT. Whether anything went out. Never raises:
    the turn goes on."""
    try:
        card = await api.open_card(
            ctx.platform, ctx.server_id, ctx.user_id, session_id, review_id
        )
    except Exception:
        logger.exception(f"Could not open a channel card for {review_id}")
        card = None
    if card is not None:
        try:
            if adapter.supports_choice_buttons and await adapter.send_choice_buttons(
                target_id,
                card.text,
                card.options,
                card.token,
                kind=choices.CARD_KIND,
            ):
                return True
        except Exception:
            logger.exception(f"Card buttons failed on {adapter.platform_name}")
    text = card.text if card is not None else _NO_CARD
    session_url = copilot_session_url(session_id)
    try:
        if session_url is None:
            await adapter.send_message(target_id, text)
        else:
            await adapter.send_link(
                target_id, text, link_label="Answer in AutoGPT", link_url=session_url
            )
    except Exception:
        logger.exception(f"Card fallback failed on {adapter.platform_name}")
        return False
    return True


def _fits_native(adapter: PlatformAdapter, question: Any) -> bool:
    """Whether ``question`` can be rendered as this adapter's native widget."""
    if not isinstance(question, dict):
        return False
    text = str(question.get("question") or "").strip()
    options = _question_options(question)
    if not adapter.supports_choice_buttons or not text or not options:
        return False
    # A native button consumes the question on the first click, so a
    # multi-select one goes as numbered text the user can answer "1, 3" to.
    if question.get("allow_multiple"):
        return False
    if len(options) > adapter.max_choice_options:
        return False
    # A clipped label is worse than no button: two options sharing a prefix
    # render identically while each still dispatches its own full text.
    if any(len(option) > adapter.max_choice_label_length for option in options):
        return False
    # Nothing else chunks the question text, and every adapter's send raises
    # past its cap — which, before this check, surfaced as a generic turn
    # error instead of the numbered text that would have fitted. Measure what
    # actually goes on the wire: each adapter localizes first, and HTML or
    # mrkdwn escaping can push a question that fitted over the cap.
    rendered = adapter.localize_markup(_native_question_text(text))
    return len(rendered) <= adapter.max_message_length


def _native_question_text(text: str) -> str:
    return f"❓ {text}"


async def _send_native_choices(
    adapter: PlatformAdapter,
    target_id: str,
    ctx: MessageContext,
    questions: list[Any],
) -> bool:
    """Send every question as native choice buttons; False if any didn't land.

    An adapter may either return False or raise (Telegram and Teams have no
    non-raising failure path at all), and Redis can fail under either
    ``store_choice`` or ``clear_choice``. Every one of those must mean "fall
    back to text": an exception escaping here reaches the caller's generic
    handler, which reports "AutoGPT ran into an error", abandons the
    half-consumed turn, and leaves any token alive for its full TTL — with
    the question delivered in no form at all, not even as numbered text.

    Each token is bound to ``ctx.user_id`` — the person who asked — so a
    bystander in a shared channel cannot consume the question by clicking.

    On failure every token minted for this payload is cleared, not just the
    one that failed. A question already sent natively is about to be
    re-rendered as text, and a live button beside that text would answer the
    turn a second time; a cleared token makes the stale button report that
    it has expired, which is exactly right next to the text version.
    """
    minted: list[str] = []
    try:
        for question in questions:
            options = _question_options(question)
            text = str(question.get("question") or "").strip()
            token = await choices.store_choice(
                adapter.platform_name, options, ctx.user_id
            )
            minted.append(token)
            if not await adapter.send_choice_buttons(
                target_id,
                _native_question_text(text),
                options,
                token,
                mentionable_users=ctx.mentionable_users,
            ):
                break
        else:
            return True
    except Exception:
        logger.exception(
            "Native choice delivery failed on %s; falling back to text",
            adapter.platform_name,
        )
    await _discard_choice_tokens(adapter.platform_name, minted)
    return False


async def _discard_choice_tokens(platform: str, tokens: list[str]) -> None:
    """Invalidate tokens whose questions are about to be re-sent as text.

    Never raises: this runs on the failure path, and letting Redis take the
    text fallback down with it is the failure this whole path exists to
    prevent. A token that outlives its clear expires on its own TTL.
    """
    for token in tokens:
        try:
            await choices.clear_choice(platform, token)
        except Exception:
            logger.exception("Could not clear choice token on %s", platform)


def _question_options(question: dict[str, Any]) -> list[str]:
    # `options` is model-shaped: a non-list value here would be iterated
    # character by character (a string) or raise (an int), so anything that
    # isn't a list means "no options" and the question renders as free text.
    options = question.get("options")
    if not isinstance(options, list):
        return []
    return [str(option).strip() for option in options if str(option).strip()]


def _clarification_message(clarification_output: dict[str, Any]) -> str:
    """Render an ask_question payload as plain text with numbered options.

    Used for questions ``_send_clarification`` couldn't render as native
    choice buttons/select (free-text questions, too many options, or an
    adapter without native support) -- every adapter already supports
    ``send_message``, and a typed reply (a number or free text) flows into
    the session exactly like a normal chat message, so this is always a
    working fallback.
    """
    blocks: list[str] = []
    for question in clarification_output.get("questions") or []:
        if not isinstance(question, dict):
            continue
        text = str(question.get("question") or "").strip()
        if not text:
            continue
        options = _question_options(question)
        block = f"❓ {text}"
        if options:
            numbered = "\n".join(f"{i}. {o}" for i, o in enumerate(options, 1))
            block = f"{block}\n{numbered}"
            if question.get("allow_multiple"):
                block = f"{block}\n(Pick one or more.)"
        blocks.append(block)

    if not blocks:
        fallback = str(clarification_output.get("message") or "").strip()
        return fallback or "AutoGPT has a question before it can continue."

    body = "\n\n".join(blocks)
    footer = "Reply with a number, or just type your answer."
    return f"{body}\n\n{footer}"
