"""Proactive (backend → platform) message delivery.

Turns an *already-authenticated* "post this to a channel" request into
adapter calls. Two concerns live here, both platform-agnostic:

- **Authorization** — a user may only post into channels that belong to a
  server they've linked (``BotBackend.list_linked_server_ids``). Channel
  resolution is funneled through that allowlist so an unauthorized target can
  never be reached, whether referenced by ID or by name. Editing needs a
  second, stronger fact: the channel allowlist is shared by everyone linked
  to that server, so an edit additionally requires an authorship record
  (``sent_messages``) proving *this* account had the bot post that message.
- **Resolution** — a human channel reference (``#announcements``, a bare
  name, or a raw snowflake ID) is mapped to a concrete channel ID.

The adapter owns everything platform-specific (enumerating channels, sending,
thread creation); this module never imports ``discord``.
"""

import asyncio
import logging
from collections.abc import Awaitable
from typing import Literal, Optional, TypeVar

from pydantic import BaseModel

from backend.copilot.bot.adapters.base import ChannelInfo, EditOutcome, PlatformAdapter
from backend.copilot.bot.bot_backend import BotBackend, platform_link_guard
from backend.copilot.bot.sent_messages import record_sent, sender_of
from backend.data.db_accessors import LiveResourceAccessRevoked, PlatformLinkOwnerGuard

logger = logging.getLogger(__name__)
OUTBOUND_ACTION_TIMEOUT_SECONDS = 30
T = TypeVar("T")


class PlatformLinkLostError(RuntimeError):
    pass


# Maps an adapter's EditOutcome to the stable error code a tool/LLM can relay.
_EDIT_OUTCOME_ERRORS: dict[EditOutcome, str] = {
    EditOutcome.UNSUPPORTED: "edit_unsupported",
    EditOutcome.NOT_FOUND: "message_not_found",
    EditOutcome.FAILED: "edit_failed",
}


class DeliveryResult(BaseModel):
    """Outcome of a proactive post, shaped for a tool/LLM to relay.

    ``error`` is a stable machine code (e.g. ``not_authorized``) so the
    caller can phrase its own user-facing message; ``ok`` is the only field
    callers must branch on.
    """

    ok: bool
    kind: Literal["message", "thread", "dm"]
    channel_id: Optional[str] = None
    ref_id: Optional[str] = None
    url: Optional[str] = None
    error: Optional[str] = None


class EditResult(BaseModel):
    """Outcome of a proactive edit, shaped for a tool/LLM to relay."""

    ok: bool
    error: Optional[str] = None


async def list_channels(
    adapter: PlatformAdapter,
    api: BotBackend,
    platform: str,
    user_id: str,
) -> list[ChannelInfo]:
    """List channels ``user_id`` may post to via the bot on ``platform``."""
    server_ids = tuple(sorted(set(await api.list_linked_server_ids(platform, user_id))))
    if not server_ids:
        return []
    channels: list[ChannelInfo] = []
    for server_id in server_ids:
        link = await _outbound_link(api, platform, user_id, server_id, None)
        if link is None:
            continue
        try:
            listed = await _run_outbound_action(
                link, adapter.list_text_channels((server_id,))
            )
        except (TimeoutError, PlatformLinkLostError) as error:
            logger.warning("Channel enumeration aborted: %s", error)
            continue
        channels.extend(channel for channel in listed if channel.server_id == server_id)
    return channels


async def deliver_message(
    adapter: PlatformAdapter,
    api: BotBackend,
    platform: str,
    user_id: str,
    channel: str,
    content: str,
) -> DeliveryResult:
    """Post ``content`` to ``channel`` (name or ID) as a standalone message."""
    if not content or not content.strip():
        return DeliveryResult(ok=False, kind="message", error="empty_content")
    channel_id, server_id, error = await _resolve_target(
        adapter, api, platform, user_id, channel
    )
    if channel_id is None:
        return DeliveryResult(ok=False, kind="message", error=error)
    assert server_id is not None
    link = await _outbound_link(api, platform, user_id, server_id, None)
    if link is None:
        return DeliveryResult(ok=False, kind="message", error="not_authorized")
    try:
        ref = await _send_outbound(
            link, adapter.post_channel_message(channel_id, content)
        )
    except (TimeoutError, PlatformLinkLostError) as error:
        logger.warning("Outbound platform message aborted: %s", error)
        ref = None
    if ref is None:
        return DeliveryResult(
            ok=False, kind="message", channel_id=channel_id, error="send_failed"
        )
    await record_sent(
        platform,
        channel_id,
        ref.id,
        user_id,
        chunk_count=ref.chunk_count,
        editable=ref.editable,
    )
    return DeliveryResult(
        ok=True, kind="message", channel_id=channel_id, ref_id=ref.id, url=ref.url
    )


async def deliver_dm(
    adapter: PlatformAdapter,
    api: BotBackend,
    platform: str,
    user_id: str,
    content: str,
) -> DeliveryResult:
    """Send ``content`` to ``user_id``'s own DM with the bot.

    Authorization is the DM link itself: the target is always the calling
    user's linked platform account, never a caller-supplied recipient — so a
    user can only ever DM themself.
    """
    if not content or not content.strip():
        return DeliveryResult(ok=False, kind="dm", error="empty_content")
    platform_user_id = await api.get_dm_user_id(platform, user_id)
    if platform_user_id is None:
        return DeliveryResult(ok=False, kind="dm", error="no_dm_link")
    link = await _outbound_link(api, platform, user_id, None, platform_user_id)
    if link is None:
        return DeliveryResult(ok=False, kind="dm", error="no_dm_link")
    try:
        channel_id = await _run_outbound_action(
            link, adapter.open_dm_channel(platform_user_id)
        )
    except (TimeoutError, PlatformLinkLostError) as error:
        logger.warning("Outbound DM channel open aborted: %s", error)
        channel_id = None
    if channel_id is None:
        return DeliveryResult(ok=False, kind="dm", error="dm_unavailable")
    try:
        ref = await _send_outbound(
            link, adapter.post_channel_message(channel_id, content)
        )
    except (TimeoutError, PlatformLinkLostError) as error:
        logger.warning("Outbound DM delivery aborted: %s", error)
        ref = None
    if ref is None:
        return DeliveryResult(
            ok=False, kind="dm", channel_id=channel_id, error="send_failed"
        )
    await record_sent(
        platform,
        channel_id,
        ref.id,
        user_id,
        chunk_count=ref.chunk_count,
        editable=ref.editable,
    )
    return DeliveryResult(
        ok=True, kind="dm", channel_id=channel_id, ref_id=ref.id, url=ref.url
    )


async def create_thread(
    adapter: PlatformAdapter,
    api: BotBackend,
    platform: str,
    user_id: str,
    channel: str,
    thread_name: str,
    content: str,
) -> DeliveryResult:
    """Create a standalone thread in ``channel`` and post ``content`` in it."""
    if not content or not content.strip():
        return DeliveryResult(ok=False, kind="thread", error="empty_content")
    channel_id, server_id, error = await _resolve_target(
        adapter, api, platform, user_id, channel
    )
    if channel_id is None:
        return DeliveryResult(ok=False, kind="thread", error=error)
    assert server_id is not None
    link = await _outbound_link(api, platform, user_id, server_id, None)
    if link is None:
        return DeliveryResult(ok=False, kind="thread", error="not_authorized")
    try:
        ref = await _send_outbound(
            link, adapter.create_channel_thread(channel_id, thread_name, content)
        )
    except (TimeoutError, PlatformLinkLostError) as error:
        logger.warning("Outbound platform thread creation aborted: %s", error)
        ref = None
    if ref is None:
        return DeliveryResult(
            ok=False, kind="thread", channel_id=channel_id, error="thread_failed"
        )
    # The body lives inside the new thread, not the channel it was created
    # from, so both the edit target and any follow-up post belong there.
    thread_channel_id = ref.channel_id or channel_id
    await record_sent(
        platform,
        thread_channel_id,
        ref.id,
        user_id,
        chunk_count=ref.chunk_count,
        editable=ref.editable,
    )
    return DeliveryResult(
        ok=True,
        kind="thread",
        channel_id=thread_channel_id,
        ref_id=ref.id,
        url=ref.url,
    )


async def edit_message(
    adapter: PlatformAdapter,
    api: BotBackend,
    platform: str,
    user_id: str,
    target: Literal["channel", "dm"],
    channel_id: str,
    ref_id: str,
    content: str,
) -> EditResult:
    """Edit a message previously posted via ``deliver_message``/``deliver_dm``.

    Two independent gates, both required:

    1. **Authorship** — ``sent_messages`` must hold a record that this same
       ``user_id`` had the bot post this ``ref_id``. Without it, "the channel
       is in a server you linked" is the only check, and that is shared by
       every user linked to the server: Alice could rewrite Bob's post, or any
       reply the bot made to a third party. A message the bot sent as
       *conversation* (an inbound reply) is never recorded, so it can never be
       rewritten this way either.
    2. **Channel** — the channel is still re-derived from the user's links and
       required to match, exactly like ``_resolve_target`` does for a raw id.
       Redundant with (1) by construction, kept as defence in depth so a lost
       or forged record still can't reach an unlinked server.
    """
    if not content or not content.strip():
        return EditResult(ok=False, error="empty_content")

    record = await sender_of(platform, channel_id, ref_id)
    if record is None:
        return EditResult(ok=False, error="not_sender")
    sender_user_id, chunk_count, editable = record
    if sender_user_id != user_id:
        return EditResult(ok=False, error="not_sender")
    if not editable:
        return EditResult(ok=False, error="edit_unsupported_ref")
    if chunk_count > 1:
        # `ref_id` is only the first chunk, so an edit would rewrite the
        # opening and leave the rest of the post stale below it.
        return EditResult(ok=False, error="edit_chunked")

    if target == "dm":
        platform_user_id = await api.get_dm_user_id(platform, user_id)
        if platform_user_id is None:
            return EditResult(ok=False, error="no_dm_link")
        expected_channel_id = await adapter.open_dm_channel(platform_user_id)
        if expected_channel_id is None or expected_channel_id != channel_id:
            return EditResult(ok=False, error="not_authorized")
    else:
        server_ids = tuple(await api.list_linked_server_ids(platform, user_id))
        if not server_ids:
            return EditResult(ok=False, error="no_linked_servers")
        # No `looks_like_channel_id` gate here on purpose. The post path needs
        # it to tell a raw id from a channel *name*; the edit path takes no
        # names, and applying it would reject the encoded `team|channel|`
        # targets `list_text_channels` hands back for name-resolved Slack
        # posts. What keeps the edit path from being wider than the post path
        # is the authorship record above: a channel/ref pair only has one if
        # `_resolve_target` already authorized it for this same user, which is
        # strictly narrower than any id-shape test.
        guild_id = await adapter.get_channel_server_id(channel_id)
        if guild_id is None:
            return EditResult(ok=False, error="channel_not_found")
        if guild_id not in server_ids:
            return EditResult(ok=False, error="not_authorized")

    outcome = await adapter.edit_channel_message(channel_id, ref_id, content)
    if outcome is EditOutcome.OK:
        return EditResult(ok=True)
    return EditResult(ok=False, error=_EDIT_OUTCOME_ERRORS[outcome])


async def _resolve_target(
    adapter: PlatformAdapter,
    api: BotBackend,
    platform: str,
    user_id: str,
    channel: str,
) -> tuple[Optional[str], Optional[str], Optional[str]]:
    """Resolve a channel reference to an authorized channel ID.

    Returns ``(channel_id, None)`` on success or ``(None, error_code)``. Both
    the ID path and the name path are constrained to the user's linked
    servers, so resolution and authorization are the same step.
    """
    server_ids = tuple(await api.list_linked_server_ids(platform, user_id))
    if not server_ids:
        return None, None, "no_linked_servers"

    ref = channel.strip().lstrip("#").strip()
    if not ref:
        return None, None, "channel_not_found"

    if adapter.looks_like_channel_id(ref):
        guild_id = await adapter.get_channel_server_id(ref)
        if guild_id is None:
            return None, None, "channel_not_found"
        if guild_id not in server_ids:
            return None, None, "not_authorized"
        return ref, guild_id, None

    # `c.server_id in server_ids` is redundant with passing `server_ids` to
    # the adapter, but re-asserting it here keeps authorization correct even
    # if an adapter ever returns channels outside the requested servers.
    matches = [
        c
        for c in await adapter.list_text_channels(server_ids)
        if c.name.lower() == ref.lower() and c.server_id in server_ids
    ]
    if not matches:
        return None, None, "channel_not_found"
    if len(matches) > 1:
        return None, None, "ambiguous_channel"
    return matches[0].id, matches[0].server_id, None


async def _outbound_link(
    api: BotBackend,
    platform: str,
    user_id: str,
    platform_server_id: str | None,
    platform_user_id: str | None,
) -> PlatformLinkOwnerGuard | None:
    """A guard on the link a proactive post goes through, checked just now
    to be *user_id*'s; None when it isn't. Nothing is held, so an unlink
    waits for no post; the guard stops one within a check of it."""
    if platform_server_id is not None:
        active = platform_server_id in await api.list_linked_server_ids(
            platform, user_id
        )
    else:
        active = await api.get_dm_user_id(platform, user_id) == platform_user_id
    if not active:
        return None
    return platform_link_guard(
        api, platform, platform_server_id, platform_user_id or "", user_id
    )


async def _run_outbound_action(link: PlatformLinkOwnerGuard, action: Awaitable[T]) -> T:
    """*action*, stopped once its link is no longer its owner's
    (`PlatformLinkLostError`) or once it outlasts
    `OUTBOUND_ACTION_TIMEOUT_SECONDS` (`TimeoutError`)."""
    try:
        async with asyncio.timeout(OUTBOUND_ACTION_TIMEOUT_SECONDS):
            return await link.run(action, validated=True)
    except LiveResourceAccessRevoked as lost:
        raise PlatformLinkLostError("platform link authorization expired") from lost


async def _send_outbound(link: PlatformLinkOwnerGuard, send: Awaitable[T]) -> T:
    """*send* run as `_run_outbound_action` runs any action, but answered
    once the platform has taken it, even when the check after it then fails
    or times out: no check can take a post back, so it is recorded and
    reported as sent, and Otto doesn't send it again."""
    taken: list[T] = []

    async def kept() -> T:
        taken.append(result := await send)
        return result

    try:
        return await _run_outbound_action(link, kept())
    except (TimeoutError, PlatformLinkLostError) as error:
        if not taken:
            raise
        logger.warning(
            "Platform link check failed after the platform took a post: %s", error
        )
        return taken[0]
