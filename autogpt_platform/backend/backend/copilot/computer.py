"""An owner's computer on E2B: what exists, and how to turn its screen on.

One box per owner: the same sandbox ``bash_exec`` runs in, on our desktop
image (``backend.util.e2b_template``).  Nothing graphical runs until someone
asks for the screen.  ``open_desktop`` starts X, XFCE and the VNC stream *in
that box* and hands back the live stream, whether the ask comes from the
``start_desktop`` tool inside a turn or from the Computer tab and side
panel.  The box pauses at turn end like any other and comes back with the
screen exactly as it was, but under a fresh stream password: the password
is kept here, off the box, and when the turn-end pause comes the stream is
stopped and the password forgotten, so a stream URL that may have leaked
stops working there.  "Screen on" therefore means the display was started
in this box; the next open is what serves it again.

One pause is out of our hands: a box left idle is paused by E2B's own
timeout with its stream still up, and any request to the stream URL resumes
it.  That stream is stopped at our next connect to the box
(``e2b_sandbox._settle_stream``), not before.

``describe_computer`` only lists: it never connects, so a paused box stays
paused (connecting is what E2B's auto-resume reacts to).  Whether the screen
is on is remembered in Redis next to the box id, because asking the box
would wake it.
"""

import asyncio
import logging
import time
import uuid
from datetime import datetime
from typing import Literal, Mapping, Optional

from e2b import SandboxState
from pydantic import BaseModel

from backend.blocks.desktop._api import DesktopSession, DesktopStream
from backend.blocks.desktop._common import (
    SHARED_PATH,
    WORKSPACE_PATH,
    workspace_volume_mounts,
)
from backend.copilot.org_cost_context import attributed_usage
from backend.copilot.sdk.env import config as chat_config
from backend.copilot.token_tracking import persist_and_record_usage
from backend.copilot.tools.e2b_sandbox import (
    KEEP_CEILING,
    METADATA_MOUNTS,
    Ceiling,
    SandboxLookupError,
    SandboxOwner,
    get_or_create_owner_sandbox,
    list_owned_sandboxes,
)
from backend.data.entitlement_limits import platform_spend_refusal
from backend.data.redis_client import get_redis_async
from backend.util.desktop_preview import create_preview_link
from backend.util.sandbox_limits import SandboxLimitError

logger = logging.getLogger(__name__)

_DESKTOP_RESOLUTION = (1280, 720)

# Turning the screen on can be a box creation (volume resolution, up to three
# create attempts), the display coming up and the home setup: about four
# minutes at the very worst.  The open is cut off before the lock can lapse,
# so a second opener can never slip in under a still-running first one, and
# it waits about as long.
_DESKTOP_LOCK_TTL_SECONDS = 300
_DESKTOP_OPEN_DEADLINE_SECONDS = _DESKTOP_LOCK_TTL_SECONDS - 15
_DESKTOP_LOCK_WAIT_SECONDS = 300
_DESKTOP_LOCK_POLL_SECONDS = 0.5
_UNLOCK_SCRIPT = (
    'if redis.call("get", KEYS[1]) == ARGV[1] then '
    'return redis.call("del", KEYS[1]) else return 0 end'
)

_DESKTOP_BLOCK_NAME = "copilot:desktop"
# Per owner, the end of the running time UI opens have already been charged
# for: an open is charged only for what it adds past it.
_CHARGED_UNTIL_KEY_PREFIX = "copilot:e2b:desktop-charged-until:"
# ARGV: now, the end this open arms, the key's TTL (all whole seconds).
_CHARGE_SCRIPT = (
    'local charged = tonumber(redis.call("get", KEYS[1]) or "0") '
    "local now = tonumber(ARGV[1]) "
    "local armed = tonumber(ARGV[2]) "
    "if armed <= charged then return 0 end "
    'redis.call("set", KEYS[1], ARGV[2], "EX", ARGV[3]) '
    "return armed - math.max(now, charged)"
)


class DesktopRefused(Exception):
    """An open from the UI refused under the user's usage allowance.  The
    message is written for the user."""


class SandboxSummary(BaseModel):
    """The owner's box as E2B reports it, without waking it."""

    sandbox_id: str
    state: Literal["running", "paused"]
    started_at: datetime
    cpu_count: int
    memory_mb: int
    template_id: str
    mounts_attached: bool


class ComputerInfo(BaseModel):
    """The owner's computer: its one box, whether its screen is on, its volumes."""

    owner_kind: Literal["session", "expert"]
    owner_id: str
    e2b_active: bool
    box: Optional[SandboxSummary] = None
    screen_on: bool = False
    # path -> volume name; empty when the owner has no volumes (no user).
    mounts: dict[str, str] = {}
    workspace_path: str = WORKSPACE_PATH
    shared_path: str = SHARED_PATH


def computer_owner(
    session_id: str, expert_id: Optional[str], teams_expert: Optional[str] = None
) -> SandboxOwner:
    return SandboxOwner.for_session(session_id, expert_id, teams_expert)


async def describe_computer(
    owner: SandboxOwner, mounts: Mapping[str, str], *, user_id: Optional[str] = None
) -> ComputerInfo:
    """List the owner's box and screen state without resuming anything.

    *user_id* limits it to a box made for that person, as a chat's must be.
    """
    api_key = chat_config.active_e2b_api_key
    info = ComputerInfo(
        owner_kind=owner.kind,
        owner_id=owner.id,
        e2b_active=api_key is not None,
        mounts=dict(mounts),
    )
    if not api_key:
        return info
    try:
        boxes = await list_owned_sandboxes(owner, api_key, user_id=user_id)
    except SandboxLookupError as exc:
        # A listing is informational; show nothing rather than fail the page.
        logger.warning("[E2B] describe_computer: %s", exc)
        return info
    if not boxes:
        return info
    box = boxes[0]
    info.box = SandboxSummary(
        sandbox_id=box.sandbox_id,
        state="running" if box.state == SandboxState.RUNNING else "paused",
        started_at=box.started_at,
        cpu_count=box.cpu_count,
        memory_mb=box.memory_mb,
        template_id=box.template_id,
        mounts_attached=(box.metadata or {}).get(METADATA_MOUNTS) == "attached",
    )
    info.screen_on = await screen_is_on(owner, box.sandbox_id)
    return info


async def open_desktop_from_ui(
    owner: SandboxOwner,
    mounts: Mapping[str, str],
    api_key: str,
    *,
    user_id: str,
    session_id: Optional[str] = None,
    organization_id: str | None = None,
) -> tuple[DesktopStream, bool, bool]:
    """``open_desktop`` for the Computer tab and side panel, which no turn stands behind.

    A turn that opens the box was admitted against the user's usage allowance;
    this open checks the allowance itself, raising :class:`DesktopRefused` once
    it is spent, and charges the user for the running time it arms on the box.
    """
    if refusal := await platform_spend_refusal(
        user_id, organization_id, surface="chat"
    ):
        raise DesktopRefused(refusal)
    charge = True
    try:
        return await open_desktop(
            owner, mounts, api_key, user_id=user_id, session_id=session_id
        )
    except SandboxLimitError:
        # Refused before any box was started or woken.
        charge = False
        raise
    finally:
        # A failed open is charged too: the connect arms the box before its
        # display can fail.
        if charge:
            await _charge_box_time(
                owner,
                user_id=user_id,
                session_id=session_id,
                organization_id=organization_id,
            )


async def open_desktop(
    owner: SandboxOwner,
    mounts: Mapping[str, str],
    api_key: str,
    *,
    user_id: Optional[str],
    session_id: Optional[str] = None,
    providers: Ceiling = KEEP_CEILING,
) -> tuple[DesktopStream, bool, bool]:
    """Turn the screen on in the owner's box; return ``(stream, first_time, shared)``.

    Finds or creates the owner's box the same way a turn does, then starts
    the display and stream inside it.  Opening from outside a turn does not
    count as one, so the turn-end pause still fires when the agent finishes;
    an idle box opened from the UI is paused by the lifecycle timeout instead.
    A caller outside a turn goes through ``open_desktop_from_ui``.
    *user_id* is who the stream link is issued to (see ``_owner_bound``) and,
    with *session_id*, provenance stamped on a newly created box.
    *providers* is the turn's ceiling on connected accounts when a turn opens
    it (``start_desktop``); the UI has none and keeps the box's.

    One opener at a time per owner: the panel's button and the model's
    ``start_desktop`` (or two tabs) would otherwise race to start a second
    display and VNC stack in the same box.  A second opener waits for the
    first and then reuses its stream.
    """
    if not user_id:
        raise ValueError("A desktop needs an authenticated user to issue its link to")
    redis = await get_redis_async()
    lock_key = owner.display_lock_key()
    token = uuid.uuid4().hex
    waited = 0.0
    while not await redis.set(lock_key, token, nx=True, ex=_DESKTOP_LOCK_TTL_SECONDS):
        if waited >= _DESKTOP_LOCK_WAIT_SECONDS:
            raise RuntimeError(f"Another request is still opening {owner}'s desktop")
        await asyncio.sleep(_DESKTOP_LOCK_POLL_SECONDS)
        waited += _DESKTOP_LOCK_POLL_SECONDS
    try:
        return await asyncio.wait_for(
            _open_desktop_locked(
                owner,
                mounts,
                api_key,
                user_id=user_id,
                session_id=session_id,
                providers=providers,
            ),
            timeout=_DESKTOP_OPEN_DEADLINE_SECONDS,
        )
    finally:
        await redis.eval(_UNLOCK_SCRIPT, 1, lock_key, token)


async def _open_desktop_locked(
    owner: SandboxOwner,
    mounts: Mapping[str, str],
    api_key: str,
    *,
    user_id: str,
    session_id: Optional[str],
    providers: Ceiling = KEEP_CEILING,
) -> tuple[DesktopStream, bool, bool]:
    sandbox = await get_or_create_owner_sandbox(
        owner,
        api_key,
        timeout=chat_config.e2b_sandbox_timeout,
        template=chat_config.e2b_sandbox_template,
        on_timeout=chat_config.e2b_sandbox_on_timeout,
        volume_mounts=mounts,
        user_id=user_id,
        session_id=session_id,
        count_turn=False,
        providers=providers,
    )
    was_on = await screen_is_on(owner, sandbox.sandbox_id)
    desktop = DesktopSession(sandbox)
    await desktop.ensure_display(*_DESKTOP_RESOLUTION)
    shared = await desktop.is_workspace_mounted()
    if shared and not was_on:
        # Browser downloads and saved files land in the durable home.
        await desktop.ensure_persistent_home()
    # The password issued last time, if the box has run without a pause
    # since; otherwise the stack restarts under a new one.
    stream, password = await desktop.start_stream(
        await _stream_password(owner) if was_on else None
    )
    await _remember_screen(owner, sandbox.sandbox_id, password)
    return _owner_bound(stream, user_id, owner, password), not was_on, shared


@attributed_usage(org_param="organization_id")
async def _charge_box_time(
    owner: SandboxOwner,
    *,
    user_id: str,
    session_id: Optional[str],
    organization_id: str | None = None,
) -> None:
    """Charge *user_id* for the running time an open arms on *owner*'s box,
    at ``e2b_desktop_usd_per_hour``, less what earlier opens already paid for."""
    running_time = chat_config.e2b_sandbox_timeout
    rate = chat_config.e2b_desktop_usd_per_hour
    if running_time <= 0 or rate <= 0:
        return
    now = int(time.time())
    redis = await get_redis_async()
    seconds = int(
        await redis.eval(
            _CHARGE_SCRIPT,
            1,
            f"{_CHARGED_UNTIL_KEY_PREFIX}{owner.kind}:{owner.id}",
            now,
            now + running_time,
            running_time,
        )
    )
    if seconds <= 0:
        return
    await persist_and_record_usage(
        session=None,
        user_id=user_id,
        prompt_tokens=0,
        completion_tokens=0,
        log_prefix="[Desktop]",
        cost_usd=seconds * rate / 3600,
        model=chat_config.e2b_sandbox_template,
        provider="e2b",
        block_name_override=_DESKTOP_BLOCK_NAME,
        chat_session_id_override=session_id,
        org_id=organization_id,
        expert_id=owner.id if owner.is_expert else None,
        extra_metadata={"surface": "desktop", "seconds": seconds},
    )


async def screen_is_on(owner: SandboxOwner, sandbox_id: str) -> bool:
    """Whether ``open_desktop`` has run on *this* box (a replaced box starts off)."""
    redis = await get_redis_async()
    raw = await redis.get(owner.display_key())
    value = raw.decode() if isinstance(raw, bytes) else raw
    return value == sandbox_id


async def _stream_password(owner: SandboxOwner) -> Optional[str]:
    redis = await get_redis_async()
    raw = await redis.get(owner.stream_key())
    value = raw.decode() if isinstance(raw, bytes) else raw
    return value or None


async def _remember_screen(owner: SandboxOwner, sandbox_id: str, password: str) -> None:
    """Record the screen as on in this box, and the password its stream uses.

    The password is remembered only as long as the box could have kept
    running: its expiry is the box's running-time limit, pushed out again
    whenever a connect re-arms that limit (``e2b_sandbox._settle_stream``),
    and the turn-end pause stops the stream and drops it outright
    (``e2b_sandbox._revoke_stream``).
    """
    redis = await get_redis_async()
    await redis.set(owner.display_key(), sandbox_id, ex=owner.ttl)
    await redis.set(owner.stream_key(), password, ex=chat_config.e2b_sandbox_timeout)


def _owner_bound(
    stream: DesktopStream, user_id: str, owner: SandboxOwner, password: str
) -> DesktopStream:
    """The stream with its URL replaced by an owner-bound link.

    The real URL carries the desktop's password.  It stays on the backend;
    what the tool result, the chat message and the API hand out is a link
    to ``/api/desktop-preview`` that only *user_id* can redeem, and only
    while this stream is still the one *owner*'s box serves, and, in a chat
    with a team's expert, while they are in the team.
    """
    link = create_preview_link(
        user_id,
        stream.url,
        stream_key=owner.stream_key(),
        password=password,
        team_chat=owner.id if owner.teams_expert else None,
    )
    return stream.model_copy(update={"url": link, "requires_auth": True})


def mounts_for(
    user_id: Optional[str], expert_id: Optional[str], *, team_expert: bool
) -> dict[str, str]:
    """The screen is on the same box as the shell, so it mounts what the shell mounts.

    Same rule as ``workspace_volume_mounts``: an expert always gets its own
    home, the user's shared volume only when there is a user.
    """
    return workspace_volume_mounts(user_id, expert_id, team_expert=team_expert)
