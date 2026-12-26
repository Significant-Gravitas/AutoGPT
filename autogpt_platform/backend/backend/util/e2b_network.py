"""One door for every E2B box: where its egress is pinned.

Every ``AsyncSandbox.create`` and ``.connect`` in the backend goes through
``create_sandbox`` / ``connect_sandbox`` here, and a reattach to a running
command through ``reattach_command``; ``e2b_network_test`` fails on any that
does not.  That is the chokepoint at which a box's network is set:
the credential swap proxy (SECRT-2651) that every box will egress through,
so that the model never holds a real credential and nothing dials out
around the proxy.

Off by default.  With ``E2B_EGRESS_PROXY_ADDRESS`` empty, boxes are created
and reconnected exactly as before, egress direct, but for a box pinned while
an address was set: emptying it rolls the proxy back, and such a box is
un-pinned at its next reconnect rather than left naming a proxy that may be
the reason for the rollback.  Until then it reads as pinned, so its
commands keep placeholders.  With an address set,
every create pins the box's outbound TCP to that SOCKS5 proxy and every
reconnect re-applies it: ``update_network`` replaces the whole
configuration, so a box created before the address was set is pinned on
its first reconnect, and one created while it was set stays pinned only
because every reconnect says so again.  Do not set the address before the
proxy exists: E2B's proxy option fails closed, so a box pointed at nothing
has no egress at all, pip, npm and gh included.

With ``E2B_EGRESS_PROXY_PER_USER`` on as well, the address applies only to
the boxes of users the ``e2b-egress-proxy`` feature flag is on for, so a
deployment can switch the proxy on user by user.  The decision is made per
box, from its owner's user, at create and at every reconnect, and recorded
with the box (``box_pinned`` for its running stretch, a marker that outlives
a pause): whether its commands get placeholders or real tokens, its grants,
and its CA paths all follow what the box is actually pinned to, never the
flag read again.  A user switched off is un-pinned at the box's next
reconnect, and from then on gets real tokens again; one switched on is
pinned the same way.  An un-pinned box's commands get the real tokens; what
runs outside a command (the desktop's terminal and browser) keeps the
placeholders it started with and authenticates nowhere, as a box created
direct has no credential there at all: a real token is never put in a box's
own environment.  A flag answer that is not PostHog's own (no client, a
failed lookup) changes nothing: a new box is created direct, and a box
keeps the egress it had.

A pinned box is also made to trust the proxy's signing CA
(``e2b_proxy_trust``), on create and on a reconnect whose box lacks it: the
proxy terminates TLS to bound hosts, and without the CA every such
connection fails inside the box.

The per-box proxy credential is how the proxy knows whose connection it is
serving, and that mapping is the tenant boundary on the proxy's side.  A
credential is minted for one running stretch of a box: fresh at create,
fresh again at every reconnect, the previous one forgotten.  The proxy
looks the username up (``e2b:egress:cred:<username>``) and checks the
secret against the stored digest; the record names the owner and the user
whose credentials may be swapped in.  A box cannot claim another owner:
usernames are random, and the secret is handed to E2B's host, which dials
the proxy, never to anything running inside the box.

Known gap, to be settled by the spike on SECRT-2615: E2B tunnels TCP only.
DNS and QUIC leave the box directly.  QUIC is turned off in the browsers by
policy in the image; DNS stays an accepted side channel.
"""

import asyncio
import contextlib
import hashlib
import json
import logging
import secrets
from typing import Any, Awaitable, Callable, Literal, Optional, TypeVar, cast

from e2b import AsyncCommandHandle, AsyncSandbox
from e2b.exceptions import NotFoundException
from e2b.sandbox.sandbox_api import (
    SandboxEgressProxyOpts,
    SandboxNetworkOpts,
    SandboxNetworkUpdate,
)
from pydantic import BaseModel, ConfigDict

from backend.data.model import APIKeyCredentials
from backend.data.redis_client import get_redis_async
from backend.integrations.credential_scope import credential_organization_id
from backend.integrations.credentials_store import is_system_credential
from backend.util.e2b_proxy_trust import trust_proxy_ca, trusted_envs
from backend.util.sandbox_limits import USER_KEY, start_slot, stopped, tagged
from backend.util.sandbox_output import limit_sandbox_responses
from backend.util.settings import Secrets, Settings

logger = logging.getLogger(__name__)
# One JSON line per pin: which box, for whom, and which of the user's accounts
# its requests may be given.  Never a value; the proxy's own audit has the
# requests themselves.
audit_logger = logging.getLogger("backend.egress_audit")

_CREDENTIAL_KEY_PREFIX = "e2b:egress:cred:"
_BOX_KEY_PREFIX = "e2b:egress:box:"
# The box's provider ceiling, apart from its credential: a pause revokes the
# credential, and the ceiling must outlive it (see ``recorded_providers``).
_CEILING_KEY_PREFIX = "e2b:egress:ceiling:"
# What the box's network was last set to, apart from its credential: "1"
# pinned, "0" direct.  A pause revokes the credential, and a reconnect that
# un-pins the box must still know there is a pin to remove.  No record (one
# lapsed, a box from before it existed, a read that failed) is unknown, never
# direct: such a box is cleared on a direct decision, which costs one E2B call.
_PINNED_KEY_PREFIX = "e2b:egress:pinned:"
_PINNED_TTL = 30 * 24 * 3600
# Set, with no expiry, the first time a box is pinned: after a rollback, a
# box with no pin record may have been pinned then (its record lapsed), so
# it is cleared once.  A deployment that never had the proxy has no marker
# and its boxes cost no E2B call.
_EVER_PINNED_KEY = "e2b:egress:ever-pinned"
# A credential lives as long as a paused box can (E2B's paused-sandbox
# lifetime); every reconnect replaces it anyway.
_CREDENTIAL_TTL = 48 * 3600
_KILL_TIMEOUT_SECONDS = 10
_LOCK_KEY_PREFIX = "e2b:egress:lock:"
# A rotation is one E2B call and three Redis writes; the TTL only matters if
# the holder dies mid-way.
_ROTATION_LOCK_TTL = 60
_ROTATION_LOCK_WAIT = 30
# Block runs in flight on one kept box: two nodes can be fed one sandbox_id.
_HOLDERS_KEY_PREFIX = "e2b:egress:holders:"
# Past E2B's 24 h cap on a box's running time, so it never lapses mid-run. Every
# hold re-arms it: a count a killed run leaves behind lapses only this long unused.
_HOLDERS_TTL = 24 * 3600 + 15 * 60
# One script each, so a count is never left without its expiry and a hold
# landing between the decrement and the delete is never wiped.
_HOLD_SCRIPT = (
    'local n = redis.call("incr", KEYS[1]) '
    'redis.call("expire", KEYS[1], ARGV[1]) '
    "return n"
)
_RELEASE_SCRIPT = (
    'local n = redis.call("decr", KEYS[1]) '
    'if n <= 0 then redis.call("del", KEYS[1]) return 0 end '
    "return n"
)

S = TypeVar("S", bound=AsyncSandbox)


class EgressOwner(BaseModel):
    """Whose box a connection comes from: what the proxy audits and swaps for.

    ``session`` and ``expert`` are CoPilot boxes (``SandboxOwner``); ``block``
    is a graph execution's, keyed by the user.  *user_id* is who the box runs
    for.  Only a CoPilot box gets that user's credentials swapped in
    (``swaps``): a block runs a graph someone else may have written, and a
    marketplace agent must not get to act with the GitHub account of whoever
    runs it.

    *providers* is the ceiling on which of the user's providers the box may
    use (the turn's ``CopilotPermissions``); ``None`` means every one.  It is
    recorded with the credential, and the backend's swap service refuses a
    value for any provider outside it.
    """

    model_config = ConfigDict(frozen=True)

    kind: Literal["session", "expert", "block"]
    id: str
    user_id: Optional[str] = None
    providers: Optional[tuple[str, ...]] = None
    # The expert a team owns that a chat's box was made for: the backend's swap
    # service answers it as nobody else.
    teams_expert: Optional[str] = None

    @property
    def label(self) -> str:
        return f"{self.kind}:{self.id}"

    @property
    def swaps(self) -> bool:
        return self.kind != "block" and self.user_id is not None


class ProxyCredential(BaseModel):
    """What E2B's host presents to the proxy for one running stretch of a box.

    The secret is 256 random bits, not a password anyone chose: it goes into
    the SOCKS5 ``password`` field, but there is nothing to dictionary-attack,
    so the record keeps a plain SHA-256 digest of it, as for any API token.
    """

    model_config = ConfigDict(frozen=True)

    username: str
    secret: str


def proxy_address() -> Optional[str]:
    """The swap proxy's ``host:port``, or ``None`` when egress is left direct."""
    return Settings().config.e2b_egress_proxy_address.strip() or None


async def egress_address(
    owner: EgressOwner, *, pinned_now: bool = False
) -> Optional[str]:
    """The proxy address *owner*'s box egresses through, or ``None`` for
    direct egress.  Without ``E2B_EGRESS_PROXY_PER_USER`` every box gets the
    address; with it, only a box whose user the flag is on for, and one
    with no user to judge by (a box reconnected by someone it was not made
    for, which gets nothing swapped in either way).  *pinned_now* is what
    the box has: a flag answer PostHog did not give leaves it so."""
    address = proxy_address()
    if address is None or not Settings().config.e2b_egress_proxy_per_user:
        return address
    if owner.user_id is None:
        return address
    # Imported here: the flag module reaches the data layer, which reaches
    # the blocks, which import this module.
    from backend.util.feature_flag import Flag, evaluate_feature_flag

    try:
        enabled, authoritative = await evaluate_feature_flag(
            Flag.E2B_EGRESS_PROXY, owner.user_id, default=False
        )
    except Exception:
        logger.warning("[E2B] Could not read the egress proxy flag", exc_info=True)
        enabled, authoritative = False, False
    if not authoritative:
        enabled = pinned_now
    return address if enabled else None


async def box_pinned(sandbox_id: str) -> bool:
    """Whether the box egresses through the proxy, as its last create or
    reconnect set it.  What its commands get follows this: placeholders when
    pinned, the real tokens when not.

    Read from the box's pin record, which a pause leaves alone, so another
    turn's pause of a shared box never makes a pinned box read as direct;
    the running binding only when the record is unknown.  When neither can
    be read, pinned, whenever a proxy is configured: a placeholder in a box
    that egresses directly fails at the provider, and a real token in a
    pinned box is the one thing the proxy exists to prevent."""
    state = await _pin_state(sandbox_id)
    if state is not None:
        # Read even with no address configured: a box the rollback could
        # not un-pin yet is still pinned, and its commands keep placeholders.
        return state
    if proxy_address() is None:
        return False
    try:
        return await _bound_username(sandbox_id) is not None
    except Exception:
        logger.warning("[E2B] Could not read the pin of %.12s", sandbox_id)
        return True


def secret_digest(secret: str) -> str:
    """What the record stores instead of the secret; the proxy compares to it."""
    return hashlib.sha256(secret.encode()).hexdigest()


class _Decide:
    """``create_sandbox``'s *egress* when the caller has not decided it."""


_DECIDE = _Decide()


async def create_sandbox(
    sandbox_cls: type[S],
    owner: EgressOwner,
    *,
    egress: "Optional[str] | _Decide" = _DECIDE,
    **kwargs: Any,
) -> S:
    """Create a box the way the caller asked, pinned to the proxy if its
    owner's box goes through one (``egress_address``).

    *sandbox_cls* is the SDK class the caller uses (``e2b.AsyncSandbox`` or
    ``e2b_code_interpreter``'s); every other keyword goes to its ``create``.
    *egress* is the address the caller already decided on, when what it
    puts in the box (placeholders, say) depends on it: the box is pinned to
    exactly that, so the two cannot disagree.
    The box is stamped with its deployment and account, and on the platform's
    key the create waits for a place under ``backend.util.sandbox_limits``,
    raising ``SandboxLimitError`` when there is none.
    """
    if "network" in kwargs:
        raise ValueError("A box's network is decided here, not by the caller")
    # e2b 2.56 stopped sending this when unset, leaving it to E2B's default;
    # keep asking for the internet access every box has had so far.
    kwargs.setdefault("allow_internet_access", True)
    kwargs["metadata"] = tagged(kwargs.get("metadata"), owner.user_id)
    address = await egress_address(owner) if isinstance(egress, _Decide) else egress
    if not _on_platform_key(owner, kwargs.get("api_key")):
        return await _create_pinned(sandbox_cls, owner, address, **kwargs)
    async with start_slot(
        kwargs.get("api_key"), kwargs["metadata"].get(USER_KEY)
    ) as slot:
        sandbox = await _create_pinned(sandbox_cls, owner, address, **kwargs)
        await slot.started(sandbox.sandbox_id)
    return sandbox


async def connect_sandbox(
    sandbox_cls: type[S],
    sandbox_id: str,
    owner: EgressOwner,
    *,
    apply_network: bool = True,
    resumes: bool = True,
    owner_at_pin: Optional[Callable[[EgressOwner], Awaitable[EgressOwner]]] = None,
    **kwargs: Any,
) -> S:
    """Reconnect to a box, re-pinning its egress under a fresh credential.

    *apply_network* is ``False`` for a connect that only pauses or kills the
    box: nothing will egress before it is gone, so there is nothing to pin,
    and it takes no place under the running-box limits.  *resumes* is
    ``False`` when the caller has just seen the box running; any other
    connect may wake it, so it waits for a place like a create does.
    """
    if not (
        apply_network and resumes and _on_platform_key(owner, kwargs.get("api_key"))
    ):
        return await _connect_pinned(
            sandbox_cls,
            sandbox_id,
            owner,
            apply_network=apply_network,
            owner_at_pin=owner_at_pin,
            **kwargs,
        )
    async with start_slot(
        kwargs.get("api_key"), owner.user_id, sandbox_id=sandbox_id
    ) as slot:
        sandbox = await _connect_pinned(
            sandbox_cls, sandbox_id, owner, owner_at_pin=owner_at_pin, **kwargs
        )
        await slot.started(sandbox_id)
    return sandbox


def _on_platform_key(owner: EgressOwner, api_key: Optional[str]) -> bool:
    """CoPilot boxes always run on the platform's key; a block's box only when
    it runs on the platform's E2B credential, not one the user brought."""
    return owner.kind != "block" or not api_key or api_key == Secrets().e2b_api_key


async def _create_pinned(
    sandbox_cls: type[S], owner: EgressOwner, address: Optional[str], **kwargs: Any
) -> S:
    """The credential is recorded before the box exists so that its very first
    connection already resolves at the proxy."""
    if address is None:
        sandbox = await sandbox_cls.create(**kwargs)
        try:
            limit_sandbox_responses(sandbox)
        except BaseException:
            # Its handle is about to be lost, as below: kill it, not leak it.
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(sandbox.kill(), timeout=_KILL_TIMEOUT_SECONDS)
            raise
        if proxy_address() is not None:
            # Switched off for this box's user: known direct, so its next
            # direct reconnect costs no call.
            await _record_pin(sandbox.sandbox_id, False)
        return sandbox
    credential = _mint()
    await _remember(credential, owner, sandbox_id=None)
    try:
        sandbox = await sandbox_cls.create(
            network=_network(address, credential), **kwargs
        )
    except BaseException:
        # No box will ever present this credential: do not leave it
        # resolving at the proxy for its TTL.
        with contextlib.suppress(BaseException):
            await _forget(credential.username)
        raise
    try:
        limit_sandbox_responses(sandbox)
        await _remember(credential, owner, sandbox_id=sandbox.sandbox_id)
        await _bind(sandbox.sandbox_id, credential.username, owner)
        # Inside the cleanup: a create cancelled during the install (a
        # caller's timeout) would otherwise leave the box running unowned.
        await trust_proxy_ca(sandbox, fresh=True)
    except BaseException:
        # The box is on the meter and its handle is about to be lost: kill
        # it rather than leak it, and take its credential with it.
        with contextlib.suppress(BaseException):
            await asyncio.wait_for(sandbox.kill(), timeout=_KILL_TIMEOUT_SECONDS)
        with contextlib.suppress(BaseException):
            await _forget(credential.username)
        raise
    logger.info(
        "[E2B] Created %.12s for %s pinned to the egress proxy",
        sandbox.sandbox_id,
        owner.label,
    )
    _audit_pin("created", sandbox.sandbox_id, owner)
    return sandbox


async def _connect_pinned(
    sandbox_cls: type[S],
    sandbox_id: str,
    owner: EgressOwner,
    *,
    apply_network: bool = True,
    owner_at_pin: Optional[Callable[[EgressOwner], Awaitable[EgressOwner]]] = None,
    **kwargs: Any,
) -> S:
    """The new credential is recorded before the update and the old one is
    forgotten after it, so a failed update leaves the box on a credential
    that still resolves.

    The rotation is serialized per box.  Several turns share an expert's box
    and may reconnect at once; the order two ``update_network`` calls land at
    E2B is not the order their awaits return, so without the lock the box
    could end up presenting a credential the other reconnect just forgot, and
    E2B's proxy option fails closed.
    """
    # The SDK types ``connect`` as the base class; it returns *sandbox_cls*.
    sandbox = limit_sandbox_responses(
        cast(S, await sandbox_cls.connect(sandbox_id, **kwargs))
    )
    if not apply_network:
        return sandbox
    if proxy_address() is None:
        await _unpin_after_rollback(sandbox, owner)
        return sandbox
    state = await _pin_state(sandbox_id)
    # Without PostHog's answer a box not known to be direct is kept pinned:
    # pinning always works, and un-pinning would hand it real tokens.
    address = await egress_address(owner, pinned_now=state is not False)
    if address is None:
        if state is False:
            return sandbox
        # Pinned, or not known to be direct: cleared, so a box left on the
        # proxy under a revoked credential never resumes without egress.
        if await _unpin(sandbox, owner):
            return sandbox
        # Could not be un-pinned: it stays pinned, under a fresh credential,
        # so it keeps an egress that works and its commands placeholders.
        address = proxy_address()
        assert address is not None
    async with _rotation_lock(sandbox_id):
        if owner_at_pin is not None:
            # Decided under the lock, so concurrent pins of one box apply in
            # the order they were decided: a later one sees every earlier one.
            owner = await owner_at_pin(owner)
        credential = _mint()
        await _remember(credential, owner, sandbox_id=sandbox_id)
        # Unknown until the pin is bound: a record still reading "direct"
        # after the route moved would stop a later un-pin.
        await (await get_redis_async()).delete(_PINNED_KEY_PREFIX + sandbox_id)
        try:
            await sandbox.update_network(_network_update(address, credential))
        except BaseException:
            # The box never got this credential: do not leave it resolving.
            with contextlib.suppress(BaseException):
                await _forget(credential.username)
            # ``connect`` has already resumed the box.  One that was pinned
            # before stays pinned, on its previous credential; one that never
            # was (it predates the proxy) is awake with direct egress and its
            # handle is about to be lost, so put it back to sleep.
            with contextlib.suppress(BaseException):
                if not await _bound_username(sandbox_id):
                    await asyncio.wait_for(
                        sandbox.pause(), timeout=_KILL_TIMEOUT_SECONDS
                    )
                else:
                    # Still pinned, on its previous credential: say so again.
                    await _record_pin(sandbox_id, True)
            raise
        await _bind(sandbox_id, credential.username, owner)
    logger.info(
        "[E2B] Reconnected %.12s for %s, egress re-pinned", sandbox_id, owner.label
    )
    _audit_pin("reconnected", sandbox_id, owner)
    # A box from before the proxy, or from before a rotation, gets the CA now.
    await trust_proxy_ca(sandbox, chat=owner.kind != "block")
    return sandbox


async def _unpin_after_rollback(sandbox: AsyncSandbox, owner: EgressOwner) -> None:
    """With no address configured, give a box pinned while one was its
    direct egress back.  Its network still names the proxy, which may be the
    reason for the rollback: left so, it would have no egress until killed,
    and an expert's box is never killed.  A box recorded or bound as pinned
    is un-pinned, and so is one with neither in a deployment that has pinned
    boxes before (its record may have lapsed while it was paused); un-pinned,
    it is recorded direct.  One known to be direct, or in a deployment that
    never had the proxy, costs no E2B call.  One E2B will not un-pin keeps
    its record and is tried again at its next reconnect."""
    sandbox_id = sandbox.sandbox_id
    state = await _pin_state(sandbox_id)
    if state is False:
        return
    if state is None:
        try:
            redis = await get_redis_async()
            if await _bound_username(sandbox_id) is None and not await redis.exists(
                _EVER_PINNED_KEY
            ):
                return
        except Exception:
            logger.warning("[E2B] Could not read the pin of %.12s", sandbox_id)
            return
    await _unpin(sandbox, owner)


async def _pin_state(sandbox_id: str) -> Optional[bool]:
    """What the box's network was last set to: True pinned, False direct,
    ``None`` when there is no record or it cannot be read."""
    try:
        raw = await (await get_redis_async()).get(_PINNED_KEY_PREFIX + sandbox_id)
    except Exception:
        logger.warning("[E2B] Could not read whether %.12s is pinned", sandbox_id)
        return None
    value = raw.decode() if isinstance(raw, bytes) else raw
    return {"1": True, "0": False}.get(value or "")


async def _record_pin(sandbox_id: str, pinned: bool) -> None:
    """Best effort: a record that is not written reads as unknown, which
    costs one E2B call at the box's next direct reconnect."""
    with contextlib.suppress(Exception):
        redis = await get_redis_async()
        await redis.set(
            _PINNED_KEY_PREFIX + sandbox_id, "1" if pinned else "0", ex=_PINNED_TTL
        )
        if pinned:
            await redis.set(_EVER_PINNED_KEY, "1")


async def _unpin(sandbox: AsyncSandbox, owner: EgressOwner) -> bool:
    """Give the box direct egress again, for a user the proxy was switched
    off for or after the proxy was rolled back, and forget its credential.
    False when that could not be done: the caller then pins the box afresh,
    which binds it again, if there is still a proxy to pin it to.

    The network goes first, then the binding ``box_pinned`` reads: until the
    binding goes, the box reads as pinned and its commands get placeholders,
    which can only fail, never real tokens in a box that may still be
    pinned."""
    sandbox_id = sandbox.sandbox_id
    async with _rotation_lock(sandbox_id):
        try:
            # Omitted fields are cleared: no proxy, no rules.
            await sandbox.update_network({})
            redis = await get_redis_async()
            username = await _bound_username(sandbox_id)
            await redis.delete(_BOX_KEY_PREFIX + sandbox_id)
            if username:
                await redis.delete(_CREDENTIAL_KEY_PREFIX + username)
        except Exception:
            logger.warning(
                "[E2B] Could not un-pin %.12s",
                sandbox_id,
                exc_info=True,
            )
            return False
        await _record_pin(sandbox_id, False)
    logger.info(
        "[E2B] Reconnected %.12s for %s, egress direct", sandbox_id, owner.label
    )
    _audit_pin("unpinned", sandbox_id, owner)
    return True


async def proxy_trust_envs(sandbox: AsyncSandbox) -> dict[str, str]:
    """Environment for a process in *sandbox* that does not read
    ``/etc/profile.d`` (a code interpreter's kernel) to trust the proxy's CA,
    as the box's create or reconnect installed it.  Empty for a box that is
    not pinned, or when that install did not reach the box."""
    if proxy_address() is None or not await box_pinned(sandbox.sandbox_id):
        return {}
    return await trusted_envs(sandbox.sandbox_id)


async def reattach_command(
    sandbox: AsyncSandbox, pid: int, **kwargs: Any
) -> AsyncCommandHandle:
    """Reattach to a process still running on a box the caller already holds.

    Not a box connect: it opens one more stream to the box's own process
    service, like ``commands.run`` does, on a box that ``create_sandbox`` or
    ``connect_sandbox`` has already pinned.  It creates nothing and changes no
    network: the box keeps the egress that create or connect pinned, and
    there is no credential to rotate.  Every other keyword goes to
    ``commands.connect``.
    """
    return await sandbox.commands.connect(pid, **kwargs)


def uses_platform_e2b_key(credentials: APIKeyCredentials) -> bool:
    """Whether a run's boxes are created on the operator's E2B key, and so
    must be paused when kept.  A credential with no key is one, because the
    SDK reads ``api_key or $E2B_API_KEY``; a blank one counts to fail safe."""
    return (
        is_system_credential(credentials.id)
        or not credentials.api_key.get_secret_value().strip()
    )


async def hold_sandbox(sandbox_id: str) -> None:
    """Count a block run on a box it keeps, before the run connects to it, so
    another run's ``release_sandbox`` leaves the box running under this one.
    Under the box's rotation lock, so it waits out a pause already decided."""
    async with contextlib.AsyncExitStack() as locked:
        await _lock_if_possible(locked, sandbox_id)
        try:
            redis = await get_redis_async()
            await redis.eval(
                _HOLD_SCRIPT, 1, _HOLDERS_KEY_PREFIX + sandbox_id, _HOLDERS_TTL
            )
        except Exception:
            # Uncounted, this run still pauses the box when it releases it.
            logger.warning(
                f"[E2B] Could not count a run on {sandbox_id:.12}", exc_info=True
            )


async def release_sandbox(
    sandbox_id: str, sandbox: Optional[AsyncSandbox], **opts: Any
) -> None:
    """Uncount a block run and pause the box unless another run still holds
    it, under the box's rotation lock.  Without a handle (the run's connect
    failed) the box is paused by id, with *opts* as the SDK's API options.  A
    count that cannot be read pauses the box too.  Never raises: a block
    awaits this in its ``finally``."""
    async with contextlib.AsyncExitStack() as locked:
        await _lock_if_possible(locked, sandbox_id)
        try:
            redis = await get_redis_async()
            remaining = int(
                await redis.eval(_RELEASE_SCRIPT, 1, _HOLDERS_KEY_PREFIX + sandbox_id)
            )
        except Exception:
            # A kept box must not stay running, even at the cost of pausing
            # one another run is still executing on.
            logger.warning(
                f"[E2B] Could not uncount a run on {sandbox_id:.12}, pausing it",
                exc_info=True,
            )
            remaining = 0
        if remaining > 0:
            logger.info(
                f"[E2B] {sandbox_id:.12} is still held by {remaining} run(s), "
                "leaving it running"
            )
            return
        # Awaited from a block's ``finally``: raising here would replace the
        # run's own result with this failure, and lose it.
        try:
            if sandbox is not None:
                await pause_sandbox(sandbox)
            else:
                with contextlib.suppress(Exception):
                    await asyncio.wait_for(
                        AsyncSandbox.pause(sandbox_id, **opts),
                        timeout=_KILL_TIMEOUT_SECONDS,
                    )
                await forget_sandbox(sandbox_id)
        except Exception:
            logger.exception(
                f"[E2B] Could not stop {sandbox_id:.12} after its last run"
            )


async def _lock_if_possible(stack: contextlib.AsyncExitStack, sandbox_id: str) -> None:
    """Hold the box's rotation lock until *stack* closes.  Without it the
    caller goes on unlocked: a count kept unlocked beats one dropped."""
    try:
        await stack.enter_async_context(_rotation_lock(sandbox_id))
    except Exception:
        logger.warning(
            f"[E2B] Could not lock {sandbox_id:.12}, going on unlocked",
            exc_info=True,
        )


async def pause_sandbox(sandbox: AsyncSandbox) -> None:
    """Pause a box and revoke its proxy credential; ``connect_sandbox`` resumes
    it under a fresh one.  A box that will not pause is killed instead, and one
    that is already gone is only revoked."""
    try:
        await asyncio.wait_for(sandbox.pause(), timeout=_KILL_TIMEOUT_SECONDS)
    except NotFoundException:
        pass
    except Exception:
        logger.warning(
            f"[E2B] Could not pause {sandbox.sandbox_id:.12}, killing it",
            exc_info=True,
        )
        await kill_sandbox(sandbox)
        return
    # Unlike a kill, the provider ceiling stays for the box's next re-pin.
    await forget_sandbox(sandbox.sandbox_id)


async def kill_sandbox(sandbox: AsyncSandbox) -> None:
    """Kill a box and revoke its proxy credential: the kill for any caller
    that holds the handle.  A kill that raises leaves the credential alone,
    since the box may still be running."""
    await sandbox.kill()
    await forget_sandbox(sandbox.sandbox_id)
    # Nothing will re-pin or un-pin a killed box; its ceiling and pin marker
    # would only wait out their TTL.
    with contextlib.suppress(Exception):
        redis = await get_redis_async()
        await redis.delete(_CEILING_KEY_PREFIX + sandbox.sandbox_id)
        await redis.delete(_PINNED_KEY_PREFIX + sandbox.sandbox_id)


async def forget_sandbox(sandbox_id: str) -> None:
    """Revoke a box's proxy credential and stop counting the box under the
    running-box limits: call when the box is paused or killed.

    Nothing will present it again (a resume mints a fresh one), and until its
    TTL it would keep naming this owner to the proxy.  Best effort: a failure
    here must not fail the pause or kill it follows.  The box's provider
    ceiling stays: the next re-pin of a paused box keeps it.
    """
    await stopped(sandbox_id)
    # Not skipped while no proxy is configured: a box pinned before the
    # address was removed still has a credential on record.
    try:
        redis = await get_redis_async()
        username = await _bound_username(sandbox_id)
        if username:
            await redis.delete(_CREDENTIAL_KEY_PREFIX + username)
        await redis.delete(_BOX_KEY_PREFIX + sandbox_id)
    except Exception:
        logger.warning(
            "[E2B] Could not revoke the proxy credential of %.12s",
            sandbox_id,
            exc_info=True,
        )


async def credential_record(username: str) -> Optional[dict[str, Any]]:
    """What the proxy sees for a username: owner, user, box, secret digest."""
    redis = await get_redis_async()
    raw = await redis.get(_CREDENTIAL_KEY_PREFIX + username)
    if not raw:
        return None
    return json.loads(raw.decode() if isinstance(raw, bytes) else raw)


async def recorded_providers(sandbox_id: str) -> Optional[tuple[str, ...]]:
    """The provider ceiling the box was last pinned with: what a re-pin that
    has no ceiling of its own to give keeps, so that it never widens one.

    Read from its own key, not the credential record, because a pause revokes
    the credential and the box's ceiling must survive that.  With the proxy on,
    every box is pinned when it is created, so a missing record has expired (a
    box paused longer than its TTL) or cannot be read: either way no provider,
    the safe side, until the next turn pins the box with its own.
    """
    try:
        redis = await get_redis_async()
        raw = await redis.get(_CEILING_KEY_PREFIX + sandbox_id)
    except Exception:
        logger.warning(
            "[E2B] Could not read the ceiling of %.12s; keeping none",
            sandbox_id,
            exc_info=True,
        )
        return ()
    if not raw:
        return ()
    providers = json.loads(raw.decode() if isinstance(raw, bytes) else raw)
    return None if providers is None else tuple(providers)


def _audit_pin(event: str, sandbox_id: str, owner: EgressOwner) -> None:
    """Record whose credentials a box's requests may be given from now on:
    the per-box half of the audit trail, the proxy's lines being the
    per-request half."""
    audit_logger.info(
        json.dumps(
            {
                "event": event,
                "sandbox_id": sandbox_id,
                "owner": owner.label,
                "user_id": owner.user_id,
                "swaps": owner.swaps,
                "providers": (
                    sorted(owner.providers) if owner.providers is not None else "all"
                ),
            },
            sort_keys=True,
        )
    )


def _mint() -> ProxyCredential:
    return ProxyCredential(
        username=f"box-{secrets.token_hex(8)}", secret=secrets.token_urlsafe(32)
    )


def _network(address: str, credential: ProxyCredential) -> SandboxNetworkOpts:
    return {"egress_proxy": _proxy(address, credential)}


def _network_update(address: str, credential: ProxyCredential) -> SandboxNetworkUpdate:
    # The update replaces the whole configuration: this is the complete set.
    return {"egress_proxy": _proxy(address, credential)}


def _proxy(address: str, credential: ProxyCredential) -> SandboxEgressProxyOpts:
    return {
        "address": address,
        "username": credential.username,
        "password": credential.secret,
    }


async def _remember(
    credential: ProxyCredential, owner: EgressOwner, *, sandbox_id: Optional[str]
) -> None:
    redis = await get_redis_async()
    record = {
        "owner": owner.label,
        "user_id": owner.user_id,
        "organization_id": credential_organization_id(),
        # Absent or false means the proxy swaps nothing for this box.
        "swaps": owner.swaps,
        # None: every provider.  Read by the backend, never by the box.
        "providers": list(owner.providers) if owner.providers is not None else None,
        "sandbox_id": sandbox_id,
        "teams_expert": owner.teams_expert,
        "secret_sha256": secret_digest(credential.secret),
    }
    await redis.set(
        _CREDENTIAL_KEY_PREFIX + credential.username,
        json.dumps(record),
        ex=_CREDENTIAL_TTL,
    )


async def _forget(username: str) -> None:
    redis = await get_redis_async()
    await redis.delete(_CREDENTIAL_KEY_PREFIX + username)


async def _bound_username(sandbox_id: str) -> Optional[str]:
    redis = await get_redis_async()
    raw = await redis.get(_BOX_KEY_PREFIX + sandbox_id)
    return raw.decode() if isinstance(raw, bytes) else raw


@contextlib.asynccontextmanager
async def _rotation_lock(sandbox_id: str):
    """One credential rotation per box at a time, across processes."""
    # Imported here: backend.executor's package import reaches back to the
    # blocks, which import this module.
    from backend.executor.cluster_lock import AsyncClusterLock

    lock = AsyncClusterLock(
        await get_redis_async(),
        _LOCK_KEY_PREFIX + sandbox_id,
        owner_id=secrets.token_hex(8),
        timeout=_ROTATION_LOCK_TTL,
    )
    deadline = asyncio.get_running_loop().time() + _ROTATION_LOCK_WAIT
    while await lock.try_acquire() != lock.owner_id:
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(
                f"Another reconnect is still re-pinning sandbox {sandbox_id[:12]}"
            )
        await asyncio.sleep(0.2)
    try:
        yield
    finally:
        await lock.release()


async def _bind(sandbox_id: str, username: str, owner: EgressOwner) -> None:
    """Make *username* the box's current credential and forget its previous
    one, and record the ceiling it was pinned with."""
    redis = await get_redis_async()
    key = _BOX_KEY_PREFIX + sandbox_id
    previous = await _bound_username(sandbox_id)
    await redis.set(key, username, ex=_CREDENTIAL_TTL)
    providers = list(owner.providers) if owner.providers is not None else None
    await redis.set(
        _CEILING_KEY_PREFIX + sandbox_id, json.dumps(providers), ex=_CREDENTIAL_TTL
    )
    await _record_pin(sandbox_id, True)
    if previous and previous != username:
        await redis.delete(_CREDENTIAL_KEY_PREFIX + previous)
