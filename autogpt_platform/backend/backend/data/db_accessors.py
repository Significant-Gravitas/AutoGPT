import asyncio
import inspect
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import Context, ContextVar
from time import monotonic
from typing import Literal, TypeVar

import httpx
from pydantic import BaseModel, ConfigDict

from backend.data import db
from backend.data.acting_for import forget_acting_for
from backend.data.lease_holder import (
    WrongLeaseHolder,
    drop_pin,
    named_lease,
    pinned_holder,
    pinned_holder_sync,
)
from backend.data.lease_mode import is_unheld, leases_off, new_unheld_lease_id
from backend.data.tenancy import ResourceAccess, context_without_live_tenancy_scopes
from backend.util.dropped_cancel import raise_a_dropped_cancel
from backend.util.exceptions import NotFoundError
from backend.util.rpc_metrics import answering_attempt

logger = logging.getLogger(__name__)

LIVE_LEASE_IDLE_SECONDS = 10.0
"""How long the database manager keeps a named lease its holder stopped
renewing (`backend.data.live_leases`)."""

UNRENEWED_LIVE_LEASE_IDLE_SECONDS = 60.0
"""The same for a holder that can't renew, such as synchronous code: a resource
lease's own limit (`backend.data.tenancy.LIVE_RESOURCE_LEASE_TIMEOUT_SECONDS`)."""

HEARTBEAT_FAILURE_GRACE_SECONDS = LIVE_LEASE_IDLE_SECONDS / 2
"""How long after its last good check a lease's guard keeps going through
checks that fail rather than answer: well inside the idle window, so the
database manager still holds the lease, and its locks, all that time."""

ACCESS_CONFIRMATION_WINDOW_SECONDS = 10.0
"""How long work under an access guard, which holds no lease, goes on through
checks that fail rather than answer: access confirmed within this long, or the
work stops. An answer that access is gone stops it at once."""


class LiveResourceAccessRevoked(RuntimeError):
    pass


class LiveResourceAccessUnconfirmed(LiveResourceAccessRevoked):
    """A guard's check got no answer, as when the database manager is out of
    reach: no sign yet that the lease, or the access, is gone."""


T = TypeVar("T")

_releases_in_flight: set[asyncio.Task[bool]] = set()


class _LiveGuard(ABC):
    """Runs work while checks, one every `check_interval`, say it may go on.
    A check that says otherwise stops the work, and so does none answering
    for `unanswered_grace_seconds`."""

    check_interval: float
    unanswered_grace_seconds: float
    unanswered_reason: str
    _checked: str
    _heartbeat: asyncio.Task[None] | None = None

    @abstractmethod
    async def validate(self) -> None:
        """Raise unless the work may go on: `LiveResourceAccessUnconfirmed`
        when the check gets no answer, `LiveResourceAccessRevoked` when the
        answer is no."""

    def start_heartbeat(self) -> None:
        """Check from now until `stop_heartbeat`, whether or not anything runs
        under the guard. A lease's checks renew it in the database manager."""
        self._heartbeat = asyncio.create_task(self._check_until_lost())

    def on_loss(self, callback: Callable[[], object]) -> None:
        """Call *callback* once the heartbeat (`start_heartbeat`) finds the
        work may not go on, for a wait no step covers, such as handing a frame
        to a reader."""
        if self._heartbeat is None:
            raise RuntimeError(f"{self._checked} has no heartbeat")
        self._heartbeat.add_done_callback(
            lambda heartbeat: None if heartbeat.cancelled() else callback()
        )

    def raise_if_lost(self) -> None:
        """Raise what the heartbeat (`start_heartbeat`) found, if it has found
        the work may not go on: for work taken up between a step's end and
        the moment an `on_loss` callback could stop it."""
        heartbeat = self._heartbeat
        if heartbeat is not None and heartbeat.done() and not heartbeat.cancelled():
            if (lost := heartbeat.exception()) is not None:
                raise lost

    async def stop_heartbeat(self) -> None:
        heartbeat, self._heartbeat = self._heartbeat, None
        if heartbeat is None:
            return
        heartbeat.cancel()
        await asyncio.gather(heartbeat, return_exceptions=True)
        if not heartbeat.cancelled() and (lost := heartbeat.exception()):
            logger.warning(
                "Live %s was lost: %r", self._checked, lost.__cause__ or lost
            )

    async def run(
        self,
        action: Awaitable[T],
        *,
        context: Context | None = None,
        validated: bool = False,
    ) -> T:
        """*action*, checked before it starts and after it ends, and stopped
        once a check fails while it runs. *validated*: the caller has just
        made the check before, so the action starts at once.

        Only the checks while it runs ride out failures to answer
        (`unanswered_grace_seconds`); the one before and the one after are
        made once."""
        return await self._run(action, context, before=not validated, after=True)

    async def run_step(
        self, action: Awaitable[T], *, context: Context | None = None
    ) -> T:
        """One step of a stream the heartbeat watches (`start_heartbeat`),
        stopped once a check fails. A step makes no checks of its own, so a
        stream of many steps costs one check per `check_interval`."""
        return await self._run(action, context, before=False, after=False)

    async def _run(
        self,
        action: Awaitable[T],
        context: Context | None,
        *,
        before: bool,
        after: bool,
    ) -> T:
        start = asyncio.Event()
        action_started = False

        async def run_after_initial_validation() -> T:
            nonlocal action_started
            await start.wait()
            action_started = True
            return await action

        action_task = asyncio.create_task(
            run_after_initial_validation(),
            context=context,
        )
        loss_task = asyncio.create_task(self._wait_for_loss())
        try:
            if before:
                await self.validate()
            elif self._heartbeat is not None and self._heartbeat.done():
                # Lost between steps: stop before this one starts, not after.
                await self._heartbeat
            start.set()
            done, _ = await asyncio.wait(
                (action_task, loss_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if loss_task in done:
                action_task.cancel()
                await asyncio.gather(action_task, return_exceptions=True)
                await loss_task
            result = await action_task
            if after:
                await self.validate()
            return result
        finally:
            if not action_task.done():
                action_task.cancel()
            if not loss_task.done():
                loss_task.cancel()
            await asyncio.gather(action_task, loss_task, return_exceptions=True)
            if not action_started and inspect.iscoroutine(action):
                action.close()

    async def _wait_for_loss(self) -> None:
        if self._heartbeat is None:
            await self._check_until_lost()
        else:
            await asyncio.shield(self._heartbeat)

    async def _check_until_lost(self) -> None:
        """Ends when a check fails, or when it is cancelled, even by a cancel
        a check dropped (`raise_a_dropped_cancel`): whoever stops the checks
        waits for them to end. A check that gets no answer, or hangs, is
        tried again while the last good one was sent within
        `unanswered_grace_seconds`: for a lease, recently enough that the
        database manager still holds it and its locks."""
        confirmed = monotonic()
        while True:
            raise_a_dropped_cancel()
            await asyncio.sleep(self.check_interval)
            sent = monotonic()
            try:
                await self._check(confirmed + self.unanswered_grace_seconds - sent)
            except LiveResourceAccessUnconfirmed as unconfirmed:
                if monotonic() - confirmed >= self.unanswered_grace_seconds:
                    raise
                logger.warning(
                    "Live check of %s failed: %r", self._checked, unconfirmed.__cause__
                )
                continue
            # From when it was sent: the answer was true at some point after
            # that, however long it took to come back.
            confirmed = sent

    async def _check(self, within: float) -> None:
        """One check, given up on as unanswered after *within* seconds, so a
        hung one can't outlast the grace. Not asyncio.wait_for:
        on Python 3.11 it drops a cancel that lands as the check answers, and a
        heartbeat that outlives its cancel leaves stopping it waiting forever."""
        try:
            async with asyncio.timeout(max(within, 0.0)):
                await self.validate()
        except TimeoutError as exc:
            raise LiveResourceAccessUnconfirmed(self.unanswered_reason) from exc


class LiveResourceLeaseGuard(_LiveGuard):
    check_interval = 0.5
    unanswered_grace_seconds = HEARTBEAT_FAILURE_GRACE_SECONDS
    unanswered_reason = "workspace_lease_lost"

    def __init__(self, lease_db, lease_id: str) -> None:
        self._lease_db = lease_db
        self.lease_id = lease_id
        self._checked = f"lease {lease_id}"

    def __bool__(self) -> Literal[True]:
        return True

    async def validate(self) -> None:
        if is_unheld(self.lease_id):
            return
        try:
            active = await self._lease_db.is_live_resource_lease_active(self.lease_id)
        except Exception as exc:
            raise LiveResourceAccessUnconfirmed(self.unanswered_reason) from exc
        if not active:
            raise LiveResourceAccessRevoked("workspace_lease_lost")

    async def _run(
        self,
        action: Awaitable[T],
        context: Context | None,
        *,
        before: bool,
        after: bool,
    ) -> T:
        if not is_unheld(self.lease_id):
            return await super()._run(action, context, before=before, after=after)
        # Nothing is held, so there is nothing to check or to watch for. The
        # action still runs in a task of its own, as under a held lease, so
        # it runs the same way whether or not its lease is held. Either way
        # it shares the request transaction its caller holds, if any
        # (`backend.data.tenancy.live_request_transaction`).
        action_started = False

        async def run_action() -> T:
            nonlocal action_started
            action_started = True
            return await action

        try:
            return await asyncio.create_task(run_action(), context=context)
        finally:
            if not action_started and inspect.iscoroutine(action):
                action.close()

    async def _check_until_lost(self) -> None:
        if is_unheld(self.lease_id):
            # Nothing is held, so there is nothing to renew or to lose: this
            # waits until it is cancelled.
            await asyncio.Event().wait()
        else:
            await super()._check_until_lost()


class LiveResourceAccessGuard(_LiveGuard):
    """Recheck long-running work without reserving a database transaction.

    Mutations inside the work still acquire their own short resource leases.
    It isn't a `LiveResourceLeaseGuard`, so it is never registered for a
    nested lease to reuse: one taken inside its work is a real lease, with
    its own locks.
    """

    check_interval = 1.0
    unanswered_grace_seconds = ACCESS_CONFIRMATION_WINDOW_SECONDS
    unanswered_reason = "workspace_access_unavailable"

    def __init__(
        self,
        scope_db,
        user_id: str,
        organization_id: str | None,
        team_id: str | None,
        access: ResourceAccess,
    ) -> None:
        self._scope_db = scope_db
        self._scope = (user_id, organization_id, team_id, access)
        self._checked = f"access to {organization_id}/{team_id}"

    async def validate(self) -> None:
        try:
            allowed = await self._scope_db.has_live_resource_access(*self._scope)
        except Exception as exc:
            raise LiveResourceAccessUnconfirmed(self.unanswered_reason) from exc
        if not allowed:
            raise LiveResourceAccessRevoked("workspace_access_revoked")


class ChatSessionAccessGuard(LiveResourceAccessGuard):
    """Access to one chat: the reader's access to its workspace, and the chat
    still theirs, or one they are in, in that org and team. For a stream or
    read of a chat, checked without a lease."""

    def __init__(
        self,
        scope_db,
        session_id: str,
        user_id: str,
        organization_id: str | None,
        team_id: str | None,
        access: ResourceAccess,
        *,
        participants: bool,
    ) -> None:
        super().__init__(scope_db, user_id, organization_id, team_id, access)
        self._chat = (session_id, user_id, organization_id, team_id)
        self._participants = participants
        self._checked = f"access to chat {session_id}"

    async def validate(self) -> None:
        await super().validate()
        try:
            await require_exact_chat_session_scope(
                *self._chat, participants=self._participants
            )
        except LiveResourceAccessRevoked:
            raise
        except NotFoundError as exc:
            raise LiveResourceAccessRevoked("workspace_access_revoked") from exc
        except Exception as exc:
            raise LiveResourceAccessUnconfirmed(self.unanswered_reason) from exc


class PlatformLinkLost(LiveResourceAccessRevoked):
    """A chat platform link's check answered that the link is no longer its
    owner's (`PlatformLinkOwnerGuard`)."""


class PlatformLinkOwnerGuard(_LiveGuard):
    """Work done through a chat platform link for its owner, such as a
    delivery to the platform, while the link is still theirs: checked once a
    second (*is_owner*), and going on through checks that get no answer for
    `ACCESS_CONFIRMATION_WINDOW_SECONDS`, as an access guard does. It holds
    no lease, so an unlink waits for nothing; the work stops within a check
    of it."""

    check_interval = 1.0
    unanswered_grace_seconds = ACCESS_CONFIRMATION_WINDOW_SECONDS
    unanswered_reason = "platform_link_unconfirmed"

    def __init__(self, is_owner: Callable[[], Awaitable[bool]], link: str) -> None:
        self._is_owner = is_owner
        self._checked = f"platform link {link}"

    async def validate(self) -> None:
        try:
            owner = await self._is_owner()
        except Exception as exc:
            raise LiveResourceAccessUnconfirmed(self.unanswered_reason) from exc
        if not owner:
            raise PlatformLinkLost("platform_link_revoked")


class _ActiveLiveResourceLease(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    user_id: str
    organization_id: str | None
    team_id: str | None
    access: ResourceAccess
    guard: LiveResourceLeaseGuard


_active_live_resource_leases: ContextVar[tuple[_ActiveLiveResourceLease, ...]] = (
    ContextVar("active_live_resource_leases", default=())
)


def context_without_live_leases() -> Context:
    """This context for work that outlives what started it: without the
    leases, the barriers and the request's record held around it
    (`context_without_live_tenancy_scopes`), and without the scope its
    writes were made for (`backend.data.acting_for`), so the work names its
    own. Nor is it the resend of the call it was started in
    (`backend.data.keyed_writes.answering_a_resend`): its writes are first
    sends of their own."""
    context = context_without_live_tenancy_scopes()
    context.run(_active_live_resource_leases.set, ())
    context.run(forget_acting_for)
    context.run(answering_attempt.set, 1)
    return context


async def run_with_live_resource_lease_guard(
    guard: LiveResourceLeaseGuard,
    *,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    access: ResourceAccess,
    action: Awaitable[T],
) -> T:
    active = _ActiveLiveResourceLease(
        user_id=user_id,
        organization_id=organization_id,
        team_id=team_id,
        access=access,
        guard=guard,
    )
    token = _active_live_resource_leases.set(
        (*_active_live_resource_leases.get(), active)
    )
    try:
        return await guard.run(action)
    finally:
        _active_live_resource_leases.reset(token)


class AgentGraphAttachmentLeaseGuard:
    def __init__(self, lease_db, lease_id: str) -> None:
        self._lease_db = lease_db
        self.lease_id = lease_id

    async def validate(self) -> None:
        try:
            active = await self._lease_db.is_agent_graph_attachment_lease_active(
                self.lease_id
            )
        except Exception as exc:
            raise LiveResourceAccessRevoked("graph_attachment_lease_lost") from exc
        if not active:
            raise LiveResourceAccessRevoked("graph_attachment_lease_lost")

    async def _wait_for_loss(self) -> None:
        """Ends when a check fails, or when it is cancelled, even by a cancel
        a check dropped: `run` waits for it to end before its lease can be
        released."""
        while True:
            raise_a_dropped_cancel()
            await asyncio.sleep(0.1)
            await self.validate()

    async def run(self, action: Awaitable[T]) -> T:
        if is_unheld(self.lease_id):
            # Nothing is held, so there is nothing to lose while it runs.
            return await action
        start = asyncio.Event()
        action_started = False

        async def run_after_initial_validation() -> T:
            nonlocal action_started
            await start.wait()
            action_started = True
            return await action

        action_task = asyncio.create_task(run_after_initial_validation())
        loss_task = asyncio.create_task(self._wait_for_loss())
        try:
            await self.validate()
            start.set()
            done, _ = await asyncio.wait(
                (action_task, loss_task),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if loss_task in done:
                action_task.cancel()
                await asyncio.gather(action_task, return_exceptions=True)
                await loss_task
            result = await action_task
            await self.validate()
            return result
        finally:
            if not action_task.done():
                action_task.cancel()
            if not loss_task.done():
                loss_task.cancel()
            await asyncio.gather(action_task, loss_task, return_exceptions=True)
            if not action_started and inspect.iscoroutine(action):
                action.close()


class AlertConditionDeliveryLeaseGuard(AgentGraphAttachmentLeaseGuard):
    async def validate(self) -> None:
        try:
            active = await self._lease_db.is_alert_condition_delivery_lease_active(
                self.lease_id
            )
        except Exception as exc:
            raise LiveResourceAccessRevoked("alert_condition_lease_lost") from exc
        if not active:
            raise LiveResourceAccessRevoked("alert_condition_lease_lost")


class StoreListingVersionDeliveryLeaseGuard(AgentGraphAttachmentLeaseGuard):
    async def validate(self) -> None:
        try:
            active = (
                await self._lease_db.is_store_listing_version_delivery_lease_active(
                    self.lease_id
                )
            )
        except Exception as exc:
            raise LiveResourceAccessRevoked("store_listing_version_lease_lost") from exc
        if not active:
            raise LiveResourceAccessRevoked("store_listing_version_lease_lost")


async def require_exact_chat_session_scope(
    session_id: str,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    *,
    participants: bool = False,
) -> None:
    """Raise unless the chat is still *user_id*'s, in this org and team.

    ``participants`` also accepts anyone in a multiplayer chat, for the reads
    and turns they share; what stays its creator's leaves it off.
    """
    session = await chat_db().get_chat_session_metadata(session_id)
    if session is None or (session.organization_id, session.team_id) != (
        organization_id,
        team_id,
    ):
        raise LiveResourceAccessRevoked("workspace_access_revoked")
    if session.user_id == user_id:
        return
    if (
        participants
        and session.is_multiplayer
        and await chat_participants_db().is_chat_participant(session_id, user_id)
    ):
        return
    raise LiveResourceAccessRevoked("workspace_access_revoked")


@asynccontextmanager
async def live_resource_lease(
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    access: ResourceAccess,
) -> AsyncIterator[LiveResourceLeaseGuard | Literal[False]]:
    for active in reversed(_active_live_resource_leases.get()):
        if (
            active.user_id,
            active.organization_id,
            active.team_id,
            active.access,
        ) == (user_id, organization_id, team_id, access):
            await active.guard.validate()
            yield active.guard
            return

    lease_db = credit_db()
    lease_id = await acquire_named_live_resource_lease(
        lease_db,
        user_id,
        organization_id,
        team_id,
        access,
        idle_seconds=LIVE_LEASE_IDLE_SECONDS,
    )
    if lease_id is None:
        yield False
        return
    guard = LiveResourceLeaseGuard(lease_db, lease_id)
    active = _ActiveLiveResourceLease(
        user_id=user_id,
        organization_id=organization_id,
        team_id=team_id,
        access=access,
        guard=guard,
    )
    token = _active_live_resource_leases.set(
        (*_active_live_resource_leases.get(), active)
    )
    guard.start_heartbeat()
    try:
        yield guard
    finally:
        try:
            if not await end_live_lease(guard, lease_db.release_live_resource_lease):
                raise LiveResourceAccessRevoked("workspace_lease_lost")
        finally:
            _active_live_resource_leases.reset(token)


async def acquire_named_live_resource_lease(
    lease_db,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    access: ResourceAccess,
    *,
    idle_seconds: float = UNRENEWED_LIVE_LEASE_IDLE_SECONDS,
) -> str | None:
    """`acquire_live_resource_lease` under a name of this caller's
    (`acquire_named_lease`). A holder that renews the lease (a heartbeat, or a
    guard's checks) passes the short *idle_seconds*, `LIVE_LEASE_IDLE_SECONDS`."""
    return await acquire_named_lease(
        lease_db,
        lambda lease_id: lease_db.acquire_live_resource_lease(
            user_id,
            organization_id,
            team_id,
            access,
            lease_id=lease_id,
            idle_seconds=idle_seconds,
        ),
        lease_db.release_live_resource_lease,
    )


def acquire_named_live_resource_lease_sync(
    lease_db,
    user_id: str,
    organization_id: str | None,
    team_id: str | None,
    access: ResourceAccess,
) -> str | None:
    """`acquire_named_live_resource_lease` for synchronous code, which can't
    renew its lease, so it gets the unrenewed idle window."""
    return acquire_named_lease_sync(
        lease_db,
        lambda lease_id: lease_db.acquire_live_resource_lease(
            user_id,
            organization_id,
            team_id,
            access,
            lease_id=lease_id,
            idle_seconds=UNRENEWED_LIVE_LEASE_IDLE_SECONDS,
        ),
        lease_db.release_live_resource_lease,
    )


async def acquire_named_live_resource_scopes_lease(
    lease_db,
    user_id: str,
    scopes: list[tuple[str, str | None]],
    access: ResourceAccess,
    *,
    idle_seconds: float = UNRENEWED_LIVE_LEASE_IDLE_SECONDS,
) -> tuple[str, list[tuple[str, str | None]]]:
    """`acquire_live_resource_scopes_lease` under a name of this caller's, as
    `acquire_named_live_resource_lease` is."""
    return await acquire_named_lease(
        lease_db,
        lambda lease_id: lease_db.acquire_live_resource_scopes_lease(
            user_id, scopes, access, lease_id=lease_id, idle_seconds=idle_seconds
        ),
        lease_db.release_live_resource_lease,
    )


async def acquire_named_lease(
    lease_db,
    acquire: Callable[[str], Awaitable[T]],
    release: Callable[[str], Awaitable[bool]],
) -> T:
    """*acquire* under a name of this caller's, which names the database
    manager that will hold the lease, so every later call about it reaches
    that process (`backend.data.lease_holder`). If the acquire fails or is
    cancelled, the name is released in a task of its own, so a lease granted
    anyway doesn't stay held. A holder that can't be reached, or turns out to
    be another, is dropped, and the acquire is tried once more with a fresh
    one. With leases off the name says the lease isn't to be held
    (`backend.data.lease_mode`), and no holder is asked for."""
    if leases_off():
        return await _acquire_under_name(acquire, release, new_unheld_lease_id())
    holder = await pinned_holder(lease_db)
    try:
        return await _acquire_under_name(acquire, release, named_lease(holder))
    except (WrongLeaseHolder, httpx.TransportError):
        drop_pin(holder)
    return await _acquire_under_name(
        acquire, release, named_lease(await pinned_holder(lease_db))
    )


def acquire_named_lease_sync(
    lease_db,
    acquire: Callable[[str], T],
    release: Callable[[str], bool],
) -> T:
    """`acquire_named_lease` for synchronous code. If the acquire fails, the
    name is released before the error goes on."""
    if leases_off():
        return _acquire_under_name_sync(acquire, release, new_unheld_lease_id())
    holder = pinned_holder_sync(lease_db)
    try:
        return _acquire_under_name_sync(acquire, release, named_lease(holder))
    except (WrongLeaseHolder, httpx.TransportError):
        drop_pin(holder)
    return _acquire_under_name_sync(
        acquire, release, named_lease(pinned_holder_sync(lease_db))
    )


async def _acquire_under_name(
    acquire: Callable[[str], Awaitable[T]],
    release: Callable[[str], Awaitable[bool]],
    lease_id: str,
) -> T:
    try:
        return await acquire(lease_id)
    except BaseException:
        release_live_lease_in_background(release, lease_id)
        raise


def _acquire_under_name_sync(
    acquire: Callable[[str], T],
    release: Callable[[str], bool],
    lease_id: str,
) -> T:
    try:
        return acquire(lease_id)
    except BaseException:
        try:
            release_live_lease_sync(release, lease_id)
        except Exception as error:
            logger.warning("Releasing live lease %s failed: %s", lease_id, error)
        raise


async def release_live_lease(
    release: Callable[[str], Awaitable[bool]], lease_id: str
) -> bool:
    """*release* of *lease_id*, which a cancel of the caller doesn't stop:
    the caller stops waiting, and the release still runs to its end. A lease
    granted unheld (`backend.data.lease_mode`) has nothing to release, so it
    takes no call. Every release of a lease goes through here or
    `release_live_lease_sync`."""
    return await asyncio.shield(release_live_lease_in_background(release, lease_id))


def release_live_lease_sync(release: Callable[[str], bool], lease_id: str) -> bool:
    """`release_live_lease` for synchronous code."""
    return is_unheld(lease_id) or release(lease_id)


def release_live_lease_in_background(
    release: Callable[[str], Awaitable[bool]], lease_id: str
) -> asyncio.Task[bool]:
    """Release *lease_id* in a task of its own, kept until it ends: a cancel
    of the caller, asyncio's or an anyio scope's, doesn't stop it."""
    task = asyncio.create_task(_release_live_lease(release, lease_id))
    _releases_in_flight.add(task)
    task.add_done_callback(_release_settled)
    return task


async def _release_live_lease(
    release: Callable[[str], Awaitable[bool]], lease_id: str
) -> bool:
    if is_unheld(lease_id):
        return True
    return await release(lease_id)


def _release_settled(task: asyncio.Task[bool]) -> None:
    _releases_in_flight.discard(task)
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.warning("Releasing live lease failed: %s", error)


async def end_live_lease(
    guard: LiveResourceLeaseGuard, release: Callable[[str], Awaitable[bool]]
) -> bool:
    """Release *guard*'s lease and stop renewing it. The release starts first,
    in a task of its own, so a cancel here can't stop it."""
    releasing = release_live_lease_in_background(release, guard.lease_id)
    await guard.stop_heartbeat()
    return await asyncio.shield(releasing)


@asynccontextmanager
async def live_resource_scopes_lease(
    user_id: str,
    scopes: list[tuple[str, str | None]],
    access: ResourceAccess,
) -> AsyncIterator[list[tuple[str, str | None]]]:
    normalized = sorted(set(scopes), key=lambda scope: (scope[0], scope[1] or ""))
    if not normalized:
        yield []
        return

    lease_db = credit_db()
    lease_id, authorized = await acquire_named_live_resource_scopes_lease(
        lease_db, user_id, normalized, access, idle_seconds=LIVE_LEASE_IDLE_SECONDS
    )
    guard = LiveResourceLeaseGuard(lease_db, lease_id)
    active = tuple(
        _ActiveLiveResourceLease(
            user_id=user_id,
            organization_id=organization_id,
            team_id=team_id,
            access=access,
            guard=guard,
        )
        for organization_id, team_id in authorized
    )
    token = _active_live_resource_leases.set(
        (*_active_live_resource_leases.get(), *active)
    )
    guard.start_heartbeat()
    try:
        yield authorized
    finally:
        try:
            if not await end_live_lease(guard, lease_db.release_live_resource_lease):
                raise LiveResourceAccessRevoked("workspace_lease_lost")
        finally:
            _active_live_resource_leases.reset(token)


@asynccontextmanager
async def agent_graph_attachment_lease(
    graph_ids: list[str], *, organization_ids: list[str | None]
) -> AsyncIterator[AgentGraphAttachmentLeaseGuard]:
    """A lease on *graph_ids*' attachments, for work in *organization_ids*:
    the orgs that decide whether it is held (`backend.data.lease_policy`)."""
    lease_db = credit_db()
    lease_id = await acquire_named_lease(
        lease_db,
        lambda name: lease_db.acquire_agent_graph_attachment_lease(
            graph_ids, lease_id=name, organization_ids=organization_ids
        ),
        lease_db.release_agent_graph_attachment_lease,
    )
    guard = AgentGraphAttachmentLeaseGuard(lease_db, lease_id)
    try:
        yield guard
    finally:
        if not await release_live_lease(
            lease_db.release_agent_graph_attachment_lease, lease_id
        ):
            raise LiveResourceAccessRevoked("graph_attachment_lease_lost")


@asynccontextmanager
async def alert_condition_delivery_lease(
    condition_ids: list[str], *, organization_ids: list[str | None]
) -> AsyncIterator[AlertConditionDeliveryLeaseGuard]:
    """A lease on *condition_ids*, delivered in *organization_ids*: the orgs
    that decide whether it is held (`backend.data.lease_policy`)."""
    lease_db = credit_db()
    lease_id = await acquire_named_lease(
        lease_db,
        lambda name: lease_db.acquire_alert_condition_delivery_lease(
            condition_ids, lease_id=name, organization_ids=organization_ids
        ),
        lease_db.release_alert_condition_delivery_lease,
    )
    guard = AlertConditionDeliveryLeaseGuard(lease_db, lease_id)
    try:
        yield guard
    finally:
        if not await release_live_lease(
            lease_db.release_alert_condition_delivery_lease, lease_id
        ):
            raise LiveResourceAccessRevoked("alert_condition_lease_lost")


@asynccontextmanager
async def store_listing_version_delivery_lease(
    version_id: str, *, organization_ids: list[str | None]
) -> AsyncIterator[StoreListingVersionDeliveryLeaseGuard]:
    """A lease on the listing version *version_id*, its verdict delivered in
    *organization_ids*: the orgs that decide whether it is held
    (`backend.data.lease_policy`)."""
    lease_db = credit_db()
    lease_id = await acquire_named_lease(
        lease_db,
        lambda name: lease_db.acquire_store_listing_version_delivery_lease(
            version_id, lease_id=name, organization_ids=organization_ids
        ),
        lease_db.release_store_listing_version_delivery_lease,
    )
    guard = StoreListingVersionDeliveryLeaseGuard(lease_db, lease_id)
    try:
        yield guard
    finally:
        if not await release_live_lease(
            lease_db.release_store_listing_version_delivery_lease, lease_id
        ):
            raise LiveResourceAccessRevoked("store_listing_version_lease_lost")


def auth_session_db():
    if db.is_connected():
        from backend.data.auth import session as auth_session_store

        return auth_session_store
    from backend.util.clients import get_database_manager_async_client

    return get_database_manager_async_client()


def background_task_db():
    if db.is_connected():
        from backend.copilot import background_task_db as store

        return store
    from backend.util.clients import get_database_manager_async_client

    return get_database_manager_async_client()


def chat_db():
    if db.is_connected():
        from backend.copilot import db as _chat_db

        chat_db = _chat_db
    else:
        from backend.util.clients import get_database_manager_async_client

        chat_db = get_database_manager_async_client()

    return chat_db


def chat_participants_db():
    if db.is_connected():
        from backend.copilot import participants_db as _participants_db

        return _participants_db
    from backend.util.clients import get_database_manager_async_client

    return get_database_manager_async_client()


def experts_db():
    if db.is_connected():
        from backend.api.features.experts import experts_db as _experts_db

        experts_db = _experts_db
    else:
        from backend.util.clients import get_database_manager_async_client

        experts_db = get_database_manager_async_client()

    return experts_db


def expert_kickoff_db():
    if db.is_connected():
        from backend.api.features.experts import kickoff as _kickoff

        expert_kickoff_db = _kickoff
    else:
        from backend.util.clients import get_database_manager_async_client

        expert_kickoff_db = get_database_manager_async_client()

    return expert_kickoff_db


def expert_check_db():
    if db.is_connected():
        from backend.api.features.experts import experts_db as _expert_check_db

        expert_check_db = _expert_check_db
    else:
        from backend.util.clients import get_database_manager_async_client

        # One attempt: a database manager from before check_private_expert
        # answers at once that it has no such route, where the retrying
        # client would wait up to five minutes for its replacement. The
        # executor's expert check then reads the expert another way.
        expert_check_db = get_database_manager_async_client(should_retry=False)

    return expert_check_db


def feedback_prompts_db():
    if db.is_connected():
        from backend.data import feedback_prompts as _feedback_prompts_db

        feedback_prompts_db = _feedback_prompts_db
    else:
        from backend.util.clients import get_database_manager_async_client

        feedback_prompts_db = get_database_manager_async_client()

    return feedback_prompts_db


def spend_approval_db():
    if db.is_connected():
        from backend.api.features.experts import spend_approval as _spend_approval

        spend_approval_db = _spend_approval
    else:
        from backend.util.clients import get_database_manager_async_client

        spend_approval_db = get_database_manager_async_client()

    return spend_approval_db


def graph_db():
    if db.is_connected():
        from backend.data import graph as _graph_db

        graph_db = _graph_db
    else:
        from backend.util.clients import get_database_manager_async_client

        graph_db = get_database_manager_async_client()

    return graph_db


def library_db():
    if db.is_connected():
        from backend.api.features.library import db as _library_db

        library_db = _library_db
    else:
        from backend.util.clients import get_database_manager_async_client

        library_db = get_database_manager_async_client()

    return library_db


def store_db():
    if db.is_connected():
        from backend.api.features.store import db as _store_db

        store_db = _store_db
    else:
        from backend.util.clients import get_database_manager_async_client

        store_db = get_database_manager_async_client()

    return store_db


def triggers_db():
    if db.is_connected():
        from backend.api.features.library import triggers as _triggers_db

        triggers_db = _triggers_db
    else:
        from backend.util.clients import get_database_manager_async_client

        triggers_db = get_database_manager_async_client()

    return triggers_db


def search():
    if db.is_connected():
        from backend.api.features.search import hybrid_search as _search

        search = _search
    else:
        from backend.util.clients import get_database_manager_async_client

        search = get_database_manager_async_client()

    return search


def embeddings_db():
    if db.is_connected():
        from backend.api.features.search import embeddings as _embeddings_db

        embeddings_db = _embeddings_db
    else:
        from backend.util.clients import get_database_manager_async_client

        embeddings_db = get_database_manager_async_client()

    return embeddings_db


def execution_db():
    if db.is_connected():
        from backend.data import execution as _execution_db

        execution_db = _execution_db
    else:
        from backend.util.clients import get_database_manager_async_client

        execution_db = get_database_manager_async_client()

    return execution_db


def user_db():
    if db.is_connected():
        from backend.data import user as _user_db

        user_db = _user_db
    else:
        from backend.util.clients import get_database_manager_async_client

        user_db = get_database_manager_async_client()

    return user_db


def memory_schedule_db():
    if db.is_connected():
        from backend.data import memory_schedule as _memory_schedule_db

        memory_schedule_db = _memory_schedule_db
    else:
        from backend.util.clients import get_database_manager_async_client

        memory_schedule_db = get_database_manager_async_client()

    return memory_schedule_db


def understanding_db():
    if db.is_connected():
        from backend.data import understanding as _understanding_db

        understanding_db = _understanding_db
    else:
        from backend.util.clients import get_database_manager_async_client

        understanding_db = get_database_manager_async_client()

    return understanding_db


def workspace_db():
    if db.is_connected():
        from backend.data import workspace as _workspace_db

        workspace_db = _workspace_db
    else:
        from backend.util.clients import get_database_manager_async_client

        workspace_db = get_database_manager_async_client()

    return workspace_db


def workspace_folder_db():
    if db.is_connected():
        from backend.data import workspace_folder as _workspace_folder_db

        workspace_folder_db = _workspace_folder_db
    else:
        from backend.util.clients import get_database_manager_async_client

        workspace_folder_db = get_database_manager_async_client()

    return workspace_folder_db


def skill_db():
    """Marketplace skill listings: active versions and packages, read by the
    copy reconcile in copilot.tools.skills."""
    if db.is_connected():
        from backend.api.features.store import skill_db as _skill_db

        return _skill_db
    from backend.util.clients import get_database_manager_async_client

    return get_database_manager_async_client()


def workspace_skill_db():
    if db.is_connected():
        from backend.data import workspace_skill

        return workspace_skill
    from backend.util.clients import get_database_manager_async_client

    return get_database_manager_async_client()


def review_db():
    if db.is_connected():
        from backend.data import human_review as _review_db

        review_db = _review_db
    else:
        from backend.util.clients import get_database_manager_async_client

        review_db = get_database_manager_async_client()

    return review_db


def org_access_db():
    if db.is_connected():
        from backend.data import org_access as _org_access_db

        org_access_db = _org_access_db
    else:
        from backend.util.clients import get_database_manager_async_client

        org_access_db = get_database_manager_async_client()

    return org_access_db


def shared_credential_access_db():
    if db.is_connected():
        from backend.data import shared_credential_access as _shared_access_db

        shared_access_db = _shared_access_db
    else:
        from backend.util.clients import get_database_manager_async_client

        shared_access_db = get_database_manager_async_client()

    return shared_access_db


def org_plan_db():
    if db.is_connected():
        from backend.data import org_plan as _org_plan_db

        org_plan_db = _org_plan_db
    else:
        from backend.util.clients import get_database_manager_async_client

        org_plan_db = get_database_manager_async_client()

    return org_plan_db


def auth_ip_events_db():
    if db.is_connected():
        from backend.data import auth_ip_events as _auth_ip_events_db

        auth_ip_events_db = _auth_ip_events_db
    else:
        from backend.util.clients import get_database_manager_async_client

        auth_ip_events_db = get_database_manager_async_client()

    return auth_ip_events_db


def credit_db():
    if db.is_connected():
        from backend.data import db_manager as _credit_db

        credit_db = _credit_db
    else:
        from backend.util.clients import get_database_manager_async_client

        credit_db = get_database_manager_async_client()

    return credit_db


def platform_cost_db():
    if db.is_connected():
        from backend.data import platform_cost as _platform_cost_db

        platform_cost_db = _platform_cost_db
    else:
        from backend.util.clients import get_database_manager_async_client

        platform_cost_db = get_database_manager_async_client()

    return platform_cost_db


def activity_event_db():
    if db.is_connected():
        from backend.data import activity_event as _activity_event_db

        activity_event_db = _activity_event_db
    else:
        from backend.util.clients import get_database_manager_async_client

        activity_event_db = get_database_manager_async_client()

    return activity_event_db


def orgs_db():
    if db.is_connected():
        from backend.api.features.orgs import db as _orgs_db

        orgs_db = _orgs_db
    else:
        from backend.util.clients import get_database_manager_async_client

        orgs_db = get_database_manager_async_client()

    return orgs_db


def platform_linking_db():
    if db.is_connected():
        from backend.platform_linking import db as _platform_linking_db

        platform_linking_db = _platform_linking_db
    else:
        from backend.util.clients import get_database_manager_async_client

        platform_linking_db = get_database_manager_async_client()

    return platform_linking_db


def bot_analytics_db():
    if db.is_connected():
        from backend.data import bot_analytics as _bot_analytics_db

        bot_analytics_db = _bot_analytics_db
    else:
        from backend.util.clients import get_database_manager_async_client

        bot_analytics_db = get_database_manager_async_client()

    return bot_analytics_db


def skill_learning_db():
    if db.is_connected():
        from backend.data import skill_learning as _skill_learning_db

        skill_learning_db = _skill_learning_db
    else:
        from backend.util.clients import get_database_manager_async_client

        skill_learning_db = get_database_manager_async_client()

    return skill_learning_db


def skill_reviews_db():
    if db.is_connected():
        from backend.data import skill_reviews as _skill_reviews_db

        skill_reviews_db = _skill_reviews_db
    else:
        from backend.util.clients import get_database_manager_async_client

        skill_reviews_db = get_database_manager_async_client()

    return skill_reviews_db


def skill_publication_db():
    if db.is_connected():
        from backend.data import skill_publication as _skill_publication_db

        skill_publication_db = _skill_publication_db
    else:
        from backend.util.clients import get_database_manager_async_client

        skill_publication_db = get_database_manager_async_client()

    return skill_publication_db


def skill_use_db():
    if db.is_connected():
        from backend.data import skill_use as _skill_use_db

        skill_use_db = _skill_use_db
    else:
        from backend.util.clients import get_database_manager_async_client

        skill_use_db = get_database_manager_async_client()

    return skill_use_db


def skill_deletion_db():
    if db.is_connected():
        from backend.data import skill_deletion as _skill_deletion_db

        skill_deletion_db = _skill_deletion_db
    else:
        from backend.util.clients import get_database_manager_async_client

        skill_deletion_db = get_database_manager_async_client()

    return skill_deletion_db


def skill_versions_db():
    if db.is_connected():
        from backend.data import skill_versions as _skill_versions_db

        skill_versions_db = _skill_versions_db
    else:
        from backend.util.clients import get_database_manager_async_client

        skill_versions_db = get_database_manager_async_client()

    return skill_versions_db


def bot_installs_db():
    if db.is_connected():
        from backend.data import bot_installs as _bot_installs_db

        bot_installs_db = _bot_installs_db
    else:
        from backend.util.clients import get_database_manager_async_client

        bot_installs_db = get_database_manager_async_client()

    return bot_installs_db


def dream_db():
    if db.is_connected():
        from backend.data import dream_pass as _dream_db

        dream_db = _dream_db
    else:
        from backend.util.clients import get_database_manager_async_client

        # The dream record is written under a short deadline that already
        # covers retrying (copilot/dream/store.py); a retrying client would
        # only keep going on a request the deadline has given up on.
        dream_db = get_database_manager_async_client(should_retry=False)

    return dream_db


def pro_activation_db():
    if db.is_connected():
        from backend.data import pro_activation

        return pro_activation
    from backend.util.clients import get_database_manager_async_client

    return get_database_manager_async_client()


def posthog_lifecycle_db():
    if db.is_connected():
        from backend.data import posthog_lifecycle_sync as _posthog_lifecycle_db

        posthog_lifecycle_db = _posthog_lifecycle_db
    else:
        from backend.util.clients import get_database_manager_async_client

        # Best-effort and asked for after the work is queued: fail fast.
        posthog_lifecycle_db = get_database_manager_async_client(should_retry=False)

    return posthog_lifecycle_db


def memory_db():
    if db.is_connected():
        from backend.data import memory_scope

        return memory_scope
    from backend.util.clients import get_database_manager_async_client

    return get_database_manager_async_client()


def scheduled_chats_db():
    if db.is_connected():
        from backend.copilot.scheduled_chats import forget as _scheduled_chats_db

        scheduled_chats_db = _scheduled_chats_db
    else:
        from backend.util.clients import get_database_manager_async_client

        scheduled_chats_db = get_database_manager_async_client()

    return scheduled_chats_db
