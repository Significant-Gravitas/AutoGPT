"""Leases that keep a database transaction open across calls.

A lease is acquired in one call and released in a later one. In between, a
task in this process holds the lease's body open: the transaction, and the
locks and reads it took (`backend.data.tenancy`). `LiveLeases` keeps one kind
of lease by id. Every holder task of every kind, granted or still being
acquired, is in `holders`, so shutting down ends them all
(`release_all_holders`).

The caller can name its lease (``lease_id``), so that a lease it gave up on
can't stay held:
- an acquire retried with the same name returns the same lease;
- a release for a name still being acquired ends that acquisition;
- a release that arrives before the acquire refuses it, remembered for
  `RELEASED_MEMORY_SECONDS`;
- a lease that isn't renewed (`LiveLeases.renew`, which `is_active` does)
  within its ``idle_seconds`` ends on its own.

A name can say which database manager holds the lease
(`backend.data.lease_holder`), and a call about one held elsewhere is refused.
A lease granted without being held (`backend.data.lease_mode`) is never in
here: renewing or releasing one is answered as granted, by any replica.
"""

import asyncio
import logging
from contextlib import AbstractAsyncContextManager, suppress
from contextvars import Context
from time import monotonic
from typing import Any, Callable, TypeVar
from uuid import uuid4

from backend.data.lease_holder import require_held_here, require_routable
from backend.data.lease_mode import is_unheld
from backend.util.exceptions import ConflictError

logger = logging.getLogger(__name__)

T = TypeVar("T")

RELEASED_MEMORY_SECONDS = 60.0

holders: dict[asyncio.Task[None], asyncio.Event] = {}
"""Every lease's holder task, of every kind, granted or still being acquired,
and the event that releases it: what shutting down ends."""


class LeaseReleased(ConflictError):
    """The named lease was released before it was granted: its caller gave
    up on it, so it isn't held. A conflict, not a failure: the database
    manager answers it with a 409 and logs no error, and callers don't retry
    it."""


class LiveLeases:
    """The granted leases of one kind, by id: the event that releases each and
    the task holding its body open.

    *task_context* makes the context each holder task starts in, a copy of
    the caller's by default: a holder can outlive the call that took its
    lease, so the tenancy leases start theirs without the request's tenancy
    state (`backend.data.tenancy.context_without_live_tenancy_scopes`)."""

    def __init__(self, task_context: Callable[[], Context] | None = None) -> None:
        self._task_context = task_context
        self.held: dict[str, tuple[asyncio.Event, asyncio.Task[None]]] = {}
        self._results: dict[str, Any] = {}
        self._pending: dict[str, tuple[asyncio.Event, asyncio.Future[Any]]] = {}
        self._renewed: dict[str, float] = {}
        self._released: dict[str, float] = {}

    async def acquire(
        self,
        body: Callable[[], AbstractAsyncContextManager[T]],
        *,
        timeout: float,
        task_name: str,
        log_name: str,
        lease_id: str | None = None,
        idle_seconds: float | None = None,
    ) -> tuple[str, T]:
        """Enter *body* in a task of its own and hold it open until the lease
        is released, or for *idle_seconds* after it was last renewed. Returns
        the lease's id (*lease_id* when the caller names it) and what *body*
        yields.

        Raises:
            LeaseReleased: *lease_id* was released before this acquire, or
                while it waited.
            TimeoutError: *body* wasn't entered within *timeout* seconds.
            Whatever entering *body* raised.
        """
        require_routable()
        if lease_id is None:
            lease_id = str(uuid4())
        else:
            require_held_here(lease_id)
            if self._was_released(lease_id):
                raise LeaseReleased(lease_id)
            if self.is_active(lease_id):
                return lease_id, self._results[lease_id]
            if (pending := self._pending.get(lease_id)) is not None:
                return lease_id, await asyncio.wait_for(
                    asyncio.shield(pending[1]), timeout=timeout
                )

        release = asyncio.Event()
        ready: asyncio.Future[T] = asyncio.get_running_loop().create_future()

        async def hold() -> None:
            try:
                async with body() as result:
                    if not ready.done():
                        ready.set_result(result)
                    await self._hold_until_released(lease_id, release, idle_seconds)
            except asyncio.CancelledError:
                if not ready.done():
                    ready.cancel()
                raise
            except BaseException as error:
                if not ready.done():
                    ready.set_exception(error)
                else:
                    logger.exception("%s %s failed", log_name, lease_id)
            finally:
                self._forget(lease_id)

        task = _track(
            asyncio.create_task(
                hold(),
                name=f"{task_name}:{lease_id}",
                context=self._task_context() if self._task_context else None,
            ),
            release,
            ready,
        )
        self._pending[lease_id] = (release, ready)
        try:
            result = await asyncio.wait_for(asyncio.shield(ready), timeout=timeout)
        except TimeoutError:
            # A retry joined to this acquisition times out with it, rather than
            # failing with a cancel the server would log as an error.
            timed_out = TimeoutError(f"{log_name} {lease_id} not granted in {timeout}s")
            await _cancel_acquisition(task, release, ready, timed_out)
            raise
        except BaseException:
            await _cancel_acquisition(task, release, ready)
            raise
        finally:
            self._pending.pop(lease_id, None)
        if task.done():
            # The holder already ended, as when its body failed the moment it
            # was granted: nothing is held, so nothing is recorded.
            return lease_id, result
        self.held[lease_id] = (release, task)
        self._results[lease_id] = result
        return lease_id, result

    async def release(self, lease_id: str, *, remember: bool = True) -> bool:
        """Release *lease_id* and wait for its body to close; False when no
        such lease is held, and True at once for one granted unheld. A lease
        still being acquired is ended instead, and
        its acquire raises LeaseReleased. Unless *remember* is False, the name
        is remembered, so a later acquire of it is refused."""
        if is_unheld(lease_id):
            return True
        require_held_here(lease_id)
        if remember:
            self._remember_released(lease_id)
        if (pending := self._pending.get(lease_id)) is not None:
            release, ready = pending
            release.set()
            if not ready.done():
                # An error, not a cancel: a cancel raised out of the database
                # manager's endpoint is logged as an error by the server.
                ready.set_exception(LeaseReleased(lease_id))
            return False
        lease = self.held.get(lease_id)
        if lease is None:
            return False
        release, task = lease
        release.set()
        await task
        return True

    def is_active(self, lease_id: str) -> bool:
        """Whether *lease_id* is held, or was granted unheld; asking renews
        it."""
        if is_unheld(lease_id):
            return True
        require_held_here(lease_id)
        lease = self.held.get(lease_id)
        active = lease is not None and not lease[1].done()
        if active:
            self.renew(lease_id)
        return active

    def renew(self, lease_id: str) -> None:
        if lease_id in self._renewed:
            self._renewed[lease_id] = monotonic()

    async def release_all(self) -> None:
        leases = list(self.held.values())
        for release, _ in leases:
            release.set()
        if leases:
            await asyncio.gather(*(task for _, task in leases), return_exceptions=True)

    async def _hold_until_released(
        self, lease_id: str, release: asyncio.Event, idle_seconds: float | None
    ) -> None:
        if idle_seconds is None:
            await release.wait()
            return
        self._renewed[lease_id] = monotonic()
        while not release.is_set():
            remaining = self._renewed[lease_id] + idle_seconds - monotonic()
            if remaining <= 0:
                logger.warning(
                    "Live lease %s ended: not renewed for %ss", lease_id, idle_seconds
                )
                return
            # Not asyncio.wait_for, which on Python 3.11 can drop a cancel.
            with suppress(TimeoutError):
                async with asyncio.timeout(remaining):
                    await release.wait()

    def _remember_released(self, lease_id: str) -> None:
        # Every release prunes, since kinds of lease nobody acquires by name
        # never call `_was_released`.
        now = monotonic()
        self._forget_released(now)
        # Moved to the end, so names stay in the order they expire.
        self._released.pop(lease_id, None)
        self._released[lease_id] = now + RELEASED_MEMORY_SECONDS

    def _was_released(self, lease_id: str) -> bool:
        now = monotonic()
        self._forget_released(now)
        until = self._released.get(lease_id)
        return until is not None and until > now

    def _forget_released(self, now: float) -> None:
        # Names are remembered in the order they expire, so pruning stops at
        # the first one still remembered.
        while self._released:
            name, until = next(iter(self._released.items()))
            if until > now:
                break
            del self._released[name]

    def _forget(self, lease_id: str) -> None:
        self.held.pop(lease_id, None)
        self._results.pop(lease_id, None)
        self._renewed.pop(lease_id, None)


async def release_all_holders() -> None:
    """End every lease's holder, granted or still being acquired, as at
    shutdown."""
    while holders:
        current = list(holders.items())
        for task, release in current:
            release.set()
            task.cancel()
        await asyncio.gather(*(task for task, _ in current), return_exceptions=True)
        await asyncio.sleep(0)


def _track(
    task: asyncio.Task[None], release: asyncio.Event, ready: asyncio.Future[Any]
) -> asyncio.Task[None]:
    holders[task] = release

    def finish(completed: asyncio.Task[None]) -> None:
        if completed.cancelled() and not ready.done():
            ready.cancel()
        holders.pop(completed, None)

    task.add_done_callback(finish)
    return task


async def _cancel_acquisition(
    task: asyncio.Task[None],
    release: asyncio.Event,
    ready: asyncio.Future[Any],
    error: Exception | None = None,
) -> None:
    """End an acquisition: whoever waits on *ready* gets *error*, or a cancel."""
    release.set()
    if not ready.done():
        if error is None:
            ready.cancel()
        else:
            ready.set_exception(error)
            # Read here, so an error nobody joined isn't logged as unretrieved.
            ready.exception()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
