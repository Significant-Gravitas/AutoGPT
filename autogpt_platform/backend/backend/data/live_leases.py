"""Leases that keep a database transaction open across calls.

A lease is acquired in one call and released in a later one. In between, a
task in this process holds the lease's body open: the transaction, and the
locks and reads it took (`backend.data.tenancy`). `LiveLeases` keeps one kind
of lease by id. Every holder task of every kind, granted or still being
acquired, is in `holders`, so shutting down ends them all
(`release_all_holders`).
"""

import asyncio
import logging
from contextlib import AbstractAsyncContextManager
from typing import Any, Callable, TypeVar
from uuid import uuid4

logger = logging.getLogger(__name__)

T = TypeVar("T")

holders: dict[asyncio.Task[None], asyncio.Event] = {}


class LiveLeases:
    """The granted leases of one kind, by id: the event that releases each and
    the task holding its body open."""

    def __init__(self) -> None:
        self.held: dict[str, tuple[asyncio.Event, asyncio.Task[None]]] = {}

    async def acquire(
        self,
        body: Callable[[], AbstractAsyncContextManager[T]],
        *,
        timeout: float,
        task_name: str,
        log_name: str,
    ) -> tuple[str, T]:
        """Enter *body* in a task of its own and hold it open until the lease
        is released. Returns the lease's id and what *body* yields.

        Raises:
            TimeoutError: *body* wasn't entered within *timeout* seconds.
            Whatever entering *body* raised.
        """
        release = asyncio.Event()
        ready: asyncio.Future[T] = asyncio.get_running_loop().create_future()
        lease_id = str(uuid4())

        async def hold() -> None:
            try:
                async with body() as result:
                    if not ready.done():
                        ready.set_result(result)
                    await release.wait()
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
                self.held.pop(lease_id, None)

        task = _track(
            asyncio.create_task(hold(), name=f"{task_name}:{lease_id}"), release, ready
        )
        try:
            result = await asyncio.wait_for(asyncio.shield(ready), timeout=timeout)
        except BaseException:
            await _cancel_acquisition(task, release, ready)
            raise
        self.held[lease_id] = (release, task)
        return lease_id, result

    async def release(self, lease_id: str) -> bool:
        """Release *lease_id* and wait for its body to close; False when no
        such lease is held."""
        lease = self.held.get(lease_id)
        if lease is None:
            return False
        release, task = lease
        release.set()
        await task
        return True

    def is_active(self, lease_id: str) -> bool:
        lease = self.held.get(lease_id)
        return lease is not None and not lease[1].done()

    async def release_all(self) -> None:
        leases = list(self.held.values())
        for release, _ in leases:
            release.set()
        if leases:
            await asyncio.gather(*(task for _, task in leases), return_exceptions=True)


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
    task: asyncio.Task[None], release: asyncio.Event, ready: asyncio.Future[Any]
) -> None:
    release.set()
    if not ready.done():
        ready.cancel()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
