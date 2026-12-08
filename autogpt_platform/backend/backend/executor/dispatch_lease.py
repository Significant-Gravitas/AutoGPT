"""The lease a node's dispatch takes on its user's live access, handed on to the
node's run (`backend.executor.manager`).

The dispatch loop acquires the lease before it charges for the node, and the
node's run releases it once it has checked the user's access itself. A stop can
cancel the run before it begins, and a task cancelled before its first step
never runs any of its body, its `finally` included. So the lease is taken by
exactly one of two: the run, as its first statement (`DispatchLease.claim`), or
the end of the node's future (`DispatchLease.release_unclaimed`).
"""

import asyncio
import threading
from concurrent.futures import Future
from contextlib import suppress
from typing import Any

from backend.data.db_accessors import release_live_lease_in_background
from backend.util.clients import get_database_manager_async_client


class DispatchLease:
    """A node's dispatch lease, on its way from the dispatch loop to the
    node's run on *loop*."""

    def __init__(self, lease_id: str, loop: asyncio.AbstractEventLoop) -> None:
        self._lease_id: str | None = lease_id
        self._loop = loop
        self._lock = threading.Lock()

    def claim(self) -> str | None:
        """The lease's id, to the first caller only, who then releases it."""
        with self._lock:
            lease_id, self._lease_id = self._lease_id, None
        return lease_id

    def release_unclaimed(self, _node_run: Future[Any]) -> None:
        """The node's future ended: if its run never claimed the lease, it was
        stopped before it began, so release the lease on the run's loop, in a
        task of its own as the run's release would have been."""
        lease_id = self.claim()
        if lease_id is None:
            return
        # A loop that has shut down leaves the lease to end on its own.
        with suppress(RuntimeError):
            self._loop.call_soon_threadsafe(_release, lease_id)


def _release(lease_id: str) -> None:
    release_live_lease_in_background(
        get_database_manager_async_client().release_live_resource_lease, lease_id
    )
