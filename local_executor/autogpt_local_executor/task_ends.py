"""Ending a task of one's own without losing a stop of one's own.

`task.cancel()` and then `await task` under `except CancelledError` reads
as "wait until my task has gone". But a cancel of the *caller* that lands
during that wait is raised at the very same `await`, and the handler takes
it for the task's own: the caller goes on as if nobody had told it to stop.

That is how a daemon told to stop while its session was closing stayed:
the session cancelled its status ticker, waited for it so, swallowed the
stop, and the daemon connected again, or, paused, waited for a resume that
never came. `cancel_and_wait` waits without that."""

from __future__ import annotations

import asyncio
from typing import Any


async def cancel_and_wait(task: asyncio.Future[Any]) -> None:
    """Cancel `task` and wait until it has ended, whatever it ended with.

    A cancel of the caller meanwhile is the caller's, and is raised here:
    the task is then left to end by itself. What the task failed with, if
    it did, is its own and is not raised."""
    task.cancel()
    await asyncio.wait({task})
    if not task.cancelled():
        # Looked at, so that it isn't reported as a failure nobody read.
        task.exception()


__all__ = ["cancel_and_wait"]
