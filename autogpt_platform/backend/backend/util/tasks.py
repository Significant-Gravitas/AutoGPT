"""Stopping tasks so that each one has ended when the stop returns.

On Python 3.11, ``asyncio.wait_for`` runs its operation in a task of its own,
and a task cancelled as that operation finishes gets the result back and
carries on: the cancellation is lost. Redis's client sends every command
through ``wait_for``, so any task that awaits Redis can lose one, and a task
cancelled once and then awaited with no limit can be awaited forever.
:func:`stop_tasks` cancels again there until the task has ended.
"""

import asyncio
import sys
from collections.abc import Iterable

# CPython 3.12 rebuilt wait_for on asyncio.timeout (gh-96764, which closed
# gh-86296), so from 3.12 a cancellation is never lost and one is enough.
CANCELS_CAN_BE_LOST = sys.version_info < (3, 12)

# Where cancels can be lost, a task still running this long after it was
# cancelled has lost the cancellation, and is cancelled again.
STOP_AGAIN_S = 1.0


async def stop_tasks(
    tasks: Iterable[asyncio.Task],
    *,
    again_after_s: float | None = None,
    on_every_python: bool = False,
) -> None:
    """Cancel *tasks* and wait until each has ended. Where cancels can be
    lost, or with *on_every_python*, a task still running *again_after_s*
    (default :data:`STOP_AGAIN_S`) after its last cancellation is cancelled
    again, so *again_after_s* must outlast the cleanup a task does as it
    stops. What a task ended with is read here, so none is reported as never
    retrieved, and a task's own ``CancelledError`` never reaches the caller.
    A cancellation of the caller does, at once; the tasks still running then
    go on being cancelled in the background. The task that calls this is
    never one it stops."""
    current = asyncio.current_task()
    stopping = [task for task in tasks if task is not current]
    again = None
    if CANCELS_CAN_BE_LOST or on_every_python:
        again = STOP_AGAIN_S if again_after_s is None else again_after_s
    pending = {task for task in stopping if not task.done()}
    for task in pending:
        task.cancel()
    try:
        await _cancel_again_until_done(pending, again)
    except asyncio.CancelledError:
        for task in stopping:
            task.add_done_callback(_retrieve_outcome)
        unfinished = {task for task in pending if not task.done()}
        if again is not None and unfinished:
            reaper = asyncio.create_task(_cancel_again_until_done(unfinished, again))
            _reapers.add(reaper)
            reaper.add_done_callback(_reapers.discard)
        raise
    await asyncio.gather(*stopping, return_exceptions=True)


# Strong references to the background re-cancels, which the loop holds weakly.
_reapers: set[asyncio.Task] = set()


async def _cancel_again_until_done(
    pending: set[asyncio.Task], again: float | None
) -> None:
    # Waits before each cancel: every task here was cancelled already, and one
    # still in its cleanup gets the whole interval, in the background too.
    while pending:
        _, pending = await asyncio.wait(pending, timeout=again)
        for task in pending:
            task.cancel()


def _retrieve_outcome(task: asyncio.Task) -> None:
    if not task.cancelled():
        task.exception()
