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
    again_after_s: float = STOP_AGAIN_S,
    on_every_python: bool = False,
) -> None:
    """Cancel *tasks* and wait until each has ended. Where cancels can be
    lost, or with *on_every_python*, a task still running *again_after_s*
    after its last cancellation is cancelled again, so *again_after_s* must
    outlast the cleanup a task does as it stops. What a task ended with is
    read here, so none is reported as never retrieved, and a task's own
    ``CancelledError`` never reaches the caller: a cancellation of the caller
    does. The task that calls this is never one it stops."""
    current = asyncio.current_task()
    stopping = [task for task in tasks if task is not current]
    pending = {task for task in stopping if not task.done()}
    again = again_after_s if CANCELS_CAN_BE_LOST or on_every_python else None
    while pending:
        for task in pending:
            task.cancel()
        _, pending = await asyncio.wait(pending, timeout=again)
    await asyncio.gather(*stopping, return_exceptions=True)
