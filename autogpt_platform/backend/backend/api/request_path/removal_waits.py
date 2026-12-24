"""Whether a member's removal waits for a write of theirs under way
(`v2_delete_removal_test.py`, `workspace_rename_removal_test.py`): the test
holds the write part way through, starts the removal, and reads from Postgres
whether it asks for a lock the write has."""

import asyncio
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any

import httpx

from backend.api.request_path.conftest import waiting_on
from backend.util.testing import cancel_left_running

# Far above anything here takes, so a wrong answer fails rather than hangs.
WAIT = 20
# How long the removal has to finish or to ask for the lock. Apart from `WAIT`
# so a test of that timeout shortens nothing else.
REMOVAL_WAIT = 20


class Hold:
    """Holds a call part way through, until the test lets it go."""

    def __init__(self) -> None:
        self.reached = asyncio.Event()
        self._release = asyncio.Event()

    def before(self, call: Callable[..., Awaitable[Any]]) -> Callable[..., Any]:
        """*call*, held just before it runs."""

        async def held(*args: Any, **kwargs: Any) -> Any:
            self.reached.set()
            await self._release.wait()
            return await call(*args, **kwargs)

        return held

    def release(self) -> None:
        self._release.set()


async def removal_during(
    request: Coroutine[Any, Any, httpx.Response],
    hold: Hold,
    remove: Callable[[], Coroutine[Any, Any, None]],
    lock: str,
) -> tuple[bool, httpx.Response]:
    """Start *remove* once *hold* holds *request*: whether it waited for
    *lock*, and the request's response. The request is let go, and both are
    over, however this ends."""
    requesting = asyncio.create_task(request)
    tasks: list[asyncio.Task[Any]] = [requesting]
    try:
        await _until_held(requesting, hold)
        removing = asyncio.create_task(remove())
        tasks.append(removing)
        waited = await _waits_for(removing, lock)
    finally:
        hold.release()
        try:
            await asyncio.wait(tasks, timeout=WAIT)
        finally:
            await cancel_left_running(*tasks)
    # Raises what the removal did; a task cancelled above fails here too.
    removing.result()
    return waited, requesting.result()


async def _until_held(request: asyncio.Task[httpx.Response], hold: Hold) -> None:
    reached = asyncio.create_task(hold.reached.wait())
    try:
        await asyncio.wait(
            {request, reached}, timeout=WAIT, return_when=asyncio.FIRST_COMPLETED
        )
    finally:
        await cancel_left_running(reached)
    if hold.reached.is_set():
        return
    if request.done():
        raise AssertionError(f"Never reached what is held: {request.result().text}")
    raise TimeoutError(f"The request didn't reach what is held in {WAIT} s")


async def _waits_for(removal: asyncio.Task[None], lock: str) -> bool:
    """Whether *removal* waits for *lock*: Postgres shows it asked for and not
    granted. Had it gone through, it is done first. Neither within
    `REMOVAL_WAIT` says nothing about it, so that fails."""
    blocked = asyncio.create_task(waiting_on([lock]))
    try:
        done, _ = await asyncio.wait(
            {removal, blocked},
            timeout=REMOVAL_WAIT,
            return_when=asyncio.FIRST_COMPLETED,
        )
    finally:
        await cancel_left_running(blocked)
    if not done:
        raise TimeoutError(
            f"The removal neither finished nor waited for {lock} in {REMOVAL_WAIT} s"
        )
    if removal in done:
        return False
    # A lookup that failed is done too: this raises its error.
    blocked.result()
    return True
