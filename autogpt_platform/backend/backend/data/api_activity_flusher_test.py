"""The API-activity flusher ends once it has nothing left to write, so a sleep
that returns at once costs it a pass or two, never a frozen event loop."""

import asyncio
from unittest.mock import AsyncMock

from backend.data import api_activity

KEY = "api_requests:internal:2026-11-28"
# A flusher still going after this many passes would never have stopped.
MAX_PASSES = 20


async def test_the_flusher_writes_what_it_holds_and_ends_when_idle(mocker):
    passes = 0

    async def instant_sleep(_seconds: float) -> None:
        nonlocal passes
        passes += 1
        if passes > MAX_PASSES:
            raise AssertionError("the flusher kept going with nothing to write")

    # The module's own name: a new patch of the shared one is refused by
    # architecture_test, and it is what froze the loop.
    mocker.patch.object(api_activity, "sleep", AsyncMock(side_effect=instant_sleep))
    write = mocker.patch.object(api_activity, "_write", AsyncMock())
    tally = api_activity._Tally()

    tally.add(KEY, "user-1")
    tally.add(KEY, "user-1")
    first = tally._flusher
    assert first is not None
    await asyncio.wait_for(first, timeout=10)

    write.assert_awaited_once_with({(KEY, "user-1"): 2})
    assert passes == 2
    tally.add(KEY, "user-2")
    second = tally._flusher
    assert second is not None and second is not first
    await asyncio.wait_for(second, timeout=10)
    assert write.await_args_list[-1].args == ({(KEY, "user-2"): 1},)
