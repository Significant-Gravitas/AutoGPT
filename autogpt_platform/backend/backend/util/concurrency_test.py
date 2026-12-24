import asyncio

import pytest

from backend.util.concurrency import gather_bounded


@pytest.mark.asyncio
async def test_a_coroutine_starts_only_once_it_has_a_slot():
    release = asyncio.Event()
    started: list[int] = []

    async def work(n: int) -> int:
        started.append(n)
        await release.wait()
        return n

    gathering = asyncio.create_task(gather_bounded([work(n) for n in range(5)], 2))
    try:
        for _ in range(10):
            await asyncio.sleep(0)

        assert started == [0, 1]
        release.set()
        assert await asyncio.wait_for(gathering, timeout=10) == [0, 1, 2, 3, 4]
        assert started == [0, 1, 2, 3, 4]
    finally:
        # A failed assertion above leaves the workers on the session loop.
        gathering.cancel()
        await asyncio.gather(gathering, return_exceptions=True)


@pytest.mark.asyncio
async def test_a_coroutine_cancelled_before_its_slot_is_closed_not_left_unawaited():
    """Python warns about a coroutine that is never awaited or closed."""
    started = asyncio.Event()

    async def hang() -> None:
        started.set()
        await asyncio.Event().wait()

    waiting = hang()
    gathering = asyncio.create_task(gather_bounded([hang(), waiting], 1))
    await asyncio.wait_for(started.wait(), timeout=10)
    gathering.cancel()
    await asyncio.gather(gathering, return_exceptions=True)

    assert waiting.cr_frame is None, "the coroutine was neither run nor closed"
