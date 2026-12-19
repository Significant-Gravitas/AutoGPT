import asyncio
from collections.abc import Awaitable, Iterable
from typing import TypeVar

T = TypeVar("T")


async def gather_bounded(
    aws: Iterable[Awaitable[T]], limit: int, return_exceptions: bool = False
) -> list[T | BaseException]:
    """`asyncio.gather` that awaits at most `limit` of `aws` at a time.

    A coroutine in `aws` starts only once it has a slot, so a timeout it
    applies to itself does not count the wait for one.
    """
    slots = asyncio.Semaphore(limit)

    async def bounded(aw: Awaitable[T]) -> T:
        async with slots:
            return await aw

    return list(
        await asyncio.gather(
            *(bounded(aw) for aw in aws), return_exceptions=return_exceptions
        )
    )


async def finish_despite_cancellation(work: "asyncio.Future[T]") -> T:
    """Wait for shielded cleanup *work* however many times the caller is
    cancelled meanwhile; the caller re-raises its own cancellation after."""
    while True:
        try:
            return await asyncio.shield(work)
        except asyncio.CancelledError:
            if work.done():
                return work.result()
