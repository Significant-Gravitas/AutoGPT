import asyncio
import contextlib
from collections.abc import Coroutine, Iterable
from typing import Any, TypeVar

T = TypeVar("T")


async def gather_bounded(
    aws: Iterable[Coroutine[Any, Any, T]], limit: int, return_exceptions: bool = False
) -> list[T | BaseException]:
    """`asyncio.gather` that awaits at most `limit` of `aws` at a time.

    A coroutine in `aws` starts only once it has a slot, so a timeout it
    applies to itself does not count the wait for one.
    """
    slots = asyncio.Semaphore(limit)

    async def bounded(aw: Coroutine[Any, Any, T]) -> T:
        # Closed if cancelled before its slot, so it isn't left never awaited.
        with contextlib.closing(aw):
            async with slots:
                return await aw

    return list(
        await asyncio.gather(
            *(bounded(aw) for aw in aws), return_exceptions=return_exceptions
        )
    )
