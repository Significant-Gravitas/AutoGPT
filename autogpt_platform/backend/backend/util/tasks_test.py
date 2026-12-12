import asyncio
import contextlib
import sys
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

import pytest

from backend.util import tasks
from backend.util.tasks import stop_tasks

T = TypeVar("T")


async def test_a_task_still_running_after_its_cancel_is_cancelled_again_only_on_3_11():
    """On 3.11 a task can lose its cancel inside a library and carry on, so it
    is cancelled again; from 3.12 none is lost, and a task's cleanup after
    its cancel runs to its end."""
    cancels = 0
    cleaned_up = False

    async def slow_to_stop() -> None:
        nonlocal cancels, cleaned_up
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancels += 1
        try:
            await asyncio.sleep(0.2)
            cleaned_up = True
        except asyncio.CancelledError:
            cancels += 1
            raise

    task = asyncio.create_task(slow_to_stop())
    await asyncio.sleep(0)

    async with asyncio.timeout(5):
        await stop_tasks([task], again_after_s=0.01)

    if sys.version_info < (3, 12):
        assert (cancels, cleaned_up, task.cancelled()) == (2, False, True)
    else:
        assert (cancels, cleaned_up, task.cancelled()) == (1, True, False)


async def test_stopping_on_every_python_ends_a_task_that_lost_its_cancellation():
    lost = []

    async def loses_its_first_cancellation() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            lost.append(True)
        await asyncio.Event().wait()

    task = asyncio.create_task(loses_its_first_cancellation())
    await asyncio.sleep(0)

    async with asyncio.timeout(5):
        await stop_tasks([task], again_after_s=0.01, on_every_python=True)

    assert lost == [True]
    assert task.cancelled()


async def test_a_cancelled_teardown_raises_the_handlers_own_cancellation() -> None:
    """Starlette's TestClient cancels the handler as soon as it closes, often
    while the handler is still stopping its relay and token-watch tasks. anyio
    absorbs only its own CancelledError. gather would raise a child's instead:
    the last-listed task's, here one that finished, cancelled without a
    message, while the other was still stopping. That escaped the scope and
    failed the test at teardown."""
    release = asyncio.Event()

    async def slow_to_stop() -> None:
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            await release.wait()
            raise

    slow = asyncio.create_task(slow_to_stop())
    quick = asyncio.create_task(asyncio.sleep(3600))
    await asyncio.sleep(0)

    handler = asyncio.create_task(stop_tasks([slow, quick]))
    for _ in range(3):
        await asyncio.sleep(0)
    assert quick.done() and not slow.done()
    handler.cancel("cancelled by the server")
    release.set()

    with pytest.raises(asyncio.CancelledError) as raised:
        await handler

    assert raised.value.args == ("cancelled by the server",)
    assert slow.done()


async def test_stopping_tasks_waits_for_them_and_retrieves_their_errors() -> None:
    async def fails_while_stopping() -> None:
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            raise RuntimeError("cleanup failed")

    failing = asyncio.create_task(fails_while_stopping())
    finished = asyncio.create_task(asyncio.sleep(0))
    await asyncio.sleep(0)

    await stop_tasks([failing, finished])

    assert failing.done() and finished.done()
    assert isinstance(failing.exception(), RuntimeError)


async def test_a_stop_its_caller_cancels_leaves_a_task_its_whole_cleanup(
    monkeypatch,
):
    """An outer stop that cancels again cuts short the inner stop it waits on.
    What the inner stop was still waiting for goes on being stopped in the
    background, at the inner interval, so a cleanup within it still ends."""
    monkeypatch.setattr(tasks, "CANCELS_CAN_BE_LOST", True)
    cleaned_up = asyncio.Event()

    async def cleans_up_slowly() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            await asyncio.sleep(0.2)
            cleaned_up.set()
            raise

    inner = asyncio.create_task(cleans_up_slowly())

    async def outer() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            await stop_tasks([inner], again_after_s=30)

    outer_task = asyncio.create_task(outer())
    await asyncio.sleep(0)
    await stop_tasks([outer_task], again_after_s=0.01)
    assert not inner.done()
    await asyncio.wait({inner}, timeout=10)

    assert cleaned_up.is_set()
    assert inner.cancelled()


def losing_the_first_cancel(
    call: Callable[..., Awaitable[T]],
    *,
    when: Callable[..., bool] = lambda *args, **kwargs: True,
) -> tuple[Callable[..., Awaitable[T]], asyncio.Event]:
    """*call*, whose first call that *when* accepts answers and then waits
    until cancelled and carries on as if it had not been, as Python 3.11's
    ``wait_for`` does inside Redis's client; and the event that call sets."""
    entered = asyncio.Event()

    async def wrapped(*args: Any, **kwargs: Any) -> T:
        result = await call(*args, **kwargs)
        if not entered.is_set() and when(*args, **kwargs):
            entered.set()
            with contextlib.suppress(asyncio.CancelledError):
                await asyncio.Event().wait()
        return result

    return wrapped, entered


async def ends_within(operation: Awaitable[object], seconds: float) -> bool:
    """Whether *operation* ends within *seconds*. It is waited for without being
    cancelled, since code that swallows its caller's cancellation would turn a
    ``wait_for`` timeout into a normal return."""
    task = asyncio.ensure_future(operation)
    done, _ = await asyncio.wait({task}, timeout=seconds)
    if not done:
        await stop_tasks([task], again_after_s=0.1, on_every_python=True)
        return False
    task.result()
    return True
