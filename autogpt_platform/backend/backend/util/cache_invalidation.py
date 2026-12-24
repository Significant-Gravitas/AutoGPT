"""Run synchronous cache invalidations to completion after their caller cancels."""

import asyncio
import contextvars
import logging
from collections.abc import Callable, Coroutine
from concurrent.futures import Future, ThreadPoolExecutor
from typing import ParamSpec

logger = logging.getLogger(__name__)
P = ParamSpec("P")
_cache_executor = ThreadPoolExecutor(thread_name_prefix="cache-invalidation")
_unfinished: set[asyncio.Task[None]] = set()


async def run_cache_invalidation(
    invalidate: Callable[P, object], /, *args: P.args, **kwargs: P.kwargs
) -> None:
    await run_cache_invalidation_in(_cache_executor, invalidate, *args, **kwargs)


async def run_cache_invalidation_in(
    executor: ThreadPoolExecutor,
    invalidate: Callable[P, object],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> None:
    await wait_for_invalidation(
        submit_cache_invalidation(executor, invalidate, *args, **kwargs)
    )


def submit_cache_invalidation(
    executor: ThreadPoolExecutor | None,
    invalidate: Callable[P, object],
    /,
    *args: P.args,
    **kwargs: P.kwargs,
) -> Future[object]:
    """Queue *invalidate* in the caller's context, on the shared pool when no
    *executor* is given."""
    context = contextvars.copy_context()
    return (executor or _cache_executor).submit(
        context.run, invalidate, *args, **kwargs
    )


async def wait_for_invalidation(worker: Future[object]) -> None:
    result = asyncio.wrap_future(worker)
    try:
        await asyncio.shield(result)
    except asyncio.CancelledError:
        # Observe the asyncio future if the loop survives. Log from the worker
        # future so a failure is still reported after the request loop closes.
        result.add_done_callback(
            lambda done: None if done.cancelled() else done.exception()
        )
        log_late_failure(worker)
        raise


def log_late_failure(worker: Future[object]) -> None:
    """Log *worker*'s failure, for one that no caller waits for any more."""
    context = contextvars.copy_context()
    worker.add_done_callback(lambda done: context.run(_log_failure, done))


async def finish_despite_cancellation(work: Coroutine[object, object, None]) -> None:
    """Await *work*, which follows a committed write; if the caller is
    cancelled, *work* carries on in the background and its failure is logged."""
    task = asyncio.create_task(work)
    _unfinished.add(task)
    task.add_done_callback(_unfinished.discard)
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        task.add_done_callback(_log_task_failure)
        raise


def _log_task_failure(task: asyncio.Task[None]) -> None:
    if not task.cancelled() and (error := task.exception()):
        logger.error("Work after a committed write failed", exc_info=error)


def _log_failure(worker: Future[object]) -> None:
    try:
        worker.result()
    except Exception:
        logger.exception("Cache invalidation failed after request cancellation")
