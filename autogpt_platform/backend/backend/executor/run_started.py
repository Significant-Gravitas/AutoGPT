"""Tell whoever made a call which run it queued, the moment it is queued.

A call that queues a run can still fail or be cancelled before it returns. A
retry key (`api/external/v2/mcp_idempotency.py`) must keep pointing at that
run, or the retry it exists for starts a second, paid one. The key's holder
listens with `reporting_started_runs`, and `add_graph_execution` reports the
run as soon as it is on the queue, before its next await.
"""

from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar

RunListener = Callable[[str], Awaitable[None]]

_listener: ContextVar[RunListener | None] = ContextVar(
    "started_run_listener", default=None
)


@contextmanager
def reporting_started_runs(listener: RunListener) -> Iterator[None]:
    """Hand `listener` the id of each run queued inside this block. A task
    started inside it copies the listener, so its runs are reported too; a
    listener that wants one run keeps the first."""
    token = _listener.set(listener)
    try:
        yield
    finally:
        _listener.reset(token)


async def report_started_run(run_id: str) -> None:
    """Tell the call's listener, if it has one, that `run_id` is queued."""
    if (listener := _listener.get()) is not None:
        await listener(run_id)
