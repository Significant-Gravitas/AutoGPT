import asyncio


def raise_a_dropped_cancel() -> None:
    """Raise the current task's cancel when a call it awaited dropped it.

    Some calls drop a cancel that lands at the wrong moment and return as if
    nothing happened; only the task's ``cancelling()`` count still records
    it. Two do so here:
    - Python 3.11's ``asyncio.wait_for`` drops a cancel that lands as its
      inner call finishes (CPython gh-86296; 3.12 rebuilt it). redis-py sends
      each command through it on a client with a socket timeout.
    - anyio before 4.16 drops a cancel that lands in the same loop tick as a
      cancel of one of its own scopes. ``connect_tcp`` cancels its scope as
      soon as an attempt connects, so an httpx request that opens a
      connection can drop its caller's cancel, and every service RPC is an
      httpx request. This holds until dev takes anyio 4.16.0 (the lock has
      4.15.1); the loops still need the call for Python 3.11.

    A loop that runs until it is cancelled calls this at each turn, so a
    dropped cancel ends it at its next turn instead of never.

    A task that caught a cancel and went on without ``uncancel()`` looks the
    same, so it can't loop on either: code that runs after handling a cancel
    of its own, as cleanup can, should run in a fresh task."""
    task = asyncio.current_task()
    if task is not None and task.cancelling():
        raise asyncio.CancelledError()
