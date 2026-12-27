"""A run of a team expert's routine, while its turn goes on.

Nobody watches it, so it may do less than the expert may in a chat: it reads, and it
writes its result. `gate.unwatched` refuses the rest, tool call by tool call. What it
needs for that, and what its last run found, is here for as long as the turn runs, and
in every process that isn't running such a turn there is none.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

from backend.copilot.given_addresses import GivenAddresses


class UnwatchedRun:
    def __init__(self, instructions: str, last_result: str | None) -> None:
        self.last_result = last_result
        self.addresses = GivenAddresses()
        # Not from the last result, which can quote what a connection said.
        self.addresses.add_from(instructions)


_run: ContextVar[UnwatchedRun | None] = ContextVar("unwatched_run", default=None)


def unwatched_run() -> UnwatchedRun | None:
    return _run.get()


@contextmanager
def running_unwatched(
    instructions: str, last_result: str | None
) -> Iterator[UnwatchedRun]:
    run = UnwatchedRun(instructions, last_result)
    token = _run.set(run)
    try:
        yield run
    finally:
        _run.reset(token)
