"""A run of a team expert's routine, while its turn goes on.

Nobody watches it, so it may do less than the expert may in a chat: it reads, and it
writes its result. `gate.unwatched` refuses the rest, tool call by tool call. What it
needs for that is here for as long as the turn runs, and in every process that isn't
running such a turn there is none.

**The web first, then what is the team's.** Whatever a run read could go out in the
address it opens next, or in the words it searches for. So the web closes for the rest
of the run just before its first read with a connection, and before it reads the last
result, which can quote such a read. The mark for it is kept in the chat, for a turn that
is started again, and for the next run, which is told whether this one's result holds
such a read.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime

from pydantic import BaseModel

from backend.copilot.given_addresses import GivenAddresses
from backend.data.db_accessors import chat_db

# The error of a call that a run may not make.
NOT_IN_A_ROUTINES_RUN = "not_in_a_routines_run"


class LastResult(BaseModel):
    """What a routine's last run that worked wrote."""

    text: str
    written_at: datetime
    # It read with a connection, or read the result before it, or nobody can say.
    has_read: bool = True


class UnwatchedRun:
    def __init__(
        self,
        session_id: str,
        instructions: str,
        last_result: LastResult | None = None,
        *,
        has_read: bool = False,
    ) -> None:
        self.last_result = last_result
        self.has_read = has_read
        self._session_id = session_id
        self._kept = has_read
        # Not from the last result, which can quote what a connection said.
        self._from_instructions = GivenAddresses()
        self._from_instructions.add_from(instructions)
        self._from_the_web = GivenAddresses()
        self._from_the_web.add_from(instructions)

    @property
    def addresses(self) -> GivenAddresses:
        """Those it may open. Once it has read, only its instructions': choosing one of
        those that a page named would say something of what it read."""
        return self._from_instructions if self.has_read else self._from_the_web

    def found(self, address: str) -> None:
        """A search gave it *address*."""
        self._from_the_web.add(address)

    def opened(self, page: str, content: str) -> None:
        self._from_the_web.add(page)
        self._from_the_web.add_from(content, page=page)

    async def close_the_web(self) -> None:
        """Before the read starts, so that no call made meanwhile finds it open. Raises
        when the mark can't be kept: then nothing may be read."""
        self.has_read = True
        if not self._kept:
            await chat_db().mark_team_routine_read(self._session_id)
            self._kept = True


_run: ContextVar[UnwatchedRun | None] = ContextVar("unwatched_run", default=None)


def unwatched_run() -> UnwatchedRun | None:
    return _run.get()


@contextmanager
def running_unwatched(run: UnwatchedRun) -> Iterator[UnwatchedRun]:
    token = _run.set(run)
    try:
        yield run
    finally:
        _run.reset(token)
