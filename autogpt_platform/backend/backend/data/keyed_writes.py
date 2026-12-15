"""Writes a caller can send again: each keyed by an id the caller minted once
for the one write it means, so a resend finds what the first send made instead
of making it a second time.

The database manager's client sends a call again, with the same arguments,
when its answer is lost: the call may have been made and committed, and its
answer dropped on the way back. So a caller mints the id before its first
send, and every resend carries the same one. The id is the new row's primary
key.

A create looks the id up first (`created_once`). A row the id already names,
if it is the row this call makes, is the first send's, and is the answer. Only
then does the create check what it checks and write: a check made first could
refuse the resend of a write that landed, as a count limit it now reaches or a
file it replaced and already retired would. Two sends at once both miss the
row, and the second is refused by the key at its insert and answered the same
way. A create that checks nothing before its insert, as a run's node outputs
and activity events, inserts first instead (`inserted_once`), and looks the id
up only when the insert is refused on it: a first send, nearly every one,
saves the lookup.

Some writes can't tell a resend from a second request by their key alone: a
chat message whose id is also the key that drops a browser's second click,
and a delete, which a resend finds already done. Those ask whether the call
they answer is a resend (`answering_a_resend`): on a resend, "already there"
and "already gone" are the call's own first send, and answer as it did.

What a caller and a write rely on, in one place:

- A key is minted once for the one write it means, before its first send,
  and sent with every resend; never reused for another write. A save mints
  its messages' ids for that save only
  (`backend.copilot.model._save_session_to_db`).
- A create looks its key up before it checks and writes (`created_once`),
  unless it checks nothing first (`inserted_once`).
- Work a call starts and leaves running once answered starts as a first send
  (`backend.data.db_accessors.context_without_live_leases`); started any
  other way, it keeps the call's attempt.
- Attempt 2 can be a first send, when the first attempt never connected
  (`answering_a_resend`): a row found under the key is then taken for the
  call's own."""

from collections.abc import Awaitable, Callable
from typing import TypeVar

from prisma.errors import UniqueViolationError

from backend.util.rpc_metrics import answering_attempt

T = TypeVar("T")


async def created_once(
    key: str | None,
    made: Callable[[], Awaitable[T | None]],
    make: Callable[[], Awaitable[T]],
) -> T:
    """What *make* creates, or, when *key* already names the row it creates,
    what *made* reads of that row: the first send's.

    *made* answers None when the key names nothing, or names a row this call
    wouldn't have made, which *make*'s insert then refuses on the key
    (`UniqueViolationError`), as it would without this. With no *key*, this
    is *make* alone."""
    if key is None:
        return await make()
    if (first := await made()) is not None:
        return first
    try:
        return await make()
    except UniqueViolationError:
        # Another send of the same write inserted it first.
        if (first := await made()) is None:
            raise
        return first


async def inserted_once(
    key: str | None,
    made: Callable[[], Awaitable[T | None]],
    make: Callable[[], Awaitable[T]],
) -> T:
    """As `created_once`, for a create that checks nothing before its
    insert, so nothing could refuse its resend there: *make* inserts first,
    and *made* reads the row only when the insert is refused on the key."""
    if key is None:
        return await make()
    try:
        return await make()
    except UniqueViolationError:
        # This write's earlier send, or another send of it, inserted it.
        if (first := await made()) is None:
            raise
        return first


def answering_a_resend() -> bool:
    """Whether the call being answered is its client's resend of a call it
    sent before: an attempt after its first (`answering_attempt`). The
    attempt holds for everything the call does while it is answered, the
    writes it makes in process and the tasks it starts included: on a
    resend, what those find of theirs is the first send's too. Work it
    leaves running once answered is not the call's, and starts as a first
    send (`backend.data.db_accessors.context_without_live_leases`); a task
    started any other way keeps the call's attempt for as long as it runs,
    so one that outlives the call must not start inside one. Only a call to
    the database manager says; a function a process calls on its own,
    outside any call, is a first send.

    An attempt after the first is not always a resend of a call that
    arrived: the client also sends a call again when its attempt could not
    connect, so a call whose first attempt never reached the database
    manager arrives as attempt 2, a first send answered as a resend. A write
    that finds a row under its key then takes it for its own first send's,
    though another call may have made it (`backend.copilot.db
    .add_chat_message` says what that means for a second submit of a
    message)."""
    return answering_attempt.get() > 1
