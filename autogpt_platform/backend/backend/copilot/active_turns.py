"""Per-user concurrent Otto turn tracking, backed entirely by Postgres.

Each :class:`prisma.models.ChatSession` carries a ``chatStatus`` text
enum: ``"idle"`` (no turn in flight, the 99% case), ``"queued"``
(waiting for a running slot to free), ``"running"`` (a turn is being
processed).  The cap and queue queries are both ``count`` / ``find_many``
on ``ChatSession`` by ``chatStatus``.

Public API
----------

* :func:`acquire_turn_slot` — async context manager. Counts the user's
  ``"running"`` sessions, raises :class:`ConcurrentTurnLimitError` at
  the cap, otherwise flips the session to ``"running"`` and yields a
  handle whose release transfers to ``mark_session_completed`` via
  :meth:`TurnSlot.keep`.
* :func:`release_turn_slot` — flips the session back to ``"idle"``.
  Called from ``mark_session_completed`` when the turn ends.
* :func:`count_running_turns` / :func:`get_running_session_ids` —
  used by the queue layer (in-flight = running + queued) and the
  dispatcher's busy-session check.

Cap admission counts and flips under one per-user database lock
(``admit_chat_session_turn``), so concurrent submits fill exactly the free
slots: none over the cap, and none refused while a slot is free.

DB access goes through :func:`backend.data.db_accessors.chat_db` so
the dispatcher works from both the HTTP server (Prisma directly) and
the copilot_executor process (RPC via DatabaseManager).
"""

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from backend.copilot.model import (
    CHAT_STATUS_IDLE,
    CHAT_STATUS_QUEUED,
    CHAT_STATUS_RUNNING,
)
from backend.data.db_accessors import chat_db
from backend.util.settings import Settings

logger = logging.getLogger(__name__)

# Upper bound on a single Otto turn's wall-clock duration.  Re-exported
# for callers (e.g. ``backend.blocks.autopilot``) that need a sensible
# upper-wait timeout.  Stale running sessions older than this are an
# operational concern surfaced via metrics + manual recovery, not
# enforced at read time.
MAX_TURN_LIFETIME_SECONDS = 6 * 60 * 60


def get_running_turn_limit() -> int:
    """Configured soft cap on concurrently *running* turns per user."""
    return Settings().config.max_running_copilot_turns_per_user


def get_inflight_turn_limit() -> int:
    """Configured hard cap on in-flight (running + queued) turns per user."""
    return Settings().config.max_inflight_copilot_turns_per_user


def get_delegated_turn_limit() -> int:
    """Running cap for a turn another session started: one below the user's, so
    sub-work never takes the last slot (at a cap of 1 there is none to keep)."""
    return max(get_running_turn_limit() - 1, 1)


def inflight_turn_limit_message(limit: int | None = None) -> str:
    """User-facing 429 detail when the in-flight cap is hit."""
    resolved = get_inflight_turn_limit() if limit is None else limit
    return (
        f"You've reached the limit of {resolved} active tasks (running + queued). "
        "Please wait for one of your current tasks to finish before starting a new one."
    )


def running_turn_limit_message(limit: int | None = None) -> str:
    """Default :class:`ConcurrentTurnLimitError` detail when the
    *running* cap is hit on a path that does not queue (e.g.
    ``AutoPilotBlock``, ``run_sub_session``).  The HTTP route catches
    the error before it surfaces and replaces the message with the
    inflight one."""
    resolved = get_running_turn_limit() if limit is None else limit
    return (
        f"You have {resolved} tasks already running. "
        "Please wait for one of them to finish before starting a new one."
    )


def spawn_limit_message() -> str:
    """What a spawn tool tells the model when its turn could not even queue."""
    return (
        f"The user already has {get_inflight_turn_limit()} tasks running or "
        "waiting to start, the most they may have. Wait for one to finish "
        "before starting another."
    )


class ExpertAdmitLockTimeout(Exception):
    """The expert admission lock stayed held for the whole owner wait.

    This is contention, not the running-turn cap, so the chat route must
    refuse the message instead of queueing it.
    """


class ConcurrentTurnLimitError(Exception):
    """User has reached the configured running Otto turn cap.

    ``cap`` is the cap that refused the turn and ``used`` the user's count
    against it, when the raiser counted; both are for analytics.
    """

    def __init__(
        self,
        message: str | None = None,
        *,
        cap: int | None = None,
        used: int | None = None,
    ) -> None:
        super().__init__(message or running_turn_limit_message())
        self.cap = cap
        self.used = used


class SessionNotIdle(Exception):
    """The session already has a turn queued or running."""


async def count_running_turns(user_id: str) -> int:
    """User's current running-turn count."""
    return await chat_db().count_chat_sessions_by_status(
        user_id=user_id, status=CHAT_STATUS_RUNNING
    )


async def get_running_session_ids(user_id: str) -> set[str]:
    """Set of the user's session IDs currently running a turn."""
    rows = await chat_db().list_chat_sessions_by_status(
        user_id=user_id, status=CHAT_STATUS_RUNNING
    )
    return {r.session_id for r in rows}


# A chat still ``running`` this long after its last write, with no live stream
# for its turn, lost its worker. The chat routes release it when the chat is
# read; the background sweep applies the same rule for a chat nobody reads.
# The bound has to clear the ``acquire_turn_slot`` → ``dispatch_turn``
# ``create_session`` window, a few ms in practice, so 30 s is a generous
# margin: anything still running past it with no stream is an orphan, not an
# in-flight admit racing the read.
ORPHAN_RUNNING_RESET_SECONDS = 30


async def release_turn_slot(user_id: str, session_id: str) -> None:
    """Flip the session back to ``"idle"``.  Idempotent — the CAS on
    ``chatStatus='running'`` is a no-op when the status has already
    changed (e.g. a parallel cancel)."""
    if not user_id:
        return
    if await chat_db().update_chat_session_status(
        session_id=session_id,
        expect_status=CHAT_STATUS_RUNNING,
        status=CHAT_STATUS_IDLE,
        user_id=user_id,
    ):
        logger.info(
            f"release_turn_slot: session={session_id} user={user_id} "
            "gave its running slot back"
        )


class TurnSlot:
    """Handle yielded by :func:`acquire_turn_slot`.

    Call :meth:`keep` once a turn has been successfully scheduled to
    transfer release ownership to ``mark_session_completed``.  Without
    ``keep``, the context manager auto-releases on exit — but only when
    *this* caller admitted the slot.
    """

    __slots__ = ("user_id", "session_id", "admitted", "_kept")

    def __init__(self, user_id: str, session_id: str) -> None:
        self.user_id = user_id
        self.session_id = session_id
        self.admitted = False
        self._kept = False

    def keep(self) -> None:
        """Transfer slot ownership out of this context."""
        self._kept = True


@asynccontextmanager
async def acquire_turn_slot(
    user_id: str | None,
    session_id: str,
    capacity: int | None = None,
    *,
    expert_id: str | None = None,
    refuse_if_expert_busy: bool = False,
) -> AsyncIterator[TurnSlot]:
    """Reserve a turn slot for the duration of the ``async with`` block.

    Three branches on entry:

    * **Admitted** — user below the cap; ``chatStatus`` flips to
      ``"running"``.  Exit auto-releases unless :meth:`TurnSlot.keep`
      was called.
    * **Refreshed** — same ``session_id`` is already ``"running"``
      (network retry, duplicate request); status stays as-is and this
      caller does NOT own the release.
    * **Rejected** — at the cap; raises :class:`ConcurrentTurnLimitError`.

    Anonymous sessions (``user_id`` falsy) bypass the cap entirely.

    When ``expert_id`` is set, admission holds that expert's lock so an
    idle run and an owner turn cannot both pass a busy check and then
    both start. ``refuse_if_expert_busy`` is the idle path: while the
    lock is held it rechecks the expert and raises ``SessionNotIdle``
    when another chat is already queued or running.
    """
    if user_id and expert_id:
        from backend.api.features.experts.idle_admit_lock import (
            OWNER_WAIT_SECONDS,
            admission_lock_still_held,
            expert_admission_lock,
        )

        wait_seconds = None if refuse_if_expert_busy else OWNER_WAIT_SECONDS
        async with expert_admission_lock(
            user_id, expert_id, wait_seconds=wait_seconds
        ) as held:
            if not held and not refuse_if_expert_busy:
                raise ExpertAdmitLockTimeout(
                    "This expert is starting another turn. Try again in a moment."
                )
            if held and not await admission_lock_still_held():
                if refuse_if_expert_busy:
                    raise SessionNotIdle(session_id)
                raise ExpertAdmitLockTimeout(
                    "This expert is starting another turn. Try again in a moment."
                )
            if refuse_if_expert_busy:
                await _refuse_busy_expert(
                    user_id, expert_id, session_id, lock_held=held
                )
            elif held:
                await _refuse_busy_owner(user_id, expert_id, session_id)
            async with _acquire_turn_slot_body(user_id, session_id, capacity) as slot:
                if held and not await admission_lock_still_held():
                    raise ExpertAdmitLockTimeout(
                        "This expert is starting another turn. Try again in a moment."
                    )
                yield slot
        return

    async with _acquire_turn_slot_body(user_id, session_id, capacity) as slot:
        yield slot


async def _refuse_busy_owner(user_id: str, expert_id: str, session_id: str) -> None:
    """An owner turn does not start beside another chat of the same expert."""
    from datetime import datetime, timezone

    from backend.data.db_accessors import experts_db

    if await experts_db().expert_is_busy(
        user_id,
        expert_id,
        now=datetime.now(timezone.utc),
        exclude_session_id=session_id,
    ):
        raise ExpertAdmitLockTimeout(
            "This expert is starting another turn. Try again in a moment."
        )


async def _refuse_busy_expert(
    user_id: str, expert_id: str, session_id: str, *, lock_held: bool
) -> None:
    from datetime import datetime, timezone

    from backend.api.features.experts.idle_admit_lock import current_idle_due_snapshot
    from backend.data.db_accessors import experts_db

    now = datetime.now(timezone.utc)
    if not lock_held or await experts_db().expert_is_busy(
        user_id,
        expert_id,
        now=now,
        exclude_session_id=session_id,
    ):
        raise SessionNotIdle(session_id)
    snapshot = current_idle_due_snapshot()
    if snapshot is None:
        return
    if not await experts_db().instruction_still_due(
        snapshot.instruction_id,
        snapshot.user_id,
        snapshot.expert_id,
        snapshot.observed_last_run_at,
        now,
        session_id,
    ):
        raise SessionNotIdle(session_id)


@asynccontextmanager
async def _acquire_turn_slot_body(
    user_id: str | None,
    session_id: str,
    capacity: int | None,
) -> AsyncIterator[TurnSlot]:
    handle = TurnSlot(user_id or "", session_id)
    if not user_id:
        yield handle
        return

    resolved_capacity = capacity if capacity is not None else get_running_turn_limit()
    db = chat_db()

    admit = await db.admit_chat_session_turn(
        session_id=session_id,
        user_id=user_id,
        expect_status=CHAT_STATUS_IDLE,
        capacity=resolved_capacity,
    )
    if admit == "full":
        raise ConcurrentTurnLimitError(
            running_turn_limit_message(resolved_capacity), cap=resolved_capacity
        )
    if admit == "admitted":
        handle.admitted = True
    else:
        # CAS failed: session was not idle.  Disambiguate by reading
        # the current status — running (legitimate SSE-retry refresh)
        # vs queued (this user already has a pending task for this
        # session; the route must fall through to the queue path
        # instead of double-dispatching).
        current = await db.get_chat_session_status(session_id)
        if current == CHAT_STATUS_QUEUED:
            raise ConcurrentTurnLimitError(
                running_turn_limit_message(resolved_capacity), cap=resolved_capacity
            )
        # Any other state (running, or unexpectedly idle from a
        # parallel transition) is treated as refresh: no admit, no
        # release ownership, no error.  Caller's dispatch path is
        # idempotent on duplicate message_ids via the ChatMessage PK.

    try:
        yield handle
    except BaseException:
        # Cleanup on a failure path: a release that fails too must not replace
        # the error the caller acts on (a publish that may have reached the
        # broker would otherwise read as a turn that was never sent).
        if handle.admitted and not handle._kept:
            try:
                await release_turn_slot(user_id, session_id)
            except Exception:
                logger.exception(
                    f"acquire_turn_slot: release failed for session={session_id}"
                )
        raise
    if handle.admitted and not handle._kept:
        await release_turn_slot(user_id, session_id)
