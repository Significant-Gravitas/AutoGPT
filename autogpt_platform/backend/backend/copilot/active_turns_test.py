"""Unit tests for active_turns: per-user concurrent Otto turn tracking.

Backed by ``ChatSession.chatStatus`` accessed through ``chat_db()``;
tests patch ``backend.copilot.active_turns.chat_db`` to return an
:class:`unittest.mock.AsyncMock`.
"""

import logging
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.copilot import active_turns
from backend.copilot.active_turns import (
    ConcurrentTurnLimitError,
    ExpertAdmitLockTimeout,
    SessionNotIdle,
    acquire_turn_slot,
    release_turn_slot,
)


def _mock_db(*, admit: str = "admitted", current_status: str = "idle") -> MagicMock:
    """Mock ``chat_db()`` return value.

    * ``admit`` — what ``admit_chat_session_turn`` decides under its lock:
      ``"admitted"``, ``"full"`` (at the cap) or ``"busy"`` (not idle), in
      which case ``current_status`` is consulted.
    * ``current_status`` — return value of ``get_chat_session_status``.
    """
    db = MagicMock()
    db.admit_chat_session_turn = AsyncMock(return_value=admit)
    db.update_chat_session_status = AsyncMock(return_value=True)
    db.count_chat_sessions_by_status = AsyncMock(return_value=0)
    db.list_chat_sessions_by_status = AsyncMock(return_value=[])
    db.get_chat_session_status = AsyncMock(return_value=current_status)
    return db


# ── release_turn_slot ─────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_release_flips_running_to_idle_with_userid_guard() -> None:
    """``release_turn_slot`` calls ``update_chat_session_status`` with
    a userId guard so a misrouted call can't release another user's row."""
    db = _mock_db()
    with patch.object(active_turns, "chat_db", return_value=db):
        await release_turn_slot("user-1", "session-a")
    db.update_chat_session_status.assert_awaited_once_with(
        session_id="session-a",
        expect_status="running",
        status="idle",
        user_id="user-1",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("flipped", [True, False], ids=["released", "not-running"])
async def test_a_released_slot_is_logged_only_when_it_was_held(
    caplog: pytest.LogCaptureFixture, flipped: bool
) -> None:
    """A turn's end and a parallel cancel can both release; only the one that
    flipped the row says so."""
    db = _mock_db()
    db.update_chat_session_status = AsyncMock(return_value=flipped)
    with (
        patch.object(active_turns, "chat_db", return_value=db),
        caplog.at_level(logging.INFO, logger=active_turns.logger.name),
    ):
        await release_turn_slot("user-1", "session-a")

    released = [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.name == active_turns.logger.name
    ]
    assert released == (
        [
            (
                logging.INFO,
                "release_turn_slot: session=session-a user=user-1 "
                "gave its running slot back",
            )
        ]
        if flipped
        else []
    )


@pytest.mark.asyncio
async def test_release_anonymous_user_is_noop() -> None:
    """``release_turn_slot`` with empty user_id makes no DB write."""
    db = _mock_db()
    with patch.object(active_turns, "chat_db", return_value=db):
        await release_turn_slot("", "session-a")
    db.update_chat_session_status.assert_not_awaited()


# ── acquire_turn_slot lifecycle ───────────────────────────────────────


@pytest.mark.asyncio
async def test_admitted_slot_releases_on_exit_without_keep() -> None:
    """Forgetting ``keep()`` on a clean exit releases the slot."""
    db = _mock_db()
    with patch.object(active_turns, "chat_db", return_value=db):
        async with acquire_turn_slot("user-1", "session-a"):
            pass
    # The admit flipped under its lock; the exit releases (running → idle).
    assert db.update_chat_session_status.await_count == 1


@pytest.mark.asyncio
async def test_admitted_slot_releases_on_exception() -> None:
    """An exception inside the with-block also releases the slot."""
    db = _mock_db()
    with patch.object(active_turns, "chat_db", return_value=db):
        with pytest.raises(RuntimeError, match="downstream blew up"):
            async with acquire_turn_slot("user-1", "session-a"):
                raise RuntimeError("downstream blew up")
    assert db.update_chat_session_status.await_count == 1


@pytest.mark.asyncio
async def test_kept_slot_is_not_released_on_exit() -> None:
    """``keep()`` transfers ownership; the context manager leaves the
    slot held for ``mark_session_completed`` to clean up."""
    db = _mock_db()
    with patch.object(active_turns, "chat_db", return_value=db):
        async with acquire_turn_slot("user-1", "session-a") as slot:
            slot.keep()
    # Nothing released; that is the caller's responsibility now.
    db.update_chat_session_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_full_cap_raises_without_flipping() -> None:
    """The cap is checked before the flip, under the same lock."""
    db = _mock_db(admit="full")
    with patch.object(active_turns, "chat_db", return_value=db):
        with pytest.raises(ConcurrentTurnLimitError):
            async with acquire_turn_slot("user-1", "session-a", capacity=5):
                pytest.fail("body must not run on rejection")  # pragma: no cover
    assert db.admit_chat_session_turn.await_args.kwargs["capacity"] == 5
    db.update_chat_session_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_queued_session_raises_so_caller_falls_through_to_queue() -> None:
    """CAS failure + current status == 'queued' means the user already
    has a pending task for this session.  Raise ConcurrentTurnLimitError
    so the route falls through to ``try_enqueue_turn`` instead of
    double-dispatching."""
    db = _mock_db(admit="busy", current_status="queued")
    with patch.object(active_turns, "chat_db", return_value=db):
        with pytest.raises(ConcurrentTurnLimitError):
            async with acquire_turn_slot("user-1", "session-a"):
                pytest.fail("body must not run on rejection")  # pragma: no cover


@pytest.mark.asyncio
async def test_refreshed_slot_is_not_released_on_clean_exit() -> None:
    """CAS failure + current status == 'running' is the SSE-retry
    refresh path: no admit, no release ownership, no error."""
    db = _mock_db(admit="busy", current_status="running")
    with patch.object(active_turns, "chat_db", return_value=db):
        async with acquire_turn_slot("user-1", "session-a"):
            pass
    db.update_chat_session_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_refreshed_slot_is_not_released_on_exception() -> None:
    """Same-session retry's failure must NOT tear down the original turn."""
    db = _mock_db(admit="busy", current_status="running")
    with patch.object(active_turns, "chat_db", return_value=db):
        with pytest.raises(RuntimeError, match="boom"):
            async with acquire_turn_slot("user-1", "session-a"):
                raise RuntimeError("boom")
    db.update_chat_session_status.assert_not_awaited()


@pytest.mark.asyncio
async def test_anonymous_user_skips_gate() -> None:
    """``user_id`` falsy → no DB query, no exception."""
    db = _mock_db()
    with patch.object(active_turns, "chat_db", return_value=db):
        async with acquire_turn_slot(None, "session-a"):
            pass
    db.admit_chat_session_turn.assert_not_awaited()


# ── default cap pinning ───────────────────────────────────────────────


def test_schema_default_concurrent_turn_limit_is_15() -> None:
    """Pin the schema default so a config drift can't silently relax the
    abuse cap. Reads the field default directly so a local ``.env``
    override (e.g. lower cap for development) doesn't break the test."""
    from backend.util.settings import Config

    assert Config.model_fields["max_inflight_copilot_turns_per_user"].default == 15


@pytest.mark.asyncio
async def test_a_failed_release_never_hides_the_error_that_caused_it() -> None:
    """On a failure path the release is cleanup: if it fails too, the error
    the caller must act on is still the one raised in the block (a publish
    that may have reached the broker must not turn into a Redis error that
    reads as "nothing was sent")."""
    db = _mock_db()
    db.update_chat_session_status = AsyncMock(side_effect=ConnectionError("db blip"))
    with patch.object(active_turns, "chat_db", return_value=db):
        with pytest.raises(RuntimeError, match="publish may have landed"):
            async with acquire_turn_slot("user-1", "session-a"):
                raise RuntimeError("publish may have landed")
    db.update_chat_session_status.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_idle_admit_refuses_when_the_expert_is_busy() -> None:
    db = _mock_db()
    experts = MagicMock()
    experts.expert_is_busy = AsyncMock(return_value=True)

    @asynccontextmanager
    async def held(*_args, **_kwargs):
        yield True

    with (
        patch.object(active_turns, "chat_db", return_value=db),
        patch(
            "backend.api.features.experts.idle_admit_lock.expert_admission_lock",
            held,
        ),
        patch(
            "backend.api.features.experts.idle_admit_lock.admission_lock_still_held",
            AsyncMock(return_value=True),
        ),
        patch("backend.data.db_accessors.experts_db", return_value=experts),
    ):
        with pytest.raises(SessionNotIdle):
            async with acquire_turn_slot(
                "user-1",
                "session-a",
                expert_id="expert-1",
                refuse_if_expert_busy=True,
            ):
                pass
    db.admit_chat_session_turn.assert_not_awaited()
    experts.expert_is_busy.assert_awaited_once()
    assert experts.expert_is_busy.await_args.kwargs["exclude_session_id"] == "session-a"


@pytest.mark.asyncio
async def test_an_owner_admit_refuses_when_the_expert_lock_times_out() -> None:
    db = _mock_db()

    @asynccontextmanager
    async def not_held(*_args, **_kwargs):
        yield False

    with (
        patch.object(active_turns, "chat_db", return_value=db),
        patch.object(active_turns, "_can_idle_run", AsyncMock(return_value=True)),
        patch(
            "backend.api.features.experts.idle_admit_lock.expert_admission_lock",
            not_held,
        ),
    ):
        with pytest.raises(ExpertAdmitLockTimeout, match="starting another turn"):
            async with acquire_turn_slot(
                "user-1",
                "session-a",
                expert_id="expert-1",
            ):
                pass
    db.admit_chat_session_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_owner_admit_goes_ahead_while_another_chat_of_the_expert_runs() -> (
    None
):
    db = _mock_db()
    experts = MagicMock()
    experts.expert_is_busy = AsyncMock(return_value=True)

    @asynccontextmanager
    async def held(*_args, **_kwargs):
        yield True

    with (
        patch.object(active_turns, "chat_db", return_value=db),
        patch.object(active_turns, "_can_idle_run", AsyncMock(return_value=True)),
        patch(
            "backend.api.features.experts.idle_admit_lock.expert_admission_lock",
            held,
        ),
        patch(
            "backend.api.features.experts.idle_admit_lock.admission_lock_still_held",
            AsyncMock(return_value=True),
        ),
        patch("backend.data.db_accessors.experts_db", return_value=experts),
    ):
        async with acquire_turn_slot(
            "user-1",
            "session-a",
            expert_id="expert-1",
        ) as slot:
            slot.keep()
    db.admit_chat_session_turn.assert_awaited_once()
    experts.expert_is_busy.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_admit_stops_when_the_expert_lock_is_lost() -> None:
    db = _mock_db()

    @asynccontextmanager
    async def held(*_args, **_kwargs):
        yield True

    with (
        patch.object(active_turns, "chat_db", return_value=db),
        patch.object(active_turns, "_can_idle_run", AsyncMock(return_value=True)),
        patch(
            "backend.api.features.experts.idle_admit_lock.expert_admission_lock",
            held,
        ),
        patch(
            "backend.api.features.experts.idle_admit_lock.admission_lock_still_held",
            AsyncMock(return_value=False),
        ),
    ):
        with pytest.raises(ExpertAdmitLockTimeout, match="starting another turn"):
            async with acquire_turn_slot(
                "user-1",
                "session-a",
                expert_id="expert-1",
            ):
                pass
    db.admit_chat_session_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_an_idle_admit_refuses_when_the_quiet_interval_has_reset() -> None:
    db = _mock_db()
    experts = MagicMock()
    experts.expert_is_busy = AsyncMock(return_value=False)
    experts.instruction_still_due = AsyncMock(return_value=False)

    @asynccontextmanager
    async def held(*_args, **_kwargs):
        yield True

    from backend.api.features.experts.idle_admit_lock import (
        IdleDueSnapshot,
        reset_idle_due_snapshot,
        set_idle_due_snapshot,
    )

    token = set_idle_due_snapshot(
        IdleDueSnapshot(
            instruction_id="idle-1",
            user_id="user-1",
            expert_id="expert-1",
            observed_last_run_at=None,
        )
    )
    try:
        with (
            patch.object(active_turns, "chat_db", return_value=db),
            patch(
                "backend.api.features.experts.idle_admit_lock.expert_admission_lock",
                held,
            ),
            patch(
                "backend.api.features.experts.idle_admit_lock.admission_lock_still_held",
                AsyncMock(return_value=True),
            ),
            patch("backend.data.db_accessors.experts_db", return_value=experts),
        ):
            with pytest.raises(SessionNotIdle):
                async with acquire_turn_slot(
                    "user-1",
                    "session-a",
                    expert_id="expert-1",
                    refuse_if_expert_busy=True,
                ):
                    pass
    finally:
        reset_idle_due_snapshot(token)
    db.admit_chat_session_turn.assert_not_awaited()
    experts.instruction_still_due.assert_awaited_once()
    assert experts.instruction_still_due.await_args.args[3] is None
    assert experts.instruction_still_due.await_args.args[5] == "session-a"


@pytest.mark.asyncio
async def test_a_failed_release_on_a_clean_exit_still_raises() -> None:
    db = _mock_db()
    db.update_chat_session_status = AsyncMock(side_effect=ConnectionError("db blip"))
    with patch.object(active_turns, "chat_db", return_value=db):
        with pytest.raises(ConnectionError, match="db blip"):
            async with acquire_turn_slot("user-1", "session-a"):
                pass


@pytest.mark.asyncio
async def test_an_expert_with_no_idle_instruction_admits_without_the_lock() -> None:
    db = _mock_db()
    experts = MagicMock()
    experts.has_unpaused_idle_instruction = AsyncMock(return_value=False)
    lock = MagicMock(side_effect=AssertionError("no lock expected"))

    with (
        patch.object(active_turns, "chat_db", return_value=db),
        patch(
            "backend.api.features.experts.idle_admit_lock.expert_admission_lock",
            lock,
        ),
        patch("backend.data.db_accessors.experts_db", return_value=experts),
    ):
        async with acquire_turn_slot("user-1", "session-a", expert_id="expert-1"):
            pass

    db.admit_chat_session_turn.assert_awaited_once()
