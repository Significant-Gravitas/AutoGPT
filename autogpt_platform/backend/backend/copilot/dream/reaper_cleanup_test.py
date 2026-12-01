"""The reaper's cleanup after the passes it closes, and its budget, over the
in-memory store and Redis: a cleanup cut short at any step (the process dying
there), or by the budget, is resumed by the next run and finishes once (one
charge, the state and bundle gone, the mark and the kept token cleared; a
step that fails without raising is ``cleanup_retry_test.py``'s); a row that
kept no token has its lock left alone unless it is gone or another open
pass's; a run never outlasts its budget, the release of its hold on a scope
included, and that release finishes when the budget cuts into it; the budget
runs from before the listing; every row gets its own line. The provider and
the charges are stubbed at their edges; the lock, the gates and the row
transitions are the real ones."""

import asyncio
import logging
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock

import pytest
from prisma.enums import DreamPassRoute, DreamPassStatus

from backend.util.testing import run_on_a_controlled_clock

from . import cleanup as cleanup_mod
from . import provider_batch as provider_batch_mod
from . import reaper as reaper_mod
from . import store as store_mod
from .batch_state import state_key
from .batch_submit import input_bundle_key
from .reaper import reap_expired_passes
from .reaper_test import _HANG_SECONDS, _LOCK_KEY, _charged, _dead_batch_pass, _seed

# Each cleanup step, by the module that calls it and the name it calls it by.
_STEPS = (
    (cleanup_mod, "provider_batch_stopped"),
    (cleanup_mod, "charge_landed_phases"),
    (cleanup_mod, "release_dream_lock"),
    (cleanup_mod, "best_effort_cleanup"),
    (reaper_mod, "record_cleanup_finished"),
)
# How many runs ``_reap_until`` makes at most: a test needs a few, a loaded
# runner some more, and only a reaper that stopped trying rows all of them.
_MOST_RUNS = 30


@pytest.fixture(autouse=True)
def provider_cancel(mocker) -> AsyncMock:
    mocker.patch(
        "backend.copilot.dream.provider_batch.anthropic_api_key", return_value="k"
    )
    mocker.patch.object(
        reaper_mod,
        "phase_models_for_config",
        return_value={p: "claude-sonnet-5" for p in ("consolidate", "recombine")},
    )
    return mocker.patch(
        "backend.copilot.dream.provider_batch.cancel_batch",
        AsyncMock(return_value=True),
    )


@pytest.fixture(autouse=True)
def charges(mocker) -> AsyncMock:
    return mocker.patch(
        "backend.copilot.dream.batch_costs.record_phase_cost", AsyncMock()
    )


class TestACleanupCutShort:
    @pytest.mark.parametrize("step", _STEPS, ids=[name for _, name in _STEPS])
    async def test_at_any_step_is_finished_by_the_next_run_once(
        self, mocker, fake_dream_db, fake_dream_redis, charges, step
    ):
        """The dead pass still holds its lock, so every step has work to do;
        the run is cut at *step*, after the row closed. The next run lists
        the row by its mark and does every step again, the done ones doing
        nothing: one charge in all, the lock and the state gone, the mark and
        the kept token cleared."""
        await _dead_batch_pass(fake_dream_db)
        fake_dream_redis.store[_LOCK_KEY] = "dead-token"
        _fail_once(mocker, *step)

        first = await reap_expired_passes()

        assert first.outcomes == {"failed": 1}
        row = fake_dream_db.rows["p1"]
        assert row["status"] is DreamPassStatus.EXPIRED
        assert row["cleanup_pending_at"] is not None
        assert row["lease_token"] == "dead-token"

        second = await reap_expired_passes()

        assert (second.listed, second.outcomes) == (1, {"cleaned": 1})
        assert _charged(charges) == ["consolidate"]
        assert state_key("p1") not in fake_dream_redis.hashes
        assert input_bundle_key("p1") not in fake_dream_redis.store
        assert _LOCK_KEY not in fake_dream_redis.store
        row = fake_dream_db.rows["p1"]
        assert (row["cleanup_pending_at"], row["lease_token"]) == (None, None)
        assert row["status"] is DreamPassStatus.EXPIRED
        assert (await reap_expired_passes()).listed == 0

    @pytest.mark.parametrize(
        "step", ["_charge", "_unlock", "_deleted", "provider_batch_stopped"]
    )
    async def test_after_a_step_it_finished_resumes_from_the_next(
        self, mocker, fake_dream_db, fake_dream_redis, charges, step
    ):
        """The process stops right after *step* finished (a cut there, a
        deploy): the steps are ordered and idempotent, and each phase is
        charged under its own claim, so the next run finishes the cleanup
        from where it stopped. One charge in all; the lock, the state and the
        mark gone."""
        await _dead_batch_pass(fake_dream_db)
        fake_dream_db.rows["p1"].update(
            status=DreamPassStatus.EXPIRED,
            cleanup_pending_at=datetime.now(timezone.utc) - timedelta(hours=1),
        )
        fake_dream_redis.store[_LOCK_KEY] = "dead-token"
        finished = getattr(cleanup_mod, step)

        async def stops_after(*args, **kwargs):
            await finished(*args, **kwargs)
            raise asyncio.CancelledError(f"the process stopped after {step}")

        mocker.patch.object(cleanup_mod, step, stops_after)
        with pytest.raises(asyncio.CancelledError):
            await reap_expired_passes()
        assert fake_dream_db.rows["p1"]["cleanup_pending_at"] is not None

        mocker.patch.object(cleanup_mod, step, finished)
        run = await reap_expired_passes()

        assert run.outcomes == {"cleaned": 1}
        assert _charged(charges) == ["consolidate"]
        assert state_key("p1") not in fake_dream_redis.hashes
        assert _LOCK_KEY not in fake_dream_redis.store
        assert fake_dream_db.rows["p1"]["cleanup_pending_at"] is None

    async def test_by_the_budget_after_the_close_is_resumed_next_run(
        self, mocker, fake_dream_db, fake_dream_redis, provider_cancel, charges
    ):
        """Codex's case: the budget runs out while the provider cancel of a
        row the run just closed hangs. The cancel is the cleanup's last step,
        so the landed phase was charged and the state deleted before it; the
        row keeps its mark, and the next run stops the batch, charging
        nothing more."""
        _scale_the_budget(mocker, budget=0.3, release=0.05)
        await _dead_batch_pass(fake_dream_db)

        async def never_answers(**_kwargs) -> bool:
            await asyncio.Event().wait()
            return True

        provider_cancel.side_effect = never_answers

        first = await asyncio.wait_for(reap_expired_passes(), 5)

        assert first.outcomes == {"out_of_budget": 1}
        assert fake_dream_db.rows["p1"]["status"] is DreamPassStatus.EXPIRED
        assert fake_dream_db.rows["p1"]["cleanup_pending_at"] is not None
        assert _charged(charges) == ["consolidate"]
        assert state_key("p1") not in fake_dream_redis.hashes

        provider_cancel.side_effect = None
        second = await reap_expired_passes()

        assert second.outcomes == {"cleaned": 1}
        assert _charged(charges) == ["consolidate"]
        assert provider_cancel.await_count == 2
        assert fake_dream_db.rows["p1"]["cleanup_pending_at"] is None


class TestAnUnattributedPass:
    @pytest.mark.parametrize(
        "status", [DreamPassStatus.ERRORED, DreamPassStatus.CANCELLED]
    )
    async def test_is_cleaned_up_without_a_charge(
        self, fake_dream_db, fake_dream_redis, charges, status
    ):
        """A batch pass whose row carries no usage attribution (#15208: one
        written before the row kept it, or whose capture failed) closed, and
        left its cleanup to the reaper, however it closed: the reaper does
        it, the lock and the state gone, but charges none of its phases, the
        one that landed included, under no attribution of its own either."""
        await _dead_batch_pass(fake_dream_db)
        fake_dream_db.rows["p1"].update(
            status=status,
            cost_context=None,
            cleanup_pending_at=datetime.now(timezone.utc) - timedelta(hours=1),
        )
        fake_dream_redis.store[_LOCK_KEY] = "dead-token"

        run = await reap_expired_passes()

        assert run.outcomes == {"cleaned": 1}
        charges.assert_not_awaited()
        assert state_key("p1") not in fake_dream_redis.hashes
        assert _LOCK_KEY not in fake_dream_redis.store
        assert fake_dream_db.rows["p1"]["cleanup_pending_at"] is None


class TestTheListing:
    async def test_lapsed_passes_and_pending_cleanups_take_turns_within_the_cap(
        self, mocker, fake_dream_db
    ):
        """The oldest lapse, then the pending cleanup: the newer lapse is past
        the cap and waits for the next run."""
        mocker.patch.object(reaper_mod, "REAPER_ROW_LIMIT", 2)
        for pass_id, lapsed_hours in (("new", 1), ("old", 5)):
            _seed(
                fake_dream_db,
                pass_id,
                route=DreamPassRoute.SYNC,
                lapsed=lapsed_hours * 3600,
            )
        _seed(
            fake_dream_db,
            "closed",
            route=DreamPassRoute.SYNC,
            status=DreamPassStatus.EXPIRED,
            cleanup_pending_at=datetime.now(timezone.utc) - timedelta(minutes=10),
        )

        run = await reap_expired_passes()

        assert (run.listed, run.outcomes) == (2, {"cleaned": 1, "expired": 1})
        statuses = {pid: row["status"] for pid, row in fake_dream_db.rows.items()}
        assert statuses["old"] is DreamPassStatus.EXPIRED
        assert statuses["new"] is DreamPassStatus.RUNNING
        assert fake_dream_db.rows["closed"]["cleanup_pending_at"] is None

    async def test_cleanups_that_keep_hanging_do_not_keep_a_lapsed_pass_waiting(
        self, mocker, fake_dream_db, provider_cancel
    ):
        """Three closed rows whose batch cancel never answers would take every
        run if the pending cleanups came first, and a dead pass would never
        be closed and charged before its batch state lapsed. It takes its
        turn ahead of them."""
        _scale_the_budget(mocker, budget=0.5, release=0.05)
        for pass_id in ("stuck1", "stuck2", "stuck3"):
            _seed(
                fake_dream_db,
                pass_id,
                route=DreamPassRoute.ANTHROPIC_BATCH,
                status=DreamPassStatus.EXPIRED,
                provider_batch_id=f"b-{pass_id}",
                cleanup_pending_at=datetime.now(timezone.utc) - timedelta(minutes=10),
            )
        _seed(fake_dream_db, "lapsed", route=DreamPassRoute.SYNC)

        async def never_answers(**_kwargs) -> bool:
            await asyncio.Event().wait()
            return True

        provider_cancel.side_effect = never_answers

        run = await asyncio.wait_for(reap_expired_passes(), 5)

        assert run.outcomes == {"expired": 1, "out_of_budget": 3}
        assert fake_dream_db.rows["lapsed"]["status"] is DreamPassStatus.EXPIRED
        assert fake_dream_db.rows["lapsed"]["cleanup_pending_at"] is None

    async def test_a_cleanup_left_unfinished_goes_behind_the_others(
        self, mocker, fake_dream_db, provider_cancel, batch_status
    ):
        """One row a run: the cleanup whose batch will not stop is tried first,
        left marked and put behind the other pending cleanup, which the next
        run reaches instead of trying the same row again."""
        mocker.patch.object(reaper_mod, "REAPER_ROW_LIMIT", 1)
        now = datetime.now(timezone.utc)
        for pass_id, written_minutes_ago in (("stuck", 30), ("waiting", 20)):
            _seed(
                fake_dream_db,
                pass_id,
                route=DreamPassRoute.ANTHROPIC_BATCH,
                status=DreamPassStatus.EXPIRED,
                provider_batch_id=f"b-{pass_id}",
                cleanup_pending_at=now - timedelta(minutes=40),
            )
            fake_dream_db.rows[pass_id]["updated_at"] = now - timedelta(
                minutes=written_minutes_ago
            )

        async def refuses_the_stuck_one(*, provider_batch_id: str, **_kwargs) -> bool:
            return provider_batch_id != "b-stuck"

        provider_cancel.side_effect = refuses_the_stuck_one
        batch_status.return_value = "in_progress"

        first = await reap_expired_passes()
        second = await reap_expired_passes()

        assert (first.outcomes, second.outcomes) == ({"retry": 1}, {"cleaned": 1})
        assert fake_dream_db.rows["waiting"]["cleanup_pending_at"] is None
        assert fake_dream_db.rows["stuck"]["cleanup_pending_at"] is not None
        assert fake_dream_db.rows["stuck"]["status"] is DreamPassStatus.EXPIRED

    async def test_a_cleanup_the_budget_cuts_off_goes_behind_the_others(
        self, mocker, fake_dream_db
    ):
        """The oldest pending cleanup's state read never answers, so the
        budget cuts its attempt off every time; it was moved behind the other
        before it was tried, so a later run reaches the other. The reaper runs
        until the other's mark is cleared, however many runs that takes."""
        _scale_the_budget(mocker, budget=0.15, release=0.01)
        now = datetime.now(timezone.utc)
        for pass_id, written_minutes_ago in (("stuck", 60), ("waiting", 30)):
            _seed(
                fake_dream_db,
                pass_id,
                route=DreamPassRoute.SYNC,
                status=DreamPassStatus.EXPIRED,
                cleanup_pending_at=now - timedelta(hours=1),
            )
            fake_dream_db.rows[pass_id]["updated_at"] = now - timedelta(
                minutes=written_minutes_ago
            )
        tried = _hang_the_state_read_of(mocker, "stuck")
        waiting = fake_dream_db.rows["waiting"]

        await _reap_until(lambda: waiting["cleanup_pending_at"] is None)

        assert tried[:2] == ["stuck", "waiting"]
        assert waiting["cleanup_pending_at"] is None

    async def test_lapsing_passes_leave_the_pending_cleanups_their_share(
        self, mocker, fake_dream_db
    ):
        """Every run a new pass lapses whose cleanup never answers. It gets its
        share of the run's time and no more: the pending cleanup gets the
        rest, every run, instead of waiting behind the next lapsed pass. The
        rest is half of 1.5 s, for work that takes milliseconds, so a loaded
        runner still fits it in the first run."""
        _scale_the_budget(mocker, budget=1.5, release=0.01)
        _seed(
            fake_dream_db,
            "waiting",
            route=DreamPassRoute.SYNC,
            status=DreamPassStatus.EXPIRED,
            cleanup_pending_at=datetime.now(timezone.utc) - timedelta(hours=1),
        )
        tried = _hang_the_state_read_of(mocker, "lapsed0", "lapsed1", "lapsed2")

        for index in range(3):
            _seed(fake_dream_db, f"lapsed{index}", route=DreamPassRoute.SYNC)
            await asyncio.wait_for(reap_expired_passes(), 5)

        assert tried[:2] == ["lapsed0", "waiting"]
        assert fake_dream_db.rows["waiting"]["cleanup_pending_at"] is None
        assert all(
            fake_dream_db.rows[f"lapsed{index}"]["status"] is DreamPassStatus.EXPIRED
            for index in range(3)
        )

    def test_slow_calls_within_their_deadlines_leave_both_kinds_their_share(
        self, mocker, fake_dream_db, provider_cancel, batch_status
    ):
        """Scaled to a hundredth: every listing, close, clear of a mark,
        provider cancel and status read takes 9 s of a 10 s deadline. Each
        run's lapsed pass spends its own half of the budget; the pending
        cleanup is still reached. On a controlled clock, so a runner that
        holds the loop cannot push a call past its deadline."""
        _scale_the_budget(mocker, budget=0.6, release=0.02, reserve=0.15)
        mocker.patch.object(store_mod, "RECORD_WRITE_TIMEOUT_SECONDS", 0.1)
        mocker.patch.object(provider_batch_mod, "PROVIDER_CANCEL_TIMEOUT_SECONDS", 0.1)
        for name in (
            "read_expired_passes",
            "read_pending_cleanups",
            "write_stop",
            "record_cleanup_finished",
        ):
            mocker.patch.object(reaper_mod, name, _slowed(getattr(reaper_mod, name)))

        async def refuses_slowly(**_kwargs) -> bool:
            await asyncio.sleep(0.09)
            return False

        async def still_running(**_kwargs) -> str:
            await asyncio.sleep(0.09)
            return "in_progress"

        provider_cancel.side_effect = refuses_slowly
        batch_status.side_effect = still_running
        _seed(
            fake_dream_db,
            "waiting",
            route=DreamPassRoute.SYNC,
            status=DreamPassStatus.EXPIRED,
            cleanup_pending_at=datetime.now(timezone.utc) - timedelta(hours=1),
        )

        for index in range(3):
            _seed(
                fake_dream_db,
                f"lapsed{index}",
                route=DreamPassRoute.ANTHROPIC_BATCH,
                status=DreamPassStatus.SUBMITTED,
                provider_batch_id=f"b-{index}",
            )
            run_on_a_controlled_clock(asyncio.wait_for(reap_expired_passes(), 5))

        assert fake_dream_db.rows["waiting"]["cleanup_pending_at"] is None
        assert fake_dream_db.rows["lapsed0"]["status"] is DreamPassStatus.EXPIRED


class TestTheBudget:
    async def test_bounds_the_release_of_the_reapers_hold_too(
        self, mocker, fake_dream_db, fake_dream_redis, provider_cancel, caplog
    ):
        """The budget cuts a row whose provider cancel hangs, and the release
        of the scope the reaper held hangs too: the run still ends at its
        budget, and the hold is left to lapse on its own TTL."""
        _scale_the_budget(mocker, budget=0.4, release=0.1)
        await _dead_batch_pass(fake_dream_db)

        async def never_answers(**_kwargs) -> bool:
            await asyncio.Event().wait()
            return True

        provider_cancel.side_effect = never_answers
        _hang_the_release_of_the_hold(mocker)

        with caplog.at_level(logging.WARNING):
            reaping = asyncio.create_task(reap_expired_passes())
            try:
                await asyncio.wait({reaping}, timeout=_HANG_SECONDS)
                # A run held by either hang never ends.
                assert reaping.done(), "the run outlasted its budget"
            finally:
                reaping.cancel()
                await asyncio.gather(reaping, return_exceptions=True)
        assert reaping.result().outcomes == {"out_of_budget": 1}
        assert fake_dream_redis.store[_LOCK_KEY].startswith("reaper:")
        assert "could not give back scope" in caplog.text

    async def test_lets_a_release_it_cuts_into_finish(
        self, mocker, fake_dream_db, fake_dream_redis
    ):
        """The row finishes, and the budget runs out while the reaper gives
        its hold back: the release is finished all the same, inside its own
        bound, so the scope is not left held."""
        _scale_the_budget(mocker, budget=0.35, release=0.3)
        _seed(fake_dream_db, "s1", route=DreamPassRoute.SYNC)
        release = reaper_mod.release_dream_lock

        async def slow_for_the_hold(scope, token: str | None) -> None:
            if token is not None and token.startswith("reaper:"):
                await asyncio.sleep(0.15)
            await release(scope, token)

        mocker.patch.object(reaper_mod, "release_dream_lock", slow_for_the_hold)

        run = await asyncio.wait_for(reap_expired_passes(), 5)

        assert run.outcomes == {"expired": 1}
        assert _LOCK_KEY not in fake_dream_redis.store

    async def test_runs_from_before_the_listing(self, mocker, fake_dream_db):
        """A slow listing spends the budget too: with less than a row's
        reserve left once the rows are in, none is started."""
        _scale_the_budget(mocker, budget=1.0, release=0.1, reserve=0.5)
        _seed(fake_dream_db, "s1", route=DreamPassRoute.SYNC)
        list_pending = reaper_mod.read_pending_cleanups

        async def slow_listing(**kwargs):
            await asyncio.sleep(0.5)
            return await list_pending(**kwargs)

        mocker.patch.object(reaper_mod, "read_pending_cleanups", slow_listing)

        run = await reap_expired_passes()

        assert run.outcomes == {"out_of_budget": 1}
        assert fake_dream_db.rows["s1"]["status"] is DreamPassStatus.RUNNING


class TestATokenlessRow:
    """A marked row that kept no lease token (one written before leases, say):
    its pass's lock cannot be released by compare-and-delete, and a lock the
    reaper cannot match to a pass is never deleted."""

    async def test_whose_scope_lock_is_gone_is_cleaned(
        self, fake_dream_db, fake_dream_redis, charges
    ):
        await _tokenless_marked_row(fake_dream_db)

        run = await reap_expired_passes()

        assert run.outcomes == {"cleaned": 1}
        assert _charged(charges) == ["consolidate"]
        assert fake_dream_db.rows["p1"]["cleanup_pending_at"] is None

    async def test_whose_scope_lock_another_open_pass_holds_leaves_that_lock(
        self, fake_dream_db, fake_dream_redis
    ):
        """The lock is the newer pass's by the token its open row keeps: not
        the tokenless pass's, so its unlock is done and the lock untouched."""
        await _tokenless_marked_row(fake_dream_db)
        _seed(
            fake_dream_db,
            "newer",
            route=DreamPassRoute.SYNC,
            lapsed=-600,
            lease_token="newer-token",
        )
        fake_dream_redis.store[_LOCK_KEY] = "newer-token"

        run = await reap_expired_passes()

        assert run.outcomes == {"cleaned": 1}
        assert fake_dream_redis.store[_LOCK_KEY] == "newer-token"
        assert fake_dream_db.rows["p1"]["cleanup_pending_at"] is None
        assert fake_dream_db.rows["newer"]["status"] is DreamPassStatus.RUNNING

    async def test_whose_scope_lock_no_open_pass_keeps_waits_for_it_to_lapse(
        self, fake_dream_db, fake_dream_redis, charges, caplog
    ):
        """Maybe the pass's own lock: left alone, the row retried every run
        until the lock lapses on its TTL, then cleaned; charged once."""
        await _tokenless_marked_row(fake_dream_db)
        fake_dream_redis.store[_LOCK_KEY] = "whose-token"

        with caplog.at_level(logging.WARNING):
            first = await reap_expired_passes()

        assert first.outcomes == {"retry": 1}
        assert "cleanup unfinished at unlock; listed again" in caplog.text
        assert fake_dream_redis.store[_LOCK_KEY] == "whose-token"
        assert fake_dream_db.rows["p1"]["cleanup_pending_at"] is not None

        del fake_dream_redis.store[_LOCK_KEY]
        second = await reap_expired_passes()

        assert second.outcomes == {"cleaned": 1}
        assert _charged(charges) == ["consolidate"]

    async def test_whose_scope_lock_cannot_be_read_is_retried(
        self, monkeypatch, fake_dream_db, fake_dream_redis
    ):
        await _tokenless_marked_row(fake_dream_db)
        read = fake_dream_redis.get

        async def lock_read_down(key: str):
            if key == _LOCK_KEY:
                raise ConnectionError("redis down at the lock read")
            return await read(key)

        monkeypatch.setattr(fake_dream_redis, "get", lock_read_down)
        first = await reap_expired_passes()
        monkeypatch.setattr(fake_dream_redis, "get", read)
        second = await reap_expired_passes()

        assert (first.outcomes, second.outcomes) == ({"retry": 1}, {"cleaned": 1})


async def test_every_row_gets_its_own_line(mocker, fake_dream_db, caplog):
    """Expired and moved at INFO; failed, and each row the budget did not
    reach, at WARNING; then the counts."""
    for pass_id in ("s1", "s2", "s3"):
        _seed(fake_dream_db, pass_id, route=DreamPassRoute.SYNC)
    write_stop = reaper_mod.write_stop

    async def down_for_s1_and_then_out_of_time(pass_id, update):
        if pass_id == "s1":
            raise TimeoutError("dream pass database stalled")
        mocker.patch.object(reaper_mod, "ROW_RESERVE_SECONDS", 10_000)
        return await write_stop(pass_id, update)

    mocker.patch.object(reaper_mod, "write_stop", down_for_s1_and_then_out_of_time)

    with caplog.at_level(logging.INFO):
        run = await reap_expired_passes()

    assert run.outcomes == {"expired": 1, "failed": 1, "out_of_budget": 1}
    lines = {(r.levelname, r.getMessage().split(";")[0]) for r in caplog.records}
    assert ("WARNING", "Dream pass reaper: pass s1 failed") in lines
    assert any(
        level == "INFO" and message.startswith("Dream pass reaper: pass s2 expired")
        for level, message in lines
    )
    assert (
        "WARNING",
        "Dream pass reaper: pass s3 not finished within the budget",
    ) in lines
    assert "Dream pass reaper: 3 listed; expired=1, failed=1, out_of_budget=1" in (
        caplog.text
    )


def _fail_once(mocker, module, step: str) -> None:
    """Make *step*, as *module* calls it, raise the first time it is called,
    as a run cut short there would stop, and work as before after that."""
    real = getattr(module, step)
    calls = 0

    async def once(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ConnectionError(f"cut short at {step}")
        return await real(*args, **kwargs)

    mocker.patch.object(module, step, once)


def _hang_the_state_read_of(mocker, *hanging: str) -> list[str]:
    """Make the cleanup's state read never answer for the *hanging* passes,
    and answer empty for the rest; returns the passes it was asked for, in
    order."""
    tried: list[str] = []

    async def read_state(pass_id: str) -> dict:
        tried.append(pass_id)
        if pass_id in hanging:
            await asyncio.Event().wait()
        return {}

    mocker.patch.object(cleanup_mod, "read_state", read_state)
    return tried


def _slowed(call):
    """*call*, taking 9 s scaled to a hundredth first."""

    async def slowed(*args, **kwargs):
        await asyncio.sleep(0.09)
        return await call(*args, **kwargs)

    return slowed


def _scale_the_budget(
    mocker, *, budget: float, release: float, reserve: float = 0.01
) -> None:
    mocker.patch.object(reaper_mod, "REAPER_BUDGET_SECONDS", budget)
    mocker.patch.object(reaper_mod, "RELEASE_TIMEOUT_SECONDS", release)
    mocker.patch.object(reaper_mod, "ROW_RESERVE_SECONDS", reserve)
    mocker.patch(
        "backend.copilot.dream.provider_batch.PROVIDER_CANCEL_TIMEOUT_SECONDS", 30
    )


async def _reap_until(done: Callable[[], bool], *, guard: float = 5) -> None:
    """Run the reaper until *done*, ``_MOST_RUNS`` times at most, each run
    under a *guard* only a hang would reach, and fail if *done* still isn't.
    A loaded runner fits fewer rows in a run, so a test that scales the
    budget down checks the order the rows are tried in, not how many runs
    that took."""
    for _ in range(_MOST_RUNS):
        if done():
            return
        await asyncio.wait_for(reap_expired_passes(), guard)
    assert done(), f"condition not reached in {_MOST_RUNS} runs"


def _hang_the_release_of_the_hold(mocker) -> None:
    """Only the compare-and-delete of the reaper's own hold never answers."""
    release = reaper_mod.release_dream_lock

    async def hangs_for_the_hold(scope, token: str | None) -> None:
        if token is not None and token.startswith("reaper:"):
            await asyncio.Event().wait()
        await release(scope, token)

    mocker.patch.object(reaper_mod, "release_dream_lock", hangs_for_the_hold)


async def _tokenless_marked_row(fake_dream_db) -> None:
    """Dead batch pass p1, consolidate landed, its row closed EXPIRED and
    marked for its cleanup an hour ago, without a lease token."""
    await _dead_batch_pass(fake_dream_db)
    fake_dream_db.rows["p1"].update(
        status=DreamPassStatus.EXPIRED,
        cleanup_pending_at=datetime.now(timezone.utc) - timedelta(hours=1),
        lease_token=None,
    )
