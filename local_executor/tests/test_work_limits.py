"""The limits on commands: a line to wait in, which every computer has, and a
ceiling on the processor's load, which the owner sets. Neither touches work
that runs."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest

from autogpt_local_executor import local_state
from autogpt_local_executor.config import ShimConfig
from autogpt_local_executor.work_limits import CpuLoad, WorkLimits


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _load(values: list[float | None], clock: _Clock | None = None) -> CpuLoad:
    """A load that reads `values` one by one (the last one for good)."""
    clock = clock or _Clock()
    readings = list(values)

    def average() -> float | None:
        return readings.pop(0) if len(readings) > 1 else readings[0]

    return CpuLoad(counters=lambda: None, average=average, clock=clock)


class _Fixed:
    """A load that says whatever it is set to."""

    def __init__(self, value: float | None) -> None:
        self.value = value

    def percent(self) -> float | None:
        return self.value


def _limits(limit: int = 1, **kwargs) -> WorkLimits:
    load = kwargs.pop("load", None)
    limits = WorkLimits(limit, poll_seconds=0.01, **kwargs)
    if load is not None:
        limits._load = load
    return limits


# --- what a computer does unless its owner says otherwise ------------------


def test_a_command_waits_for_its_turn_by_default_and_the_load_holds_none() -> None:
    config = ShimConfig()
    assert config.max_concurrent_commands == 4
    assert config.command_wait_seconds == 30
    assert config.max_cpu_percent is None


@pytest.mark.parametrize("value", [0, 101, -5])
def test_the_load_limit_is_a_percentage(value: int) -> None:
    with pytest.raises(ValueError):
        ShimConfig.model_validate({"max_cpu_percent": value})


@pytest.mark.parametrize("value", [-1, 301, float("inf"), float("nan")])
def test_the_wait_is_bounded(value: float) -> None:
    with pytest.raises(ValueError):
        ShimConfig.model_validate({"command_wait_seconds": value})


@pytest.mark.asyncio
async def test_with_no_wait_a_command_over_the_limit_is_turned_away_at_once() -> None:
    limits = _limits(1)
    assert await limits.acquire() is None
    turned = await limits.acquire()
    assert turned is not None and turned.reason == "commands"
    assert limits.running == 1 and limits.waiting == 0


# --- the fixed limit and its line ------------------------------------------


@pytest.mark.asyncio
async def test_never_more_than_the_limit_runs_and_the_rest_wait_in_order() -> None:
    limits = _limits(2, wait_seconds=5)
    started: list[int] = []
    running_now = 0
    peak = 0
    release = asyncio.Event()

    async def command(n: int) -> None:
        nonlocal running_now, peak
        assert await limits.acquire() is None
        started.append(n)
        running_now += 1
        peak = max(peak, running_now)
        await release.wait()
        running_now -= 1
        limits.release()

    tasks = []
    for n in range(5):
        tasks.append(asyncio.create_task(command(n)))
        await asyncio.sleep(0)  # let each one take its place in the line
    await asyncio.sleep(0.05)
    assert started == [0, 1] and limits.waiting == 3
    release.set()
    await asyncio.gather(*tasks)
    assert started == [0, 1, 2, 3, 4]
    assert peak == 2
    assert limits.running == 0 and limits.waiting == 0


@pytest.mark.asyncio
async def test_a_command_that_waits_too_long_is_turned_away_with_a_reason() -> None:
    limits = _limits(1, wait_seconds=0.05)
    assert await limits.acquire() is None
    turned = await limits.acquire()
    assert turned is not None
    assert turned.reason == "commands"
    assert "already running as many commands" in turned.message
    assert limits.waiting == 0
    limits.release()
    assert await limits.acquire() is None  # and the place is not lost


@pytest.mark.asyncio
async def test_a_place_that_comes_as_the_wait_ends_is_the_commands() -> None:
    """The loop is held up past both, so the place is handed over and the wait
    ends in one step of it. Turned away then, the command would leave with a
    place that nobody gives back."""
    limits = _limits(1, wait_seconds=0.1)
    assert await limits.acquire() is None
    loop = asyncio.get_running_loop()
    before = loop.time()
    waiting = asyncio.create_task(limits.acquire())
    await asyncio.sleep(0)
    # Due before the wait's end, however late the loop comes to either.
    loop.call_at(before, limits.release)
    time.sleep(0.2)

    assert await asyncio.wait_for(waiting, 30) is None
    assert (limits.running, limits.waiting) == (1, 0)


@pytest.mark.asyncio
async def test_a_cancelled_waiter_leaves_the_line_and_loses_no_place() -> None:
    limits = _limits(1, wait_seconds=5)
    assert await limits.acquire() is None
    waiter = asyncio.create_task(limits.acquire())
    await asyncio.sleep(0.02)
    assert limits.waiting == 1
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    assert limits.waiting == 0
    limits.release()
    assert limits.running == 0
    assert await limits.acquire() is None


@pytest.mark.asyncio
async def test_lowering_the_limit_does_not_end_running_commands() -> None:
    limits = _limits(3, wait_seconds=0.05)
    for _ in range(3):
        assert await limits.acquire() is None
    limits.set_limit(1)
    assert limits.running == 3  # nothing was stopped
    turned = await limits.acquire()
    assert turned is not None
    for _ in range(3):
        limits.release()
    assert await limits.acquire() is None


@pytest.mark.asyncio
async def test_raising_the_limit_starts_those_that_wait() -> None:
    limits = _limits(1, wait_seconds=300)
    assert await limits.acquire() is None
    waiting = asyncio.gather(*(limits.acquire() for _ in range(3)))
    await asyncio.sleep(0.02)
    assert limits.waiting == 3
    limits.set_limit(4)
    assert await asyncio.wait_for(waiting, 30) == [None] * 3
    assert limits.running == 4


# --- the load limit ----------------------------------------------------------


@pytest.mark.asyncio
async def test_no_new_command_starts_while_the_load_is_over_the_limit() -> None:
    load = _Fixed(95)
    limits = _limits(4, wait_seconds=0.05, max_cpu_percent=80, load=load)
    turned = await limits.acquire()
    assert turned is not None and turned.reason == "load"
    assert "over 80%" in turned.message and "95%" in turned.message
    assert limits.running == 0  # the place it took is given back


@pytest.mark.asyncio
async def test_a_command_waiting_for_the_load_starts_when_it_drops() -> None:
    load = _Fixed(95)
    limits = _limits(4, wait_seconds=5, max_cpu_percent=80, load=load)
    waiting = asyncio.create_task(limits.acquire())
    await asyncio.sleep(0.05)
    assert not waiting.done() and limits.waiting == 1
    load.value = 40
    assert await asyncio.wait_for(waiting, 2) is None
    assert limits.running == 1 and limits.waiting == 0


@pytest.mark.asyncio
async def test_a_load_exactly_at_the_limit_does_not_hold_a_command() -> None:
    limits = _limits(4, max_cpu_percent=80, load=_Fixed(80))
    assert await limits.acquire() is None


@pytest.mark.asyncio
async def test_both_limits_must_be_met() -> None:
    load = _Fixed(10)
    limits = _limits(1, wait_seconds=0.05, max_cpu_percent=80, load=load)
    assert await limits.acquire() is None
    turned = await limits.acquire()  # load is fine, but the place is taken
    assert turned is not None and turned.reason == "commands"
    limits.release()
    load.value = 99
    turned = await limits.acquire()  # a place is free, but the load is not
    assert turned is not None and turned.reason == "load"


@pytest.mark.asyncio
async def test_running_commands_are_not_touched_when_the_load_rises() -> None:
    load = _Fixed(10)
    limits = _limits(4, wait_seconds=0.05, max_cpu_percent=80, load=load)
    assert await limits.acquire() is None
    load.value = 100
    assert limits.running == 1
    limits.release()
    assert limits.running == 0


@pytest.mark.asyncio
async def test_a_load_that_cannot_be_read_holds_nothing_back() -> None:
    limits = _limits(4, max_cpu_percent=50, load=_Fixed(None))
    assert await limits.acquire() is None


@pytest.mark.asyncio
async def test_no_load_limit_never_reads_the_load() -> None:
    class Unread:
        def percent(self) -> float:
            raise AssertionError("read")

    limits = _limits(4, load=Unread())
    assert await limits.acquire() is None
    assert limits.snapshot() == (1, 0, None)


@pytest.mark.asyncio
async def test_a_command_waiting_for_the_load_is_not_counted_as_running() -> None:
    load = _Fixed(95)
    limits = _limits(4, wait_seconds=5, max_cpu_percent=80, load=load)
    waiting = asyncio.create_task(limits.acquire())
    await asyncio.sleep(0.05)
    assert limits.snapshot() == (0, 1, 95)
    load.value = 10
    assert await asyncio.wait_for(waiting, 2) is None
    assert limits.snapshot() == (1, 0, 10)


@pytest.mark.asyncio
async def test_a_command_cancelled_while_waiting_for_the_load_gives_its_place_back() -> None:
    load = _Fixed(95)
    limits = _limits(1, wait_seconds=5, max_cpu_percent=80, load=load)
    waiting = asyncio.create_task(limits.acquire())
    await asyncio.sleep(0.05)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    assert limits.running == 0 and limits.waiting == 0
    load.value = 10
    assert await limits.acquire() is None  # the only place is free again


@pytest.mark.asyncio
async def test_commands_start_in_the_order_they_came_through_the_load_wait() -> None:
    load = _Fixed(95)
    limits = _limits(2, wait_seconds=5, max_cpu_percent=80, load=load)
    started: list[str] = []

    async def command(name: str) -> None:
        assert await limits.acquire() is None
        started.append(name)

    first = asyncio.create_task(command("a"))
    await asyncio.sleep(0.02)
    second = asyncio.create_task(command("b"))
    await asyncio.sleep(0.02)
    assert started == []
    load.value = 10
    await asyncio.wait_for(asyncio.gather(first, second), 2)
    assert started == ["a", "b"]


@pytest.mark.asyncio
async def test_a_granted_waiter_is_not_overtaken_by_a_later_spare_slot() -> None:
    """A place granted to an earlier waiter must keep that waiter's place in
    the load line, even if a later command takes a spare slot first."""
    load = _Fixed(10)
    limits = _limits(2, wait_seconds=5, max_cpu_percent=80, load=load)
    assert await limits.acquire() is None
    assert await limits.acquire() is None
    load.value = 95
    started: list[str] = []

    async def command(name: str) -> None:
        assert await limits.acquire() is None
        started.append(name)

    first = asyncio.create_task(command("a"))
    await asyncio.sleep(0.02)
    # "c" is made before the places are given back, so it runs before "a"
    # wakes and reaches the load line first: only the sorted insert keeps "a"
    # ahead of it.
    second = asyncio.create_task(command("c"))
    limits.release()
    limits.release()
    await asyncio.sleep(0.02)
    assert started == []
    load.value = 10
    await asyncio.wait_for(asyncio.gather(first, second), 2)
    assert started == ["a", "c"]
    limits.release()
    limits.release()


@pytest.mark.asyncio
async def test_a_backlog_is_let_through_a_poll_apart_when_the_load_is_just_under_the_cap() -> None:
    """The reading that lets one command through can't see it yet, so the
    commands behind it must not all start on that same reading."""
    limits = WorkLimits(6, wait_seconds=5, max_cpu_percent=80, poll_seconds=0.05)
    limits._load = _Fixed(79)
    started: list[float] = []

    async def command() -> None:
        assert await limits.acquire() is None
        started.append(asyncio.get_running_loop().time())

    await asyncio.wait_for(asyncio.gather(*(command() for _ in range(4))), 5)
    gaps = [later - earlier for earlier, later in zip(started, started[1:])]
    assert all(gap >= 0.04 for gap in gaps), gaps


@pytest.mark.asyncio
@pytest.mark.parametrize("load", [5, None], ids=["idle", "can't be read"])
async def test_commands_start_together_while_the_processor_has_room(load: int | None) -> None:
    """The poll here is longer than the test may take, so one that is held for
    it fails: on an idle computer nobody waits, whoever started just before."""
    limits = WorkLimits(10, wait_seconds=300, max_cpu_percent=80, poll_seconds=120)
    limits._load = _Fixed(load)
    together = asyncio.gather(*(limits.acquire() for _ in range(4)))
    assert await asyncio.wait_for(together, 30) == [None] * 4
    assert await asyncio.wait_for(limits.acquire(max_wait=1), 30) is None


@pytest.mark.asyncio
async def test_a_backlog_that_finds_room_again_is_not_held_after_its_first_start() -> None:
    """Near the limit commands start one at a time; once the load has dropped,
    the rest of them start together."""
    poll = 0.2
    load = _Fixed(79)
    limits = WorkLimits(10, wait_seconds=300, max_cpu_percent=80, poll_seconds=poll)
    limits._load = load
    started: list[float] = []

    async def command() -> None:
        assert await limits.acquire() is None
        started.append(asyncio.get_running_loop().time())
        # One that were held a poll by this start wouldn't start in time.
        limits._poll = 600

    before = asyncio.get_running_loop().time()
    assert await limits.acquire() is None
    load.value = 5
    await asyncio.wait_for(asyncio.gather(*(command() for _ in range(3))), 30)

    # The first start, near the limit, did hold them all for one.
    assert started[0] - before > poll / 2


@pytest.mark.asyncio
async def test_a_command_that_will_not_wait_does_not_wait_for_a_poll() -> None:
    limits = WorkLimits(4, wait_seconds=0, max_cpu_percent=80, poll_seconds=5)
    limits._load = _Fixed(10)
    assert await limits.acquire() is None
    assert await asyncio.wait_for(limits.acquire(), 1) is None


def test_the_load_is_stale_until_a_reading_after_invalidate_is_usable() -> None:
    clock = _Clock()
    samples = iter([(0.0, 0.0), (10.0, 100.0), (10.0, 100.0), (60.0, 200.0)])
    load = CpuLoad(counters=lambda: next(samples), average=lambda: None, clock=clock)
    load.percent()  # the first sample has nothing to compare with
    clock.now += 1
    assert load.percent() == pytest.approx(10.0)
    load.invalidate()
    assert load.stale
    clock.now += 1
    load.percent()  # the counters did not advance: not a reading
    assert load.stale
    clock.now += 1
    assert load.percent() == pytest.approx(30.0)
    assert not load.stale


def test_invalidate_before_the_second_sample_does_not_warn_the_load_is_unreadable(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = _Clock()
    samples = iter([(0.0, 0.0), (0.0, 0.0), (5.0, 50.0)])
    load = CpuLoad(counters=lambda: next(samples), average=lambda: None, clock=clock)
    assert load.percent() is None  # first sample, Windows has no average
    load.invalidate()
    clock.now += 1
    assert load.percent() is None  # the counters have not moved yet
    assert "can't be read" not in caplog.text
    clock.now += 1
    assert load.percent() == pytest.approx(10.0)


@pytest.mark.asyncio
async def test_a_later_command_is_told_about_the_load_when_places_are_held_for_it() -> None:
    load = _Fixed(95)
    limits = _limits(1, wait_seconds=5, max_cpu_percent=80, load=load)
    waiting = asyncio.create_task(limits.acquire())
    await asyncio.sleep(0.02)
    turned = await limits.acquire(max_wait=0.05)
    assert turned is not None and turned.reason == "load"
    load.value = 10
    assert await asyncio.wait_for(waiting, 2) is None
    limits.release()


@pytest.mark.asyncio
async def test_two_commands_the_load_allows_start_together() -> None:
    limits = _limits(2, wait_seconds=5, max_cpu_percent=80, load=_Fixed(10))
    results = await asyncio.wait_for(asyncio.gather(limits.acquire(), limits.acquire()), 1)
    assert results == [None, None]
    assert limits.running == 2


@pytest.mark.asyncio
async def test_the_callers_deadline_caps_the_owners_wait() -> None:
    limits = _limits(1, wait_seconds=60)
    assert await limits.acquire() is None
    started = asyncio.get_running_loop().time()
    turned = await limits.acquire(max_wait=0.05)
    assert turned is not None and turned.reason == "commands"
    assert asyncio.get_running_loop().time() - started < 2


# --- how the load is read and smoothed ---------------------------------------


def test_load_is_the_share_of_time_between_two_readings_that_was_busy() -> None:
    clock = _Clock()
    counters = iter([(0.0, 0.0), (50.0, 100.0), (60.0, 200.0)])
    load = CpuLoad(counters=lambda: next(counters), average=lambda: None, clock=clock)
    assert load.percent() is None  # the first reading has nothing to compare with
    clock.now += 1
    assert load.percent() == 50.0
    clock.now += 1
    assert load.percent() == pytest.approx((50.0 + 10.0) / 2)  # smoothed


def test_one_short_spike_is_smoothed_out() -> None:
    clock = _Clock()
    load = _load([20, 20, 20, 100], clock)
    seen = []
    for _ in range(4):
        seen.append(load.percent())
        clock.now += 1
    assert seen[-1] == pytest.approx(40.0)  # 100 among three 20s


def test_old_readings_are_forgotten() -> None:
    clock = _Clock()
    load = _load([100, 10], clock)
    assert load.percent() == 100
    clock.now += 60
    assert load.percent() == 10


def test_a_reading_is_not_taken_twice_in_a_moment() -> None:
    clock = _Clock()
    calls = []

    def average() -> float:
        calls.append(1)
        return 30.0

    load = CpuLoad(counters=lambda: None, average=average, clock=clock)
    load.percent()
    load.percent()
    assert len(calls) == 1


def test_the_first_counters_reading_does_not_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    clock = _Clock()
    counters = iter([(0.0, 0.0), (50.0, 100.0)])
    load = CpuLoad(counters=lambda: next(counters), average=lambda: None, clock=clock)
    assert load.percent() is None
    assert not any("can't be read" in r.message for r in caplog.records)
    clock.now += 1
    assert load.percent() == 50.0


def test_an_unreadable_load_is_none_and_said_once(caplog: pytest.LogCaptureFixture) -> None:
    load = _load([None])
    assert load.percent() is None
    assert load.percent() is None
    assert sum("can't be read" in r.message for r in caplog.records) == 1


# --- what the owner sees in `status` ------------------------------------------


def _state(**kwargs) -> local_state.State:
    base = dict(
        phase=local_state.CONNECTED,
        since=0.0,
        why=None,
        signed_in=True,
        computer_use=True,
        busy=False,
        last_work_at=None,
        pid=1,
        written_at=0.0,
        live=True,
    )
    base.update(kwargs)
    return local_state.State(**base)  # type: ignore[arg-type]


def test_status_says_nothing_of_work_when_there_is_none_and_no_limit() -> None:
    assert local_state.work_lines(_state()) == []


def test_status_says_what_runs_and_what_waits() -> None:
    lines = local_state.work_lines(
        _state(commands_running=2, commands_waiting=3, cpu_percent=91, max_cpu_percent=80)
    )
    assert lines == [
        "Commands: 2 running, 3 waiting",
        "Processor: 91%, new commands wait above 80%",
    ]


def test_the_state_carries_the_counts_to_a_reader(tmp_path: Path) -> None:
    state = local_state.DaemonState(tmp_path)
    state.set_command_load(2, 1, 91.4, 80)
    held = state._payload()
    (tmp_path / "status.json").write_bytes(held)
    read = local_state.read(tmp_path, runs=lambda _pid: True)
    assert read is not None
    assert (read.commands_running, read.commands_waiting) == (2, 1)
    assert (read.cpu_percent, read.max_cpu_percent) == (91, 80)


def test_a_new_count_is_written_at_once_but_a_new_load_waits_for_the_heartbeat(
    tmp_path: Path,
) -> None:
    state = local_state.DaemonState(tmp_path)
    state._changed = False
    state.set_command_load(0, 0, 50.0, 80)
    assert state._changed is False
    state.set_command_load(1, 0, 50.0, 80)
    assert state._changed is True


# --- reading the real counters -------------------------------------------------


def test_the_linux_counters_leave_idle_time_out_of_the_busy_part(
    tmp_path: Path, monkeypatch
) -> None:
    from autogpt_local_executor import work_limits

    stat = tmp_path / "stat"
    stat.write_text("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 1 2 3 4 5\n", encoding="ascii")
    real_open = open

    def fake_open(path, *args, **kwargs):
        return real_open(stat if path == "/proc/stat" else path, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    assert work_limits._linux_counters() == (150.0, 1000.0)


def test_unreadable_linux_counters_are_none(tmp_path: Path, monkeypatch) -> None:
    from autogpt_local_executor import work_limits

    stat = tmp_path / "stat"
    stat.write_text("garbage\n", encoding="ascii")
    real_open = open
    monkeypatch.setattr(
        "builtins.open",
        lambda path, *a, **k: real_open(stat if path == "/proc/stat" else path, *a, **k),
    )
    assert work_limits._linux_counters() is None


def test_this_computers_load_reads_without_error() -> None:
    value = CpuLoad().percent()
    assert value is None or 0 <= value <= 100
