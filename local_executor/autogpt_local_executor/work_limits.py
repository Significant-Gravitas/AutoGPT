"""How much work this computer takes on at once: a line for commands to wait
in, and a limit on how busy the processor may be before a new command starts.

Both are the owner's, set in the config file or the environment
(`max_concurrent_commands`, `command_wait_seconds`, `max_cpu_percent`) and
off by default, so a computer with none of them set behaves as it always did.
Work that is running is never touched: a limit only decides whether new work
starts now, waits, or is turned away with a reason.

Nothing here needs a package beyond the standard library: the processor's load
is read from /proc on Linux, from the system's own times on Windows, and from
the load average elsewhere (macOS)."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import logging
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass

logger = logging.getLogger(__name__)

# Load is the mean of the readings of the last SMOOTH_SECONDS, so one short
# spike (a compiler starting) doesn't hold every new command back.
SMOOTH_SECONDS = 5.0
# How often a command waiting for the load to drop looks again.
POLL_SECONDS = 1.0
# A reading is only taken again once the last is this old: a counter read
# twice in a moment tells nothing.
MIN_READING_GAP_SECONDS = 0.25
# From this share of the load limit on, commands start one at a time: one more
# could take the processor over the limit. Below it there is room, and
# commands that arrive together start together.
NEAR_LIMIT = 0.75

# Cumulative (busy, total) processor time, in any unit: the load is the share
# of the time between two readings that was busy.
Counters = tuple[float, float]


def _linux_counters() -> Counters | None:
    try:
        with open("/proc/stat", encoding="ascii") as stat:
            fields = stat.readline().split()
    except OSError:
        return None
    if not fields or fields[0] != "cpu":
        return None
    try:
        times = [float(field) for field in fields[1:]]
    except ValueError:
        return None
    if len(times) < 4:
        return None
    idle = times[3] + (times[4] if len(times) > 4 else 0.0)  # idle + iowait
    # guest time is already inside user and nice
    total = sum(times[:8])
    return total - idle, total


def _windows_counters() -> Counters | None:
    import ctypes
    from ctypes import wintypes

    idle, kernel, user = (wintypes.FILETIME() for _ in range(3))
    try:
        ok = ctypes.windll.kernel32.GetSystemTimes(  # type: ignore[attr-defined]
            ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
        )
    except (AttributeError, OSError):
        return None
    if not ok:
        return None

    def ticks(value: wintypes.FILETIME) -> float:
        return float((value.dwHighDateTime << 32) | value.dwLowDateTime)

    total = ticks(kernel) + ticks(user)  # the kernel's time includes idle
    return total - ticks(idle), total


def _load_average_percent() -> float | None:
    """The one-minute load average as a share of the processors: the nearest
    thing macOS gives without a package. Slower to move than a reading of the
    processor itself, and past 100 when work is queued for one."""
    try:
        one_minute = os.getloadavg()[0]
    except (AttributeError, OSError):
        return None
    return min(100.0, one_minute / (os.cpu_count() or 1) * 100.0)


def read_counters() -> Counters | None:
    if sys.platform.startswith("linux"):
        return _linux_counters()
    if sys.platform == "win32":
        return _windows_counters()
    return None


class CpuLoad:
    """The processor's recent load as a percentage, or None where it can't be
    read. `counters` and `average` are what a test replaces."""

    def __init__(
        self,
        *,
        counters: Callable[[], Counters | None] = read_counters,
        average: Callable[[], float | None] = _load_average_percent,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._counters = counters
        self._average = average
        self._clock = clock
        self._last: Counters | None = None
        self._readings: collections.deque[tuple[float, float]] = collections.deque()
        self._last_taken_at: float | None = None
        self._warned = False
        # First counters sample has nothing to compare with; that is not
        # "can't be read".
        self._awaiting_second_sample = False
        # Set by `invalidate`, cleared by the next usable reading: until then
        # the mean is the one from before.
        self._stale = False

    @property
    def stale(self) -> bool:
        """Whether no usable reading has been taken since `invalidate`."""
        return self._stale

    def percent(self) -> float | None:
        """The smoothed load now. A reading is taken here if the last is old;
        None, said once in the log, where the load can't be read at all."""
        now = self._clock()
        if self._last_taken_at is None or now - self._last_taken_at >= MIN_READING_GAP_SECONDS:
            reading = self._read_once()
            self._last_taken_at = now
            if reading is not None:
                self._readings.append((now, reading))
                self._stale = False
        while self._readings and now - self._readings[0][0] > SMOOTH_SECONDS:
            self._readings.popleft()
        if not self._readings:
            if self._awaiting_second_sample:
                return None
            # Nothing to wait for where the load can't be read at all.
            self._stale = False
            if not self._warned:
                self._warned = True
                logger.warning(
                    "The processor's load can't be read on this computer, so "
                    "`max_cpu_percent` holds nothing back."
                )
            return None
        return sum(value for _, value in self._readings) / len(self._readings)

    def invalidate(self) -> None:
        """Take the next reading even if the last is still fresh, and say
        (`stale`) that the mean is not to be trusted until one is usable."""
        self._last_taken_at = None
        self._stale = True

    def _read_once(self) -> float | None:
        counters = self._counters()
        if counters is None:
            self._awaiting_second_sample = False
            return self._average()
        previous, self._last = self._last, counters
        if previous is None:
            # The first counters sample has nothing to compare with. Use the
            # load average when the computer has one; Windows has none, and
            # that is not "can't be read".
            average = self._average()
            if average is None:
                self._awaiting_second_sample = True
                return None
            self._awaiting_second_sample = False
            return average
        busy, total = counters[0] - previous[0], counters[1] - previous[1]
        if total <= 0:
            # No time passed on the counters: not a reading, and not
            # "can't be read" either if the first sample was still to be
            # compared with.
            return None
        self._awaiting_second_sample = False
        return max(0.0, min(100.0, busy / total * 100.0))


@dataclass(frozen=True)
class Turned:
    """Why a command did not start: what the message to the chat says."""

    reason: str  # "commands" or "load"
    message: str


class WorkLimits:
    """The owner's limits for commands, shared by every chat on the computer.

    A command takes a place in the line (`limit` run at once; the rest wait,
    in the order they came) and then waits for the load to be under
    `max_cpu_percent`, if one is set. Each wait is bounded by `wait_seconds`;
    at 0, a command that can't start now is turned away at once, as before."""

    def __init__(
        self,
        limit: int,
        *,
        wait_seconds: float = 0.0,
        max_cpu_percent: int | None = None,
        load: CpuLoad | None = None,
        poll_seconds: float = POLL_SECONDS,
    ) -> None:
        self.limit = limit
        self.wait_seconds = wait_seconds
        self.max_cpu_percent = max_cpu_percent
        self._load = load or CpuLoad()
        self._poll = poll_seconds
        # Places taken, including those held by commands still waiting for
        # the load: `snapshot` reports only the ones that are running.
        self.running = 0
        self._waiters: collections.deque[asyncio.Future[None]] = collections.deque()
        self._waiting_for_load = 0
        # Commands waiting for the load, in arrival order.
        self._load_line: collections.deque[tuple[int, object]] = collections.deque()
        self._line_moved = asyncio.Event()
        self._next_arrival = 0
        # When the last command was let through near the load limit: the next is
        # held a poll, so that its reading can show that command at work. None
        # when the last one started with room to spare: it holds nothing back.
        self._last_admitted: float | None = None

    @property
    def waiting(self) -> int:
        return len(self._waiters) + self._waiting_for_load

    def load_percent(self) -> float | None:
        return self._load.percent()

    def snapshot(self) -> tuple[int, int, float | None]:
        """(running, waiting, load) for the status. The load is read only where
        the owner set a limit on it: nobody asked to see it otherwise."""
        load = self._load.percent() if self.max_cpu_percent is not None else None
        running = max(self.running - self._waiting_for_load, 0)
        return running, self.waiting, load

    async def acquire(self, max_wait: float | None = None) -> Turned | None:
        """Wait for a place and for the load. None: go ahead, and call
        `release` when done. Otherwise the command is not to run.

        `max_wait` caps the owner's wait for this command: the caller has a
        deadline of its own and is owed an answer before it."""
        turned, _ = await self.admit(max_wait)
        return turned

    async def admit(self, max_wait: float | None = None) -> tuple[Turned | None, bool]:
        """`acquire`, and whether the command had to wait for its turn."""
        loop = asyncio.get_running_loop()
        wait = self.wait_seconds if max_wait is None else min(self.wait_seconds, max_wait)
        give_up = loop.time() + max(wait, 0.0)
        arrival = self._next_arrival
        self._next_arrival += 1
        got_a_place, queued = await self._take_a_place(give_up)
        if not got_a_place:
            if (
                self.max_cpu_percent is not None
                and self._waiting_for_load
                and self.running == self._waiting_for_load
            ):
                load = self._load.percent()
                shown = "" if load is None else f" (the processor is at {load:.0f}%)"
                return (
                    Turned(
                        "load",
                        "This computer is busy: its owner set commands to wait while "
                        f"the processor is over {self.max_cpu_percent}%{shown}. "
                        "Try again shortly.",
                    ),
                    queued,
                )
            return (
                Turned(
                    "commands",
                    "This computer is already running as many commands as it is set "
                    f"to ({self.limit}). Try again shortly.",
                ),
                queued,
            )
        try:
            admitted, load_queued = await self._wait_for_load(give_up, arrival)
            queued = queued or load_queued
        except BaseException:
            # Cancelled while waiting for the load: the place is not the
            # caller's to release, as it was never handed over.
            self.release()
            raise
        if admitted:
            return None, queued
        self.release()
        load = self._load.percent()
        shown = "" if load is None else f" (the processor is at {load:.0f}%)"
        return (
            Turned(
                "load",
                "This computer is busy: its owner set commands to wait while the "
                f"processor is over {self.max_cpu_percent}%{shown}. Try again shortly.",
            ),
            True,
        )

    def release(self) -> None:
        self.running = max(self.running - 1, 0)
        self._wake()

    async def _take_a_place(self, give_up: float) -> tuple[bool, bool]:
        """(whether a place was taken, whether it was waited for)."""
        if self.running < self.limit and not self._waiters:
            self.running += 1
            return True, False
        loop = asyncio.get_running_loop()
        if give_up - loop.time() <= 0:
            return False, False
        waiter: asyncio.Future[None] = loop.create_future()
        self._waiters.append(waiter)
        try:
            async with asyncio.timeout_at(give_up):
                await waiter
        except TimeoutError:
            if waiter.done() and not waiter.cancelled():
                # Handed a place just as the time ran out: it is the command's.
                return True, True
            return False, True
        except BaseException:
            if waiter.done() and not waiter.cancelled():
                # Handed a place just as the wait ended: pass it on.
                self.release()
            raise
        finally:
            with contextlib.suppress(ValueError):
                self._waiters.remove(waiter)
        return True, True

    def _wake(self) -> None:
        while self._waiters and self.running < self.limit:
            waiter = self._waiters.popleft()
            if not waiter.done():
                self.running += 1
                waiter.set_result(None)

    async def _wait_for_load(self, give_up: float, arrival: int) -> tuple[bool, bool]:
        """(whether the command may start, whether it had to wait)."""
        cap = self.max_cpu_percent
        if cap is None:
            return True, False
        loop = asyncio.get_running_loop()
        # One line for the load as for the places: a command starts only when
        # every one that came before it has started or given up, so a later
        # one's poll can't get ahead of an earlier one's.
        ticket = (arrival, object())
        self._insert_load_ticket(ticket)
        self._waiting_for_load += 1
        waited = False
        try:
            while True:
                moved = self._line_moved
                left = give_up - loop.time()
                # When the last command started near the limit, one that will
                # wait is held until a poll has passed since then and the load
                # shows it: the reading that let that one through can't yet
                # see it, so a backlog would all start on it. One that won't
                # wait looks at the load as it is.
                patient = left > 0
                hold = 0.0
                if self._load_line[0] is ticket:
                    hold = self._hold_after_last_start(loop.time()) if patient else 0.0
                    if hold <= 0:
                        load = self._load.percent()
                        stale = patient and getattr(self._load, "stale", False)
                        if not stale and (load is None or load <= cap):
                            near = load is not None and load > cap * NEAR_LIMIT
                            self._last_admitted = loop.time() if near else None
                            invalidate = getattr(self._load, "invalidate", None)
                            if near and callable(invalidate):
                                invalidate()
                            return True, waited
                if left <= 0:
                    return False, waited
                waited = True
                pause = min(self._poll, left)
                if hold > 0:
                    pause = min(pause, hold)
                try:
                    async with asyncio.timeout(pause):
                        await moved.wait()
                except TimeoutError:
                    pass
        finally:
            self._waiting_for_load -= 1
            with contextlib.suppress(ValueError):
                self._load_line.remove(ticket)
            # The next in line looks at the load now, not at its next poll.
            moved, self._line_moved = self._line_moved, asyncio.Event()
            moved.set()

    def _hold_after_last_start(self, now: float) -> float:
        if self._last_admitted is None:
            return 0.0
        return max(self._last_admitted + self._poll - now, 0.0)

    def _insert_load_ticket(self, ticket: tuple[int, object]) -> None:
        items = list(self._load_line)
        items.append(ticket)
        items.sort(key=lambda item: item[0])
        self._load_line = collections.deque(items)
