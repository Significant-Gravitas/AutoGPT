"""Seeded random interleavings of the skipped-runs notice and its alert (#17245).

Runs, edits of the inputs or keys, renames, pauses, a delete, an outside change
to whether the key works, and the alert engine's send and Briefing all run
against the real scheduler on a SQLite jobstore and the real protocol
(``schedule_skips``), with the alert store in memory. Every call between the two
stores waits at a gate, and the seed picks which waiting caller goes next, and
whether its call fails before it lands, lands and loses its answer, or stops the
caller (a restart).

Nothing but the alert engine resolves an alert: it resolves those it finds out
of date right before it sends or briefs. Checked after every step:
- no alert is sent or briefed unless the schedule's notice names its
  generation;
- no alert is sent or briefed after a run of its schedule started, up to when
  the engine looked, whether or not that run's release of the notice landed;
- no alert raised before an edit of the inputs or keys is sent or briefed
  after it, up to the scheduler's answer: the edit may have fixed it;
- no alert is resolved by a caller that read before its generation was born;
- no notice carries on the skipping period of one a run started on, once that
  run's first call landed: the next skip after a run starts a new period;
- no notice write brings back a generation a run started on, once that run's
  release landed, as one sent again from before the run would.

And once nothing is left in flight, and a last run, send and Briefing ran
twice:
- a deleted schedule has no alert that can still reach its owner;
- a schedule whose run passes (fixed, or its key back) has no notice but a
  released one, and no such alert;
- a schedule whose run fails has a told notice for its problem, its alert the
  only one that can still reach its owner, and not a notice a run started on:
  the problem's return after a run tells its owner again.

An alert reaches its owner while it is pending, or sent and in no Briefing yet.
Every call can fail before it lands, land and lose its answer, stop its
caller, or fail every time it is sent (an outage).

Not modelled: a restart's loss of the releases a process owes
(``schedule_skips.owe_release``), which live in its memory; two scheduler
processes at once.

A failure names its seed. ``SCHEDULE_SKIPS_SEEDS`` runs more of them.
"""

import asyncio
import contextvars
import inspect
import os
import random
from collections.abc import Callable, Coroutine
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from prisma.enums import AlertCause, AlertConditionStatus
from pytest_mock import MockerFixture

from backend.data.alerts import AlertConditionDTO
from backend.executor import schedule_skips
from backend.executor import scheduler as scheduler_module
from backend.executor.schedule_skip_diagnosis import diagnose_invalid_run
from backend.executor.schedule_skip_notice import RunsSkipped
from backend.executor.schedule_skips import note_run_started, skip_invalid_run
from backend.executor.schedule_skips_test import REMOVED, REQUIRED, _args
from backend.executor.scheduler import GraphExecutionJobArgs, Scheduler
from backend.executor.scheduler_jobstore_test_helpers import (
    STORE,
    add_graph_job,
    sqlite_scheduler,
    stored,
)
from backend.notifications import alerts as alert_engine
from backend.notifications.alert_causes import schedule_skipped_key
from backend.util.exceptions import NotAuthorizedError, NotFoundError

_PATH = "backend.executor.schedule_skips"
SCHEDULE = "sched-1"
USER = "user-1"
SEEDS = int(os.environ.get("SCHEDULE_SKIPS_SEEDS") or "40")
STEPS = 40
# How long a caller may take to reach its next gate or end, and the callers
# to stop at the end. A step is a few calls on in-memory stores, so this is
# far more than any takes: past it a caller is stuck (a lock never released,
# a wait with nothing to end it), and the seed fails with its trace.
STUCK_AFTER_S = 30
ERRORS = {"removed": REMOVED, "inputs": REQUIRED}
FINGERPRINTS = {name: diagnose_invalid_run(e).fingerprint for name, e in ERRORS.items()}
_ACTOR: contextvars.ContextVar[int] = contextvars.ContextVar("actor")


class _Stopped(BaseException):
    """The scheduler stopping under a caller: nothing after it runs."""


class _Broken(AssertionError):
    pass


class _World:
    """What is true outside the two stores: whether the key works, and which
    problem each version of the inputs has."""

    def __init__(self) -> None:
        self.key_ok = True
        self.problems: dict[int, str | None] = {0: None}

    def new_version(self, problem: str | None) -> int:
        version = len(self.problems)
        self.problems[version] = problem
        return version

    def problem(self, args: GraphExecutionJobArgs) -> str | None:
        if not self.key_ok:
            return "removed"
        return self.problems[int(args.input_data.get("v", 0))]


class _Harness:
    def __init__(self, seed: int, real: Scheduler, mocker: MockerFixture) -> None:
        self.seed = seed
        self.rng = random.Random(seed)
        self.real = real
        self.world = _World()
        self.loop = asyncio.get_running_loop()
        self.parked: dict[int, asyncio.Future[str]] = {}
        self.tasks: dict[int, asyncio.Task] = {}
        self.started: dict[int, int] = {}
        self.born: dict[str, tuple[int, int]] = {}
        self.born_at: dict[str, datetime] = {}
        self.edited_at: list[datetime] = []
        self.alerts: dict[str, str] = {}
        self.starting: dict[int, str | None] = {}
        self.run_on: dict[str, datetime] = {}
        self.run_starts: list[datetime] = []
        self.raised_at: dict[str, datetime] = {}
        self.started_on: set[str] = set()
        self.looked: dict[int, datetime] = {}
        self.vouched: dict[int, RunsSkipped | None] = {}
        self.vouched_at: dict[int, datetime] = {}
        self.in_call: set[int] = set()
        self.briefed: set[str] = set()
        self.changed = asyncio.Event()
        self.faults = True
        self.step = 0
        self.trace: list[str] = []
        self.violation: _Broken | None = None
        self.locks: dict[int, asyncio.Lock] = {}
        self.stopped: set[int] = set()
        self.bridged: list[Any] = []
        mocker.patch(f"{_PATH}.get_scheduler_client", side_effect=self._scheduler)
        mocker.patch(f"{_PATH}.get_database_manager_async_client", side_effect=self._db)
        mocker.patch.dict(schedule_skips._unreleased, clear=True)
        # A seed holds a call for as long as it decides, and a call it never
        # answers is a fault it chooses. A deadline in real time would make a
        # seed's run depend on how fast the machine is, so this one never ends
        # a call; schedule_skips_test checks the deadlines themselves.
        mocker.patch.object(schedule_skips, "_NOTICE_CALL_TIMEOUT_S", None)
        mocker.patch.object(
            scheduler_module, "get_database_manager_async_client", side_effect=self._db
        )
        mocker.patch.object(scheduler_module, "run_async", side_effect=self._bridge)
        mocker.patch.object(real, "_validate_schedule_inputs")
        mocker.patch.object(alert_engine, "_db", side_effect=lambda: self._db(False))
        mocker.patch.object(
            alert_engine, "get_scheduler_client", side_effect=self._scheduler
        )

    # The two stores, as each caller reaches them.

    def broken(self, why: str) -> _Broken:
        """Kept as well as raised: the protocol catches what its calls raise."""
        trace = "\n  ".join(self.trace[-30:])
        found = _Broken(f"seed {self.seed}, step {self.step}: {why}\n  {trace}")
        self.violation = self.violation or found
        return found

    async def gate(self, label: str) -> str:
        actor = _ACTOR.get()
        if actor in self.stopped:
            raise _Stopped()
        self.parked[actor] = self.loop.create_future()
        self.trace.append(f"{actor} waits at {label}")
        self.changed.set()
        fault = await self.parked[actor]
        if fault == "stop":
            self.stopped.add(actor)
            raise _Stopped()
        return fault

    async def call(self, label: str, act: Callable[[], Any], retries: int) -> Any:
        """One caller's call at a time. A call made while one of its calls is
        answered (the scheduler asking the database as it answers) goes
        straight through."""
        actor = _ACTOR.get()
        # Down for this whole call, every attempt: an outage, not a blip.
        down = self.faults and self.rng.random() < 0.06
        if actor in self.in_call:
            return await self._attempts(label, act, retries, down)
        async with self.locks.setdefault(actor, asyncio.Lock()):
            return await self._attempts(label, act, retries, down)

    async def _attempts(
        self, label: str, act: Callable[[], Any], retries: int, down: bool
    ) -> Any:
        actor = _ACTOR.get()
        for _ in range(1 + retries):
            fault = await self.gate(label)
            if fault == "fail" or (down and fault != "stop"):
                continue
            self.in_call.add(actor)
            try:
                answer = act()
                if inspect.isawaitable(answer):
                    answer = await answer
            finally:
                self.in_call.discard(actor)
            if started_on := self.starting.get(actor):
                self.run_on.setdefault(started_on, datetime.now(timezone.utc))
            if fault == "lose":
                continue
            return answer
        raise ConnectionError(f"no answer to {label}")

    def _scheduler(self, should_retry: bool = False) -> SimpleNamespace:
        retries = 2 if should_retry else 0
        real = self.real

        def endpoint(label: str, act: Callable[..., Any]) -> Callable[..., Any]:
            return lambda **kw: self.call(label, lambda: act(**kw), retries)

        return SimpleNamespace(
            mark_runs_skipped=endpoint("mark", self._mark),
            confirm_runs_skipped=endpoint("confirm", real.confirm_runs_skipped),
            release_runs_skipped=endpoint("release", real.release_runs_skipped),
            # Answered in a thread, as the service does: it asks the database.
            skipped_runs_alerts_current=lambda **kw: self.call(
                "current?", lambda: asyncio.to_thread(self._current, **kw), retries
            ),
        )

    def _db(self, should_retry: bool = True) -> SimpleNamespace:
        retries = 2 if should_retry else 0
        return SimpleNamespace(
            raise_alert_condition=lambda **kw: self.call(
                "raise", lambda: self._raise(kw["cause_key"]), retries
            ),
            resolve_alert_condition=lambda user_id, cause_key: self.call(
                "resolve", lambda: self._resolve(cause_key), retries
            ),
            get_schedules_run_since=lambda user_id, since: self.call(
                "runs?", lambda: self._runs_since(since), retries
            ),
            get_graph_metadata=AsyncMock(return_value=SimpleNamespace(name="Digest")),
            get_library_agent_id_by_graph_id=AsyncMock(return_value="lib-1"),
        )

    def _runs_since(self, since: list[tuple[str, datetime]]) -> list[bool]:
        """The executions table, as the runs that started created it."""
        self.looked[_ACTOR.get()] = datetime.now(timezone.utc)
        return [
            any(started > after for started in self.run_starts) for _, after in since
        ]

    def _current(self, **kw: Any) -> list[bool]:
        """The scheduler's answer, and the notice it answered from: nothing
        else runs between its last read and its return."""
        answers = self.real.skipped_runs_alerts_current(**kw)
        self.vouched[_ACTOR.get()] = self._notice()
        self.vouched_at[_ACTOR.get()] = datetime.now(timezone.utc)
        return answers

    def _bridge(self, coro: Coroutine, timeout: Any = None, **_: Any) -> Any:
        """``run_async`` from the scheduler's thread as it answers the engine
        (its run lookup), onto this loop as the same caller, waiting however
        long the seed keeps it."""
        actor = _ACTOR.get()

        async def as_actor() -> Any:
            _ACTOR.set(actor)
            return await coro

        bridged = asyncio.run_coroutine_threadsafe(as_actor(), self.loop)
        self.bridged.append(bridged)
        return bridged.result()

    def _mark(self, **kw: Any) -> bool:
        before = self._notice()
        written = self.real.mark_runs_skipped(**kw)
        after = self._notice()
        if after is None or after == before:
            return written
        if before is None or after.generation != before.generation:
            if after.generation in self.run_on:
                raise self.broken(
                    f"a notice write brought back {after.generation[:6]}, which a "
                    f"run started on at {self.run_on[after.generation]}"
                )
            self.born.setdefault(after.generation, (self.step, _ACTOR.get()))
            self.born_at.setdefault(after.generation, datetime.now(timezone.utc))
        seen = kw["fired"].runs_skipped
        if (
            seen is not None
            and after.since == seen.since
            and seen.generation in self.run_on
        ):
            raise self.broken(
                f"a notice carries on skipping since {after.since} from "
                f"{seen.generation[:6]}, which a run started on at "
                f"{self.run_on[seen.generation]}"
            )
        return written

    def _raise(self, key: str) -> None:
        self.raised_at.setdefault(key, datetime.now(timezone.utc))
        self.alerts[key] = "sent" if self.alerts.get(key) == "sent" else "pending"
        self.trace.append(f"{_ACTOR.get()} raised {key[-6:]}")

    def _resolve(self, key: str) -> bool:
        generation = key.rsplit(":", 1)[-1]
        actor = _ACTOR.get()
        born = self.born.get(generation)
        if born and born[1] != actor and born[0] > self.started.get(actor, self.step):
            raise self.broken(f"{actor} resolved {generation[:6]}, born after it read")
        self.trace.append(f"{actor} resolved {key[-6:]}")
        if self.alerts.get(key) in ("pending", "sent"):
            self.alerts[key] = "resolved"
            return True
        return False

    def _notice(self) -> RunsSkipped | None:
        if self.real.scheduler.get_job(SCHEDULE, jobstore=STORE) is None:
            return None
        return stored(self.real, SCHEDULE).runs_skipped

    def _send(self, key: str) -> None:
        self._reaches(key, "sent")
        self.alerts[key] = "sent"
        self.trace.append(f"sent {key[-6:]}")

    def _reaches(self, key: str, what: str) -> None:
        """An alert sent or briefed is one the notice named, as of the
        scheduler's answer: an email built from it can't see a change made
        after, the window every check leaves before its act."""
        notice = self.vouched.get(_ACTOR.get())
        generation = key.rsplit(":", 1)[-1]
        if not (
            notice is not None
            and notice.generation == generation
            and notice.state != "released"
        ):
            raise self.broken(
                f"{what} {key[-6:]}, which the notice doesn't name: {notice}"
            )
        self._after_an_edit(key, what)
        self._after_a_run(key, what)

    def _after_an_edit(self, key: str, what: str) -> None:
        """No alert reaches its owner after an edit of the schedule's inputs or
        keys that came after its notice was written, up to the scheduler's
        answer: the edit may have fixed the problem."""
        born = self.born_at[key.rsplit(":", 1)[-1]]
        answered = self.vouched_at[_ACTOR.get()]
        later = [edited for edited in self.edited_at if born < edited <= answered]
        if later:
            raise self.broken(
                f"{what} {key[-6:]}, whose notice was written before the inputs "
                f"were edited at {later[0]}"
            )

    def _after_a_run(self, key: str, what: str) -> None:
        """No alert reaches its owner after a run of its schedule started: the
        run is the schedule working again. Up to when the engine looked: one
        that starts while an email is being built is that send's to miss."""
        raised = self.raised_at[key]
        looked = self.looked.get(_ACTOR.get())
        later = [
            started
            for started in self.run_starts
            if raised < started and (looked is None or started <= looked)
        ]
        if later:
            raise self.broken(
                f"{what} {key[-6:]}, raised at {raised}, after a run started at "
                f"{later[0]}"
            )

    # The callers.

    async def fire(self) -> None:
        await self.gate("tick")
        if self.real.scheduler.get_job(SCHEDULE, jobstore=STORE) is None:
            return
        info = stored(self.real, SCHEDULE)
        args = GraphExecutionJobArgs.model_validate(
            info.model_dump(include=set(GraphExecutionJobArgs.model_fields))
        )
        await self.gate("check")
        problem = self.world.problem(args)
        self.trace.append(f"{_ACTOR.get()} fires: {problem or 'runs'}")
        if problem is None:
            notice = args.runs_skipped
            self.starting[_ACTOR.get()] = notice.generation if notice else None
            if notice is not None:
                self.started_on.add(notice.generation)
            # Its execution exists from here, before the notice hears of it.
            self.run_starts.append(datetime.now(timezone.utc))
            await note_run_started(args)
        else:
            await skip_invalid_run(args, ERRORS[problem])

    async def edit(self, problem: str | None) -> None:
        await self.gate("edit")
        version = self.world.new_version(problem)
        self.trace.append(f"{_ACTOR.get()} edits to v{version} ({problem})")

        def edit_inputs() -> None:
            self.real.update_graph_execution_schedule(
                SCHEDULE, USER, input_data={"v": version}
            )
            self.edited_at.append(datetime.now(timezone.utc))

        await self._endpoint(edit_inputs)

    async def rename(self) -> None:
        await self.gate("rename")
        await self._endpoint(
            lambda: self.real.update_graph_execution_schedule(
                SCHEDULE, USER, name=f"Run {self.step}"
            )
        )

    async def pause(self) -> None:
        await self.gate("pause")
        await self._endpoint(lambda: self.real.pause_execution_schedule(SCHEDULE, USER))

    async def resume(self) -> None:
        await self.gate("resume")
        await self._endpoint(
            lambda: self.real.resume_execution_schedule(SCHEDULE, USER)
        )

    async def delete(self) -> None:
        await self.gate("delete")
        self.trace.append(f"{_ACTOR.get()} deletes")
        await self._endpoint(
            lambda: self.real.delete_graph_execution_schedule(SCHEDULE, USER)
        )

    async def flip(self) -> None:
        await self.gate("flip")
        self.world.key_ok = not self.world.key_ok
        self.trace.append(f"the key {'works' if self.world.key_ok else 'is gone'}")

    async def alert_pass(self) -> None:
        """The engine's check, then the send. The engine queues its email
        straight after checking; that gap isn't modelled."""
        await self.gate("pass")
        pending = [key for key, status in self.alerts.items() if status == "pending"]
        if pending:
            rows = [self._condition(key) for key in pending]
            for row in await alert_engine.still_current(rows):
                self._send(row.cause_key)

    async def briefing(self) -> None:
        """The Briefing carries what is live and not yet briefed, checked the
        same way first."""
        await self.gate("briefing")
        unbriefed = [
            key
            for key, status in self.alerts.items()
            if status in ("pending", "sent") and key not in self.briefed
        ]
        if unbriefed:
            rows = [self._condition(key) for key in unbriefed]
            for row in await alert_engine.still_current(rows):
                self._reaches(row.cause_key, "briefed")
                self.briefed.add(row.cause_key)

    def _condition(self, key: str) -> AlertConditionDTO:
        """The alert's row as the engine reads it: raised when it was."""
        return AlertConditionDTO(
            id=key,
            user_id=USER,
            cause=AlertCause.SCHEDULE_SKIPPED,
            cause_key=key,
            data={},
            status=AlertConditionStatus.PENDING,
            created_at=self.raised_at[key],
            sent_at=None,
            briefed_at=None,
        )

    async def _endpoint(self, act: Callable[[], Any]) -> None:
        try:
            await asyncio.to_thread(act)
        except (NotFoundError, NotAuthorizedError, ValueError):
            pass

    # The seed's choices.

    def fault(self) -> str:
        if not self.faults:
            return "ok"
        roll = self.rng.random()
        return (
            "fail"
            if roll < 0.08
            else "lose" if roll < 0.16 else "stop" if roll < 0.19 else "ok"
        )

    def spawn(self, actor: Coroutine) -> None:
        number = len(self.tasks)
        self.tasks[number] = self.loop.create_task(self._run(number, actor))

    async def _run(self, number: int, actor: Coroutine) -> None:
        _ACTOR.set(number)
        try:
            await actor
        except (_Stopped, ConnectionError):
            self.trace.append(f"{number} stops")

    async def settle(self, number: int) -> None:
        """Until *number* waits at a gate again, or ends."""
        task = self.tasks[number]
        deadline = self.loop.time() + STUCK_AFTER_S
        while number not in self.parked and not task.done():
            if self.loop.time() >= deadline:
                raise self.broken(f"{number} is stuck: no gate reached, not ended")
            self.changed.clear()
            waiter = asyncio.ensure_future(self.changed.wait())
            await asyncio.wait(
                {waiter, task},
                timeout=deadline - self.loop.time(),
                return_when=asyncio.FIRST_COMPLETED,
            )
            waiter.cancel()
        if self.violation is not None:
            raise self.violation
        failure = task.exception() if task.done() else None
        if failure is not None:
            raise failure

    async def release(self, number: int, fault: str) -> None:
        self.started.setdefault(number, self.step)
        self.parked.pop(number).set_result(fault)
        await self.settle(number)

    def alive(self) -> list[int]:
        return [n for n, task in self.tasks.items() if not task.done()]

    def new_caller(self) -> Coroutine:
        kinds: list[tuple[Callable[[], Coroutine], float]] = [
            (self.fire, 6),
            (lambda: self.edit(None), 1),
            (lambda: self.edit("inputs"), 1),
            (self.rename, 1),
            (self.pause, 0.5),
            (self.resume, 0.5),
            (self.flip, 2),
            (self.alert_pass, 2),
            (self.briefing, 1),
            (self.delete, 0.2),
        ]
        make = self.rng.choices([k for k, _ in kinds], [w for _, w in kinds])[0]
        return make()

    async def run(self) -> None:
        try:
            for self.step in range(STEPS):
                if len(self.alive()) < 4 and (
                    not self.parked or self.rng.random() < 0.4
                ):
                    self.spawn(self.new_caller())
                    await self.settle(len(self.tasks) - 1)
                if self.parked:
                    await self.release(
                        self.rng.choice(sorted(self.parked)), self.fault()
                    )
            self.faults = False
            while self.parked:
                await self.release(self.rng.choice(sorted(self.parked)), "ok")
            # Twice: a send that finds a run outlived its alert ends the notice's
            # period, and the run after it tells again.
            for last in (self.fire, self.alert_pass, self.briefing) * 2:
                self.spawn(last())
                await self.settle(len(self.tasks) - 1)
                while self.parked:
                    await self.release(self.rng.choice(sorted(self.parked)), "ok")
            self.check_quiet()
        finally:
            # Stop every caller, and wait for all of them, their threads'
            # calls on this loop included, so none outlives the test; within
            # the deadline, so a stuck one fails it rather than holding it.
            self.stopped.update(self.tasks)
            while self.parked:
                self.parked.popitem()[1].set_exception(_Stopped())
                await asyncio.sleep(0)
            waiting = {
                *self.tasks.values(),
                *(asyncio.wrap_future(f) for f in self.bridged),
            }
            ended, stuck = (
                await asyncio.wait(waiting, timeout=STUCK_AFTER_S)
                if waiting
                else (set(), set())
            )
            for future in ended:
                if not future.cancelled():
                    future.exception()  # Retrieved: what it raised is the run's.
            if stuck:
                raise self.broken(f"{len(stuck)} callers still running at the end")

    def check_quiet(self) -> None:
        """An alert still reaches its owner while it is pending, or sent and not
        yet in a Briefing; the last send and Briefing resolved those out of
        date. One that went out of date after its Briefing is never sent or
        shown again, so it reaches no one."""
        live = {
            key for key, status in self.alerts.items() if status in ("pending", "sent")
        }
        reaching = {
            key
            for key in live
            if self.alerts[key] == "pending" or key not in self.briefed
        }
        if self.real.scheduler.get_job(SCHEDULE, jobstore=STORE) is None:
            if reaching:
                raise self.broken(f"a deleted schedule left {len(reaching)} alerts")
            return
        info = stored(self.real, SCHEDULE)
        args = GraphExecutionJobArgs.model_validate(
            info.model_dump(include=set(GraphExecutionJobArgs.model_fields))
        )
        problem = self.world.problem(args)
        notice = info.runs_skipped
        if problem is None:
            if reaching or (notice is not None and notice.state != "released"):
                raise self.broken(
                    f"a schedule that runs kept {notice} and {len(reaching)} alerts"
                )
            return
        if notice is None or notice.state != "told":
            raise self.broken(f"a schedule failing on {problem} has {notice}")
        if notice.fingerprint != FINGERPRINTS[problem]:
            raise self.broken(f"a schedule failing on {problem} names another problem")
        if notice.generation in self.started_on:
            raise self.broken(
                f"a run started on {notice.generation[:6]}, and its problem's "
                "return told no one"
            )
        current = schedule_skipped_key(SCHEDULE, notice.generation)
        if current not in live or reaching - {current}:
            raise self.broken(f"alerts {sorted(reaching)} aren't just the notice's")


@pytest.mark.asyncio
async def test_a_stuck_caller_fails_its_seed_rather_than_holding_the_run(
    tmp_path, mocker: MockerFixture
):
    """A caller that neither reaches a gate nor ends (a deadlock, say) fails
    the seed with its trace once ``STUCK_AFTER_S`` has passed."""
    mocker.patch(f"{__name__}.STUCK_AFTER_S", 0.2)
    with sqlite_scheduler(tmp_path) as real:
        harness = _Harness(7, real, mocker)
        never = asyncio.Event()
        harness.spawn(never.wait())

        with pytest.raises(_Broken, match="seed 7.*0 is stuck"):
            async with asyncio.timeout(10):
                await harness.settle(0)

        never.set()
        await asyncio.wait(set(harness.tasks.values()), timeout=5)


@pytest.mark.parametrize("seed", range(SEEDS))
@pytest.mark.asyncio
async def test_the_notice_and_its_alert_stay_in_step_in_any_order(
    tmp_path, mocker: MockerFixture, seed: int
):
    with sqlite_scheduler(tmp_path) as real:
        add_graph_job(
            real, _args(input_data={"v": 0}).model_dump(mode="json"), job_id=SCHEDULE
        )
        await _Harness(seed, real, mocker).run()
