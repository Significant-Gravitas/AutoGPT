"""Seeded random interleavings of the skipped-runs notice and its alert (#17245).

Runs, edits of the inputs or keys, renames, pauses, a delete, an outside change
to whether the key works, and the alert engine's send and Briefing all run
against the real scheduler on a SQLite jobstore and the real protocol
(``schedule_skips``), with the alert store in memory. Every call between the two
stores waits at a gate, and the seed picks which waiting caller goes next, and
whether its call fails before it lands, lands and loses its answer, or stops the
caller (a restart).

Checked after every step:
- no alert is sent or briefed unless the schedule's notice names its
  generation, raising or told;
- no withdrawal resolves a generation born after the withdrawer read;
- no notice carries on the skipping period of one a run started on, once that
  run's first call landed: the next skip after a run starts a new period.

And once nothing is left in flight, and a last run, send and Briefing ran:
- a deleted schedule has no alert that can still reach its owner;
- a schedule whose run passes (fixed, or its key back) has no notice and no
  such alert;
- a schedule whose run fails has a told notice for its problem, and its alert
  is the only one live.

An alert reaches its owner while it is pending, or sent and in no Briefing yet.
Not checked: whether an alert sent mid-way is about a problem that a run
firing alongside, which saw no notice and so made no call, had just outlived.
Nor two scheduler processes at once.

A failure names its seed. ``SCHEDULE_SKIPS_SEEDS`` runs more of them.
"""

import asyncio
import contextvars
import os
import random
from collections.abc import Callable, Coroutine
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock

import pytest
from prisma.enums import AlertCause, AlertConditionStatus
from pytest_mock import MockerFixture

from backend.data.alerts import AlertConditionDTO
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
        self.alerts: dict[str, str] = {}
        self.starting: dict[int, str | None] = {}
        self.run_on: dict[str, datetime] = {}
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
        """One caller's call at a time: a caller that sends several side by
        side (its withdrawals) sends them in turn here."""
        actor = _ACTOR.get()
        async with self.locks.setdefault(actor, asyncio.Lock()):
            for _ in range(1 + retries):
                fault = await self.gate(label)
                if fault == "fail":
                    continue
                answer = act()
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
            clear_runs_skipped=endpoint("clear", real.clear_runs_skipped),
            skip_alert_is_current=endpoint("current?", real.skip_alert_is_current),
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
            get_graph_metadata=AsyncMock(return_value=SimpleNamespace(name="Digest")),
            get_library_agent_id_by_graph_id=AsyncMock(return_value="lib-1"),
        )

    def _bridge(self, coro: Coroutine, timeout: Any = None, **_: Any) -> Any:
        """``run_async`` from an edit's or a delete's thread, onto this loop as
        the same caller, waiting however long the seed keeps it."""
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
            self.born.setdefault(after.generation, (self.step, _ACTOR.get()))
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
        self.alerts[key] = "sent" if self.alerts.get(key) == "sent" else "pending"
        self.trace.append(f"{_ACTOR.get()} raised {key[-6:]}")

    def _resolve(self, key: str) -> bool:
        generation = key.rsplit(":", 1)[-1]
        actor = _ACTOR.get()
        born = self.born.get(generation)
        if born and born[1] != actor and born[0] > self.started.get(actor, self.step):
            raise self.broken(f"{actor} withdrew {generation[:6]}, born after it read")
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
        notice = self._notice()
        generation = key.rsplit(":", 1)[-1]
        if not (
            notice is not None
            and notice.generation == generation
            and notice.state in ("raising", "told")
        ):
            raise self.broken(
                f"sent {key[-6:]}, which the notice doesn't name: {notice}"
            )
        self.alerts[key] = "sent"
        self.trace.append(f"sent {key[-6:]}")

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
            await note_run_started(args)
        else:
            await skip_invalid_run(args, ERRORS[problem])

    async def edit(self, problem: str | None) -> None:
        await self.gate("edit")
        version = self.world.new_version(problem)
        self.trace.append(f"{_ACTOR.get()} edits to v{version} ({problem})")
        await self._endpoint(
            lambda: self.real.update_graph_execution_schedule(
                SCHEDULE, USER, input_data={"v": version}
            )
        )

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
        for key in pending:
            for row in await alert_engine.still_current([_condition(key)]):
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
        for key in unbriefed:
            for row in await alert_engine.still_current([_condition(key)]):
                self.briefed.add(row.cause_key)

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
        while number not in self.parked and not task.done():
            self.changed.clear()
            waiter = asyncio.ensure_future(self.changed.wait())
            await asyncio.wait({waiter, task}, return_when=asyncio.FIRST_COMPLETED)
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
            for last in (self.fire, self.alert_pass, self.briefing):
                self.spawn(last())
                await self.settle(len(self.tasks) - 1)
                while self.parked:
                    await self.release(self.rng.choice(sorted(self.parked)), "ok")
            self.check_quiet()
        finally:
            # Stop every caller, and wait for all of them, their threads'
            # calls on this loop included, so none outlives the test.
            self.stopped.update(self.tasks)
            while self.parked:
                self.parked.popitem()[1].set_exception(_Stopped())
                await asyncio.sleep(0)
            await asyncio.gather(*self.tasks.values(), return_exceptions=True)
            await asyncio.gather(
                *(asyncio.wrap_future(f) for f in self.bridged), return_exceptions=True
            )

    def check_quiet(self) -> None:
        """An alert still reaches its owner while it is pending, or sent and not
        yet in a Briefing. One a failed withdrawal left after its Briefing is
        never sent or shown again, so it reaches no one."""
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
            if reaching or notice is not None:
                raise self.broken(
                    f"a schedule that runs kept {notice} and {len(reaching)} alerts"
                )
            return
        if notice is None or notice.state != "told":
            raise self.broken(f"a schedule failing on {problem} has {notice}")
        if notice.fingerprint != FINGERPRINTS[problem]:
            raise self.broken(f"a schedule failing on {problem} names another problem")
        current = schedule_skipped_key(SCHEDULE, notice.generation)
        if current not in live or reaching - {current}:
            raise self.broken(f"alerts {sorted(reaching)} aren't just the notice's")


def _condition(key: str) -> AlertConditionDTO:
    return AlertConditionDTO(
        id=key,
        user_id=USER,
        cause=AlertCause.SCHEDULE_SKIPPED,
        cause_key=key,
        data={},
        status=AlertConditionStatus.PENDING,
        created_at=datetime.now(timezone.utc) - timedelta(minutes=11),
        sent_at=None,
        briefed_at=None,
    )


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
