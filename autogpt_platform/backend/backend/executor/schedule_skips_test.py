"""A scheduled run that fails the workflow's checks when it fires (#17245): the
schedule is kept, the run skipped, and its owner told once per problem.

These drive ``schedule_skips`` against a real scheduler in this process, on a
SQL job store, with the alert store recorded in memory, so the notice's
compare-and-set writes run for real, interleavings included. The scheduler
endpoints alone are in ``scheduler_runs_skipped_test.py``, and the whole of it,
on the database, in ``schedule_skips_db_test.py``.
"""

import asyncio
import logging
from collections.abc import Awaitable, Callable, Iterator
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from prisma.enums import AlertCause
from pytest_mock import MockerFixture

from backend.blocks.basic import StoreValueBlock
from backend.data.graph import Graph, GraphModel, Node
from backend.data.model import CredentialsMetaInput
from backend.executor import scheduler as scheduler_module
from backend.executor.schedule_skip_notice import RunsSkipped
from backend.executor.schedule_skips import (
    note_run_started,
    skip_invalid_run,
    skip_run_of_disabled_step,
)
from backend.executor.scheduler import GraphExecutionJobArgs, Scheduler, _execute_graph
from backend.executor.scheduler_jobstore_test_helpers import (
    STORE,
    add_graph_job,
    sqlite_scheduler,
    stored,
)
from backend.integrations.credentials_store import openai_credentials
from backend.util.exceptions import BlockDisabledError, GraphValidationError

_PATH = "backend.executor.schedule_skips"
_SCHEDULER = "backend.executor.scheduler"
SCHEDULE = "sched-1"
USER = "user-1"

REMOVED = GraphValidationError(
    "Workflow validation failed: 1 issues on 1 nodes",
    node_errors={"node-1": {"credentials": "Unknown credentials #key-1"}},
)
REQUIRED = GraphValidationError(
    "Workflow validation failed: 1 issues on 1 nodes",
    node_errors={"node-1": {"topic": "This field is required"}},
)


def _args(**update) -> GraphExecutionJobArgs:
    args = GraphExecutionJobArgs(
        schedule_id=SCHEDULE,
        user_id=USER,
        graph_id="graph-1",
        graph_version=3,
        agent_name="Morning run",
        cron="* * * * *",
        input_data={},
        input_credentials={
            "unreal_speech_credentials": CredentialsMetaInput.model_validate(
                {
                    "id": "key-1",
                    "provider": "unreal_speech",
                    "type": "api_key",
                    "title": "Work",
                }
            )
        },
    )
    return args.model_copy(update=update)


def _invalid(*messages: str) -> GraphValidationError:
    return GraphValidationError(
        "Workflow validation failed",
        node_errors={"node-1": {f"field_{i}": m for i, m in enumerate(messages)}},
    )


class _Alerts:
    """The alert store, as the database manager answers for it."""

    def __init__(self) -> None:
        self.status: dict[str, str] = {}
        self.data: dict[str, dict] = {}
        self.before_raise: Callable[[], Awaitable[None]] | None = None
        self.raise_alert_condition = AsyncMock(side_effect=self._raise)
        self.resolve_alert_condition = AsyncMock(side_effect=self._resolve)
        self.alert_condition_is_live = AsyncMock(side_effect=self._is_live)
        self.get_graph_metadata = AsyncMock(return_value=SimpleNamespace(name="Digest"))
        self.get_library_agent_id_by_graph_id = AsyncMock(return_value="lib-1")

    def live(self) -> list[str]:
        return sorted(key for key, status in self.status.items() if status == "live")

    async def _raise(self, *, user_id, cause, cause_key, data) -> None:
        if hook := self.before_raise:
            self.before_raise = None
            await hook()
        self.status[cause_key] = "live"
        self.data[cause_key] = data

    async def _resolve(self, user_id: str, cause_key: str) -> bool:
        if self.status.get(cause_key) != "live":
            return False
        self.status[cause_key] = "resolved"
        return True

    async def _is_live(self, user_id: str, cause_key: str) -> bool:
        return self.status.get(cause_key) == "live"


class _Stopped(BaseException):
    """The scheduler stopping under the run: nothing after it runs."""


class _InProcessScheduler:
    """The scheduler client, answered by *scheduler* in this process. A call
    named in ``fail`` raises once, as a lost connection would; one in ``lose``
    lands and then raises once, every answer to it lost; one in ``stop`` stops
    the run there, as a restart of the scheduler would."""

    def __init__(self, scheduler: Scheduler) -> None:
        self.scheduler = scheduler
        self.fail: set[str] = set()
        self.lose: set[str] = set()
        self.stop: set[str] = set()

    async def mark_runs_skipped(self, **kwargs) -> bool:
        return self._send("mark", self.scheduler.mark_runs_skipped, kwargs)

    async def confirm_runs_skipped(self, **kwargs) -> bool:
        return self._send("confirm", self.scheduler.confirm_runs_skipped, kwargs)

    async def release_runs_skipped(self, **kwargs) -> bool:
        return self._send("release", self.scheduler.release_runs_skipped, kwargs)

    async def clear_runs_skipped(self, **kwargs) -> bool:
        return self._send("clear", self.scheduler.clear_runs_skipped, kwargs)

    def _send(self, call: str, endpoint: Callable[..., bool], kwargs: dict) -> bool:
        self._maybe_fail(call)
        answer = endpoint(**kwargs)
        if call in self.lose:
            self.lose.discard(call)
            raise ConnectionError(f"every answer to {call} was lost")
        return answer

    def _maybe_fail(self, call: str) -> None:
        if call in self.stop:
            self.stop.discard(call)
            raise _Stopped()
        if call in self.fail:
            self.fail.discard(call)
            raise ConnectionError(f"scheduler unreachable during {call}")


class _LossyConnection:
    """The connection to the scheduler, which loses the answer to each call
    named in ``lose`` once, after the scheduler has acted on it. A client that
    retries sends the call again and gets that answer; one that doesn't
    raises, as ``get_scheduler_client`` builds them."""

    def __init__(self, scheduler: Scheduler) -> None:
        self.scheduler = scheduler
        self.lose: set[str] = set()
        self.sent: list[str] = []

    def client(self, should_retry: bool = False) -> "_LossyClient":
        return _LossyClient(self, retries=should_retry)


class _LossyClient:
    def __init__(self, connection: _LossyConnection, *, retries: bool) -> None:
        self.connection = connection
        self.retries = retries

    async def mark_runs_skipped(self, **kwargs) -> bool:
        return self._send("mark", **kwargs)

    async def confirm_runs_skipped(self, **kwargs) -> bool:
        return self._send("confirm", **kwargs)

    async def release_runs_skipped(self, **kwargs) -> bool:
        return self._send("release", **kwargs)

    async def clear_runs_skipped(self, **kwargs) -> bool:
        return self._send("clear", **kwargs)

    def _send(self, call: str, **kwargs) -> bool:
        connection = self.connection
        endpoint = getattr(connection.scheduler, f"{call}_runs_skipped")
        connection.sent.append(call)
        answer = endpoint(**kwargs)
        if call in connection.lose:
            connection.lose.discard(call)
            if not self.retries:
                raise ConnectionError(f"the answer to {call} was lost")
            connection.sent.append(call)
            answer = endpoint(**kwargs)
        return answer


@pytest.fixture
def alerts(mocker: MockerFixture) -> _Alerts:
    store = _Alerts()
    mocker.patch(f"{_PATH}.get_database_manager_async_client", return_value=store)
    return store


@pytest.fixture
def scheduler(tmp_path, mocker: MockerFixture) -> Iterator[_InProcessScheduler]:
    with sqlite_scheduler(tmp_path) as real:
        add_graph_job(real, _args().model_dump(mode="json"), job_id=SCHEDULE)
        client = _InProcessScheduler(real)
        mocker.patch(f"{_PATH}.get_scheduler_client", return_value=client)
        yield client


@pytest.fixture
def lossy(scheduler: _InProcessScheduler, mocker: MockerFixture) -> _LossyConnection:
    connection = _LossyConnection(scheduler.scheduler)
    mocker.patch(f"{_PATH}.get_scheduler_client", side_effect=connection.client)
    return connection


@pytest.fixture
async def service_calls(scheduler, mocker: MockerFixture) -> None:
    """The scheduler's own requests reach the event loop as ``run_async``
    sends them, and edits skip their database check of the inputs."""
    loop = asyncio.get_running_loop()
    mocker.patch.object(scheduler.scheduler, "_validate_schedule_inputs")
    mocker.patch.object(
        scheduler_module,
        "run_async",
        side_effect=lambda coro, **_: asyncio.run_coroutine_threadsafe(
            coro, loop
        ).result(),
    )


def _fired(
    scheduler: "_InProcessScheduler | _LossyConnection",
) -> GraphExecutionJobArgs:
    """The stored job's kwargs, as APScheduler hands them to the job."""
    info = stored(scheduler.scheduler, SCHEDULE)
    return GraphExecutionJobArgs.model_validate(
        info.model_dump(include=set(GraphExecutionJobArgs.model_fields))
    )


def _store(scheduler: _InProcessScheduler, args: GraphExecutionJobArgs) -> None:
    """Give the stored job other kwargs, as an edit would."""
    scheduler.scheduler.scheduler.modify_job(
        SCHEDULE, jobstore=STORE, kwargs=args.model_dump(mode="json")
    )


def _notice(scheduler: "_InProcessScheduler | _LossyConnection") -> RunsSkipped | None:
    return stored(scheduler.scheduler, SCHEDULE).runs_skipped


def _key(notice: RunsSkipped | None) -> str:
    assert notice is not None
    return f"schedule_skipped:{SCHEDULE}:{notice.generation}"


def _fail_next_withdrawal(alerts: _Alerts, error: BaseException) -> None:
    """The alert store's next withdrawal raises *error*; the rest answer."""
    resolve = alerts.resolve_alert_condition.side_effect

    async def fails_once(user_id: str, cause_key: str) -> bool:
        alerts.resolve_alert_condition.side_effect = resolve
        raise error

    alerts.resolve_alert_condition.side_effect = fails_once


async def _clean_up(scheduler: _InProcessScheduler, cleanup: str) -> None:
    """End the notice the way a run or its owner does."""
    real = scheduler.scheduler
    if cleanup == "a run starts":
        await note_run_started(_fired(scheduler))
    elif cleanup == "inputs edited":
        await asyncio.to_thread(
            real.update_graph_execution_schedule, SCHEDULE, USER, input_data={"x": 1}
        )
    else:
        await asyncio.to_thread(real.delete_graph_execution_schedule, SCHEDULE, USER)


@pytest.mark.asyncio
async def test_a_run_on_a_removed_key_tells_the_owner_which_key_and_where(
    alerts, scheduler
):
    await skip_invalid_run(_fired(scheduler), REMOVED)

    notice = _notice(scheduler)
    assert notice is not None and notice.state == "told"
    assert alerts.live() == [_key(notice)]
    alerts.raise_alert_condition.assert_awaited_once()
    raised = alerts.raise_alert_condition.await_args.kwargs
    assert (raised["user_id"], raised["cause"]) == (USER, AlertCause.SCHEDULE_SKIPPED)
    assert raised["data"] == {
        "cause": "SCHEDULE_SKIPPED",
        "cta_path": f"/library/agents/lib-1?activeTab=scheduled&activeItem={SCHEDULE}",
        "agent": "Digest",
        "problem": "key_removed",
        "schedule": "Morning run",
        "provider": "Unreal Speech",
        "key_title": "Work",
        "step": None,
    }


@pytest.mark.asyncio
async def test_a_run_that_fails_as_its_owner_was_told_tells_them_nothing_more(
    alerts, scheduler
):
    await skip_invalid_run(_fired(scheduler), REMOVED)
    told = _notice(scheduler)

    await skip_invalid_run(_fired(scheduler), REMOVED)

    alerts.raise_alert_condition.assert_awaited_once()
    assert _notice(scheduler) == told


@pytest.mark.asyncio
async def test_another_problem_replaces_the_alert_and_keeps_when_skipping_began(
    alerts, scheduler
):
    await skip_invalid_run(_fired(scheduler), REMOVED)
    first = _notice(scheduler)

    await skip_invalid_run(_fired(scheduler), REQUIRED)

    second = _notice(scheduler)
    assert first is not None and second is not None
    assert (second.problem, second.state, second.since) == (
        "inputs_invalid",
        "told",
        first.since,
    )
    assert alerts.live() == [_key(second)]
    assert alerts.status[_key(first)] == "resolved"


@pytest.mark.parametrize(
    "messages, problem",
    [
        pytest.param(["Unknown credentials #key-1"], "key_removed", id="removed"),
        pytest.param(
            [
                "Credentials not available: API key 'Work' expired on "
                "2026-11-01 09:00 UTC. Add a new key."
            ],
            "key_unusable",
            id="expired",
        ),
        pytest.param(
            [
                "Credentials not available: This block keeps what it creates "
                "in the Exa account behind its key, so it can't use the "
                "platform's shared Exa key."
            ],
            "key_unusable",
            id="platform-key-refused",
        ),
        pytest.param(
            ["Invalid credentials: type/provider mismatch"],
            "key_unusable",
            id="mismatch",
        ),
        pytest.param(["These credentials are required"], "key_unusable", id="unset"),
        pytest.param(["This field is required"], "inputs_invalid", id="input"),
        pytest.param(
            ["This field is required", "Unknown credentials #key-1"],
            "key_removed",
            id="removed-first",
        ),
    ],
)
@pytest.mark.asyncio
async def test_each_failure_is_named_for_its_fix(alerts, scheduler, messages, problem):
    await skip_invalid_run(_fired(scheduler), _invalid(*messages))

    [raised] = alerts.data.values()
    assert raised["problem"] == problem


@pytest.mark.asyncio
async def test_another_field_failing_the_same_way_is_news(alerts, scheduler):
    """The fingerprint is of the failing fields, so a second input that stops
    passing tells the owner again, though the kind of problem is the one they
    were told about."""
    await skip_invalid_run(_fired(scheduler), _invalid("This field is required"))
    told = _notice(scheduler)

    await skip_invalid_run(
        _fired(scheduler),
        _invalid("This field is required", "This field is required"),
    )

    again = _notice(scheduler)
    assert told is not None and again is not None
    assert alerts.raise_alert_condition.await_count == 2
    assert (again.fingerprint != told.fingerprint, again.since) == (True, told.since)
    assert alerts.live() == [_key(again)]


@pytest.mark.asyncio
async def test_the_alert_names_the_key_that_was_removed_not_another_one(
    alerts, scheduler
):
    """A schedule on two keys, the second of them removed: the owner reads
    which one, as the Integrations page lists it."""
    personal = CredentialsMetaInput.model_validate(
        {"id": "key-0", "provider": "github", "type": "api_key", "title": "Personal"}
    )
    _store(
        scheduler,
        _args(
            input_credentials={
                "github_credentials": personal,
                **_args().input_credentials,
            }
        ),
    )

    await skip_invalid_run(_fired(scheduler), REMOVED)

    [raised] = alerts.data.values()
    assert (raised["provider"], raised["key_title"]) == ("Unreal Speech", "Work")


@pytest.mark.parametrize(
    "platform_key",
    [openai_credentials.id, "firecrawl-default"],
    ids=["system-key", "sdk-default"],
)
@pytest.mark.asyncio
async def test_a_platform_key_that_cannot_be_found_is_not_called_removed(
    alerts, scheduler, platform_key
):
    """The process lacks that provider's secret; the owner removed nothing."""
    await skip_invalid_run(
        _fired(scheduler), _invalid(f"Unknown credentials #{platform_key}")
    )

    [raised] = alerts.data.values()
    assert (raised["problem"], raised["provider"]) == ("key_unusable", None)


@pytest.mark.asyncio
async def test_a_notice_that_cannot_be_written_does_not_fail_the_job(alerts, scheduler):
    """The scheduler restarting under the run, say: the job ends quietly,
    raises no alert it could lose track of, and the next run tells."""
    scheduler.fail.add("mark")

    await skip_invalid_run(_fired(scheduler), REMOVED)
    alerts.raise_alert_condition.assert_not_awaited()
    await skip_invalid_run(_fired(scheduler), REMOVED)

    alerts.raise_alert_condition.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_key_store_that_cannot_be_read_is_one_problem_whatever_it_says(
    alerts, scheduler
):
    """Its own error text goes into the message and differs on every run, so
    the notice is keyed by the failing fields, not their messages."""
    await skip_invalid_run(_fired(scheduler), _invalid("Credentials not available: x"))

    await skip_invalid_run(_fired(scheduler), _invalid("Credentials not available: y"))

    alerts.raise_alert_condition.assert_awaited_once()


@pytest.mark.parametrize(
    "skip, error",
    [
        pytest.param(skip_invalid_run, REMOVED, id="removed-key"),
        # Its link names no schedule, so nothing fails on the way to the alert.
        pytest.param(
            skip_run_of_disabled_step,
            BlockDisabledError("switched off", block_id=StoreValueBlock().id),
            id="disabled-step",
        ),
    ],
)
@pytest.mark.asyncio
async def test_a_schedule_without_an_id_is_kept_but_has_nothing_to_tell_by(
    alerts, caplog, skip, error
):
    """Logged at info, as it would otherwise warn on every tick."""
    with caplog.at_level(logging.INFO, logger=_PATH):
        await skip(_args(schedule_id=None), error)

    alerts.raise_alert_condition.assert_not_awaited()
    assert "saved without an id" in caplog.text
    assert not any(record.levelno >= logging.WARNING for record in caplog.records)


@pytest.mark.asyncio
async def test_a_run_of_a_schedule_edited_since_it_read_it_raises_nothing(
    alerts, scheduler
):
    """The schedule it read is gone, so a run of what it is now tells."""
    read_before_the_edit = _fired(scheduler).model_copy(
        update={"input_data": {"topic": "before the edit"}}
    )

    await skip_invalid_run(read_before_the_edit, REMOVED)

    alerts.raise_alert_condition.assert_not_awaited()
    alerts.resolve_alert_condition.assert_not_awaited()
    assert _notice(scheduler) is None


@pytest.mark.parametrize(
    "edit",
    [{"agent_name": "Renamed"}, {"cron": "0 7 * * *"}],
    ids=["renamed", "retimed"],
)
@pytest.mark.asyncio
async def test_a_run_of_a_schedule_renamed_or_retimed_since_it_read_it_still_tells(
    alerts, scheduler, edit
):
    """A new name or time changes no run, so the run's notice is still true,
    and its owner is told now, not a tick later (a week, on a weekly one)."""
    read_before_the_edit = _fired(scheduler)
    _store(scheduler, read_before_the_edit.model_copy(update=edit))

    await skip_invalid_run(read_before_the_edit, REMOVED)

    told = _notice(scheduler)
    assert told is not None and told.state == "told"
    assert alerts.live() == [_key(told)]


@pytest.mark.asyncio
async def test_a_run_overtaken_by_an_edit_withdraws_only_its_own_alert(
    alerts, scheduler, service_calls
):
    """Run A writes its notice and is held at its raise. The schedule gets a
    new key, which fails too, and run B of the edited schedule tells its
    owner in full. Then A raises its alert, finds the notice is B's, and
    withdraws its own alert: B's stays live, and so does B's notice."""
    real = scheduler.scheduler
    run_a = _fired(scheduler)

    async def edit_then_run_b() -> None:
        new_key = run_a.input_credentials["unreal_speech_credentials"].model_copy(
            update={"id": "key-2"}
        )
        await asyncio.to_thread(
            real.update_graph_execution_schedule,
            SCHEDULE,
            USER,
            input_credentials={"unreal_speech_credentials": new_key},
        )
        await skip_invalid_run(
            _fired(scheduler), _invalid("Unknown credentials #key-2")
        )

    alerts.before_raise = edit_then_run_b
    await skip_invalid_run(run_a, REMOVED)

    run_b = _notice(scheduler)
    assert run_b is not None and run_b.state == "told"
    assert alerts.live() == [_key(run_b)]


@pytest.mark.parametrize(
    "second",
    [
        "read before the first wrote, runs after it told",
        "read before the first wrote, runs while it raises",
        "reads and runs while the first raises",
    ],
)
@pytest.mark.asyncio
async def test_overlapping_runs_of_one_schedule_tell_the_owner_once(
    alerts, scheduler, second
):
    """A second run that read the schedule before the first wrote its notice
    finds that notice in place and leaves it. One that reads it while the
    first is still raising its alert raises that same alert. Either way only
    the first notice's alert is live."""
    first = _fired(scheduler)
    stale = _fired(scheduler)

    async def second_run() -> None:
        await skip_invalid_run(
            stale if second.startswith("read before") else _fired(scheduler),
            REMOVED,
        )

    if second.endswith("after it told"):
        await skip_invalid_run(first, REMOVED)
        await second_run()
    else:
        alerts.before_raise = second_run
        await skip_invalid_run(first, REMOVED)

    told = _notice(scheduler)
    assert told is not None and told.state == "told"
    assert alerts.live() == [_key(told)]
    raised = alerts.raise_alert_condition.await_args_list
    assert {call.kwargs["cause_key"] for call in raised} == {_key(told)}


@pytest.mark.parametrize("cleanup", ["a run starts", "inputs edited", "deleted"])
@pytest.mark.asyncio
async def test_an_alert_whose_notice_was_never_confirmed_is_still_withdrawn(
    alerts, scheduler, service_calls, cleanup
):
    """The scheduler stops under the run after it raised its alert and before
    it marked its notice ``told``. The notice was written first, so it still
    leads every cleanup to the alert."""
    scheduler.stop.add("confirm")
    with pytest.raises(_Stopped):
        await skip_invalid_run(_fired(scheduler), REMOVED)
    raised = _notice(scheduler)
    assert raised is not None and raised.state == "raising"
    assert alerts.live() == [_key(raised)]

    await _clean_up(scheduler, cleanup)

    assert alerts.live() == []


@pytest.mark.parametrize("confirm", ["answers", "fails"])
@pytest.mark.asyncio
async def test_a_schedule_deleted_while_its_alert_is_raised_keeps_no_alert(
    alerts, scheduler, service_calls, confirm
):
    """The schedule is deleted after the run wrote its notice and before it
    raised the alert, so the delete withdraws an alert that isn't there yet.
    Whether the run's confirm answers (the schedule is gone) or fails, the run
    withdraws the alert it raised: none is left about a deleted schedule."""
    real = scheduler.scheduler

    async def delete_the_schedule() -> None:
        await asyncio.to_thread(real.delete_graph_execution_schedule, SCHEDULE, USER)

    alerts.before_raise = delete_the_schedule
    if confirm == "fails":
        scheduler.fail.add("confirm")

    await skip_invalid_run(_fired(scheduler), REMOVED)

    assert real.scheduler.get_job(SCHEDULE, jobstore=STORE) is None
    alerts.raise_alert_condition.assert_awaited_once()
    assert alerts.live() == []


@pytest.mark.parametrize("lost", ["the confirm", "the raise's answer"])
@pytest.mark.asyncio
async def test_a_run_that_cannot_confirm_its_alert_withdraws_it_for_the_next_run(
    alerts, scheduler, lost
):
    """Its schedule may have been deleted under it, so the run withdraws its
    alert. The schedule is still there, its notice ``raising``, so the next
    run raises the same alert again, and the owner is told."""
    if lost == "the confirm":
        scheduler.fail.add("confirm")
    else:
        record = alerts.raise_alert_condition.side_effect
        answered: list[str] = []

        async def lands_then_fails(**raised) -> None:
            await record(**raised)
            if not answered:
                answered.append(raised["cause_key"])
                raise ConnectionError("the raise's answer was lost")

        alerts.raise_alert_condition.side_effect = lands_then_fails

    await skip_invalid_run(_fired(scheduler), REMOVED)
    pending = _notice(scheduler)
    assert pending is not None and pending.state == "raising"
    assert alerts.live() == []

    await skip_invalid_run(_fired(scheduler), REMOVED)

    told = _notice(scheduler)
    assert told is not None and told.state == "told"
    assert told.generation == pending.generation
    assert alerts.live() == [_key(told)]


@pytest.mark.parametrize("gone", ["withdrawn", "deleted"])
@pytest.mark.asyncio
async def test_a_told_notice_whose_alert_is_gone_is_raised_again(
    alerts, scheduler, gone
):
    """The confirm marked the notice told and every answer to it was lost, so
    the run withdrew its alert, as the schedule could have been deleted under
    it. Or the alert's row went (a rollback's clean-up). Either way the next
    run that fails the same way finds the notice told with no live alert, and
    raises it again under its generation: an extra alert beats runs skipped
    with no one told."""
    if gone == "withdrawn":
        scheduler.lose.add("confirm")
    await skip_invalid_run(_fired(scheduler), REMOVED)
    if gone == "deleted":
        alerts.status.clear()
    told = _notice(scheduler)
    assert told is not None and told.state == "told"
    assert alerts.live() == []

    await skip_invalid_run(_fired(scheduler), REMOVED)

    assert _notice(scheduler) == told
    assert alerts.live() == [_key(told)]
    raised = alerts.raise_alert_condition.await_args_list
    assert [call.kwargs["cause_key"] for call in raised] == [_key(told)] * 2


@pytest.mark.asyncio
async def test_a_told_notice_is_checked_once_and_then_at_most_hourly(
    alerts, scheduler, mocker: MockerFixture
):
    """Its first skip in this process asks whether the alert is live, and no
    more than once an hour after it, so a schedule that fires every minute
    costs one read an hour."""
    clock = mocker.patch(f"{_PATH}.monotonic", return_value=1000.0)
    await skip_invalid_run(_fired(scheduler), REMOVED)
    for _ in range(3):
        await skip_invalid_run(_fired(scheduler), REMOVED)
    assert alerts.alert_condition_is_live.await_count == 1

    clock.return_value += 3600
    await skip_invalid_run(_fired(scheduler), REMOVED)

    assert alerts.alert_condition_is_live.await_count == 2
    alerts.raise_alert_condition.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_check_that_cannot_be_made_tells_no_one_and_is_made_again(
    alerts, scheduler, mocker: MockerFixture
):
    """A database manager on the release before has no such call, or it is
    out: the run raises nothing, fails nothing, and the next run asks again.
    It asks without retrying, which would hold the run on a missing route for
    minutes."""
    clients = mocker.patch(
        f"{_PATH}.get_database_manager_async_client", return_value=alerts
    )
    await skip_invalid_run(_fired(scheduler), REMOVED)
    alerts.alert_condition_is_live.side_effect = ConnectionError("no such route")
    await skip_invalid_run(_fired(scheduler), REMOVED)
    alerts.alert_condition_is_live.side_effect = alerts._is_live

    await skip_invalid_run(_fired(scheduler), REMOVED)

    assert alerts.alert_condition_is_live.await_count == 2
    alerts.raise_alert_condition.assert_awaited_once()
    assert call(should_retry=False) in clients.call_args_list


@pytest.mark.asyncio
async def test_an_alert_a_new_problem_could_not_withdraw_is_withdrawn_by_the_next_run(
    alerts, scheduler
):
    """The problem changes, and the old alert's withdrawal fails. The new
    notice keeps the old generation, so the next run, which tells the owner
    nothing more, withdraws the old alert and then forgets it."""
    await skip_invalid_run(_fired(scheduler), REMOVED)
    first = _notice(scheduler)
    _fail_next_withdrawal(alerts, ConnectionError("database manager out"))
    await skip_invalid_run(_fired(scheduler), REQUIRED)
    second = _notice(scheduler)
    assert first is not None and second is not None
    assert (second.state, second.replaced) == ("told", [first.generation])
    assert alerts.live() == sorted([_key(first), _key(second)])

    await skip_invalid_run(_fired(scheduler), REQUIRED)

    assert alerts.live() == [_key(second)]
    assert _notice(scheduler) == second.model_copy(update={"replaced": []})
    assert alerts.raise_alert_condition.await_count == 2


@pytest.mark.parametrize("cleanup", ["a run starts", "inputs edited", "deleted"])
@pytest.mark.asyncio
async def test_an_alert_a_new_problem_could_not_withdraw_is_withdrawn_by_any_cleanup(
    alerts, scheduler, service_calls, cleanup
):
    await skip_invalid_run(_fired(scheduler), REMOVED)
    _fail_next_withdrawal(alerts, ConnectionError("database manager out"))
    await skip_invalid_run(_fired(scheduler), REQUIRED)
    assert len(alerts.live()) == 2

    await _clean_up(scheduler, cleanup)

    assert alerts.live() == []


@pytest.mark.asyncio
async def test_a_run_stopped_before_it_withdraws_the_old_alert_leaves_it_to_the_next(
    alerts, scheduler
):
    """The scheduler stops under the run after it wrote the new notice and
    before it withdrew the old alert. The next run raises the new alert again
    and withdraws the old one, which the notice still names."""
    await skip_invalid_run(_fired(scheduler), REMOVED)
    _fail_next_withdrawal(alerts, _Stopped())
    with pytest.raises(_Stopped):
        await skip_invalid_run(_fired(scheduler), REQUIRED)
    stopped = _notice(scheduler)
    assert stopped is not None and stopped.state == "raising"

    await skip_invalid_run(_fired(scheduler), REQUIRED)

    second = _notice(scheduler)
    assert second is not None
    assert (second.state, second.generation, second.replaced) == (
        "told",
        stopped.generation,
        [],
    )
    assert alerts.live() == [_key(second)]


@pytest.mark.asyncio
async def test_a_cleanup_cut_short_never_keeps_the_owner_from_being_told_again(
    alerts, scheduler
):
    """A run starts and its alert is withdrawn, but the notice can't be
    dropped. The notice says ``withdrawing`` by then, so when the same
    problem comes back, its owner is told again."""
    await skip_invalid_run(_fired(scheduler), REMOVED)
    scheduler.fail.add("clear")
    await note_run_started(_fired(scheduler))
    left = _notice(scheduler)
    assert left is not None and left.state == "withdrawing"
    assert alerts.live() == []

    await skip_invalid_run(_fired(scheduler), REMOVED)

    again = _notice(scheduler)
    assert again is not None and again.state == "told"
    assert alerts.live() == [_key(again)]


@pytest.mark.asyncio
async def test_a_raise_that_failed_is_raised_again_by_the_next_run(alerts, scheduler):
    """The notice is written and its raise fails. The next run finds the
    notice ``raising`` and raises the same alert, under the same key, so the
    owner is told, and the alert engine still sends it no more than once a
    day. A retry that only marked the notice ``told`` would tell no one."""
    record = alerts.raise_alert_condition.side_effect
    attempts: list[str] = []

    async def fails_once(**raised) -> None:
        attempts.append(raised["cause_key"])
        if len(attempts) == 1:
            raise ConnectionError("database manager out")
        await record(**raised)

    alerts.raise_alert_condition.side_effect = fails_once

    await skip_invalid_run(_fired(scheduler), REMOVED)
    assert alerts.live() == []
    await skip_invalid_run(_fired(scheduler), REMOVED)

    told = _notice(scheduler)
    assert told is not None and told.state == "told"
    assert attempts == [_key(told), _key(told)]
    assert alerts.live() == [_key(told)]


# The run's scheduler client retries, as each notice write is safe to send
# twice; a starting run marks its notice before it withdraws the alert, and
# drops it after.


@pytest.mark.parametrize("lost", ["mark", "confirm"])
@pytest.mark.asyncio
async def test_a_skipped_runs_write_whose_answer_is_lost_still_tells_the_owner(
    alerts, lossy, lost
):
    """The write landed, so sent again it answers as it did the first time,
    and the run ends as one that lost nothing: its owner told, once."""
    lossy.lose.add(lost)

    await skip_invalid_run(_fired(lossy), REMOVED)

    notice = _notice(lossy)
    assert lossy.sent.count(lost) == 2
    assert notice is not None and notice.state == "told"
    assert alerts.live() == [_key(notice)]
    alerts.raise_alert_condition.assert_awaited_once()


@pytest.mark.parametrize("lost", ["release", "clear"])
@pytest.mark.asyncio
async def test_a_started_runs_write_whose_answer_is_lost_still_ends_the_notice(
    alerts, lossy, lost
):
    await skip_invalid_run(_fired(lossy), REMOVED)
    told = _notice(lossy)
    lossy.lose.add(lost)

    await note_run_started(_fired(lossy))

    assert lossy.sent.count(lost) == 2
    assert _notice(lossy) is None
    assert alerts.status == {_key(told): "resolved"}


@pytest.mark.asyncio
async def test_a_run_that_cannot_mark_its_notice_withdrawing_leaves_the_alert(
    alerts, scheduler
):
    """Marked first, withdrawn second. Withdrawn first, the notice would still
    say ``told`` with its alert gone, and the same problem coming back would
    tell no one."""
    await skip_invalid_run(_fired(scheduler), REMOVED)
    told = _notice(scheduler)
    scheduler.fail.add("release")

    await note_run_started(_fired(scheduler))

    assert _notice(scheduler) == told
    assert alerts.live() == [_key(told)]


@pytest.mark.asyncio
async def test_a_withdrawal_that_fails_keeps_the_notice_for_the_next_run_to_finish(
    alerts, scheduler
):
    """Withdrawn second, dropped third. Dropped first, nothing would lead to
    the alert, and it would be sent about a schedule that runs."""
    await skip_invalid_run(_fired(scheduler), REMOVED)
    told = _notice(scheduler)
    withdraw = alerts.resolve_alert_condition.side_effect
    alerts.resolve_alert_condition.side_effect = ConnectionError("out")

    await note_run_started(_fired(scheduler))

    left = _notice(scheduler)
    assert left is not None and left.state == "withdrawing"
    assert alerts.live() == [_key(told)]

    alerts.resolve_alert_condition.side_effect = withdraw
    await note_run_started(_fired(scheduler))

    assert _notice(scheduler) is None
    assert alerts.live() == []


@pytest.mark.asyncio
async def test_a_run_that_starts_withdraws_the_alert_and_drops_the_notice(
    alerts, scheduler
):
    await skip_invalid_run(_fired(scheduler), REMOVED)
    told = _notice(scheduler)

    await note_run_started(_fired(scheduler))

    assert alerts.status == {_key(told): "resolved"}
    assert _notice(scheduler) is None


@pytest.mark.asyncio
async def test_a_run_with_nothing_to_clear_costs_no_calls(alerts, mocker):
    client = MagicMock()
    mocker.patch(f"{_PATH}.get_scheduler_client", return_value=client)

    await note_run_started(_args())

    alerts.resolve_alert_condition.assert_not_awaited()
    assert client.method_calls == []


@pytest.mark.asyncio
async def test_a_workflow_the_library_has_no_entry_for_links_to_the_library(
    alerts, scheduler
):
    alerts.get_library_agent_id_by_graph_id.return_value = None

    await skip_invalid_run(_fired(scheduler), REMOVED)

    [raised] = alerts.data.values()
    assert raised["cta_path"] == "/library"


@pytest.mark.asyncio
async def test_a_switched_off_step_is_named_and_replaced_in_the_builder(
    alerts, scheduler
):
    block = StoreValueBlock()

    await skip_run_of_disabled_step(
        _fired(scheduler), BlockDisabledError("switched off", block_id=block.id)
    )

    [raised] = alerts.data.values()
    assert (raised["problem"], raised["step"], raised["cta_path"]) == (
        "step_disabled",
        block.display_name,
        "/build?flowID=graph-1&flowVersion=3",
    )


def test_a_switched_off_block_fails_the_check_with_a_type_of_its_own(
    mocker: MockerFixture,
):
    """A ``ValueError`` still, for every handler that catches one."""
    block = StoreValueBlock()
    block.disabled = True
    mocker.patch("backend.data.graph.get_block", return_value=block)
    graph = Graph(name="g", description="", nodes=[Node(block_id=block.id)])

    with pytest.raises(BlockDisabledError) as raised:
        GraphModel._validate_graph_get_errors(graph, for_run=True)

    assert raised.value.block_id == block.id
    assert isinstance(raised.value, ValueError)


@pytest.mark.parametrize(
    "error, handler",
    [
        (REMOVED, "skip_invalid_run"),
        (BlockDisabledError("switched off", block_id="b"), "skip_run_of_disabled_step"),
    ],
)
@pytest.mark.asyncio
async def test_the_job_keeps_a_schedule_whose_run_fails_the_checks(
    mocker: MockerFixture, error: Exception, handler: str
):
    """The schedule stays, and the failure goes to the skip that tells its
    owner, not to an unschedule."""
    mocker.patch(
        f"{_SCHEDULER}.execution_utils.add_graph_execution",
        new=AsyncMock(side_effect=error),
    )
    db = MagicMock(increment_onboarding_runs=AsyncMock())
    mocker.patch(f"{_SCHEDULER}.get_database_manager_async_client", return_value=db)
    unschedule = MagicMock(delete_schedule=AsyncMock())
    mocker.patch(f"{_SCHEDULER}.get_scheduler_client", return_value=unschedule)
    skip = mocker.patch.object(scheduler_module.schedule_skips, handler, AsyncMock())
    args = _args()

    await _execute_graph(**args.model_dump(mode="json"))

    skip.assert_awaited_once_with(args, error)
    unschedule.delete_schedule.assert_not_awaited()
    db.increment_onboarding_runs.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_job_clears_the_notice_once_a_run_starts(mocker: MockerFixture):
    mocker.patch(
        f"{_SCHEDULER}.execution_utils.add_graph_execution",
        new=AsyncMock(return_value=MagicMock(id="exec-1")),
    )
    mocker.patch(
        f"{_SCHEDULER}.get_database_manager_async_client",
        return_value=MagicMock(increment_onboarding_runs=AsyncMock()),
    )
    started = mocker.patch.object(
        scheduler_module.schedule_skips, "note_run_started", AsyncMock()
    )
    args = _args(
        runs_skipped=RunsSkipped(
            problem="key_removed",
            fingerprint="f",
            since=datetime.now(timezone.utc),
            generation="g",
            state="told",
        )
    )

    await _execute_graph(**args.model_dump(mode="json"))

    started.assert_awaited_once_with(args)
