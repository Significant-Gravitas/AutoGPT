"""A new schedule's job is written only while its creator may still run
workflows where it is made: one check, asked of the database manager just
before the job is written (`_require_creator_may_run_it`), after the
validation, holding nothing across either. A change that lands between that
check and the write leaves a job that can't run, since every fire checks its
run again."""

from collections.abc import Coroutine
from datetime import datetime, timezone
from typing import Any, TypeVar
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.executor import scheduler as scheduler_module
from backend.executor import utils as execution_utils
from backend.executor.scheduler import Scheduler
from backend.executor.scheduler import _require_creator_may_run_it as _the_check
from backend.util.exceptions import ScheduleCreatorAccessRevoked

_CREATE = {
    "user_id": "user-1",
    "graph_id": "graph-1",
    "graph_version": 1,
    "cron": "0 9 * * *",
    "input_data": {},
    "input_credentials": {},
    "user_timezone": "UTC",
    "organization_id": "org-1",
    "team_id": "team-1",
}

T = TypeVar("T")


def _run_to_its_end(
    coroutine: Coroutine[Any, Any, T], *_args: Any, **_kwargs: Any
) -> T:
    """`run_async` for this test: run *coroutine* to its end, stepped by hand.
    It awaits only stand-ins, which never suspend, so it needs no event loop;
    `asyncio.run` would make one and then unset the thread's."""
    try:
        coroutine.send(None)
    except StopIteration as finished:
        return finished.value
    coroutine.close()
    raise AssertionError("The coroutine suspended: it awaits more than stand-ins")


def _job() -> MagicMock:
    job = MagicMock()
    job.id = "job-1"
    job.name = "Morning run"
    job.next_run_time = datetime(2026, 12, 15, 9, 0, tzinfo=timezone.utc)
    job.trigger.timezone = "UTC"
    return job


@pytest.fixture(autouse=True)
def _creators_may_still_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    """The real check, in place of the stand-in every other executor test
    has (`conftest`)."""
    monkeypatch.setattr(scheduler_module, "_require_creator_may_run_it", _the_check)


@pytest.mark.parametrize("may_run", [True, False], ids=["may run", "may not"])
def test_a_job_is_written_only_while_its_creator_may_run_workflows_there(
    may_run: bool,
):
    order: list[str] = []
    access = AsyncMock(side_effect=lambda *_: order.append("checked") or may_run)
    validate = AsyncMock(side_effect=lambda **_: order.append("validated"))
    scheduler = Scheduler(register_system_tasks=False)

    def persist(**_kwargs) -> MagicMock:
        order.append("written")
        return _job()

    with (
        patch.object(
            scheduler_module,
            "get_database_manager_async_client",
            return_value=MagicMock(has_live_resource_access=access),
        ),
        patch.object(scheduler_module, "run_async", side_effect=_run_to_its_end),
        patch.object(
            execution_utils, "validate_and_construct_node_execution_input", validate
        ),
        patch.object(scheduler_module, "_record_graph_schedule_created"),
        patch.object(scheduler, "_persist_schedule", side_effect=persist),
    ):
        if may_run:
            scheduler.add_graph_execution_schedule(**_CREATE)
        else:
            with pytest.raises(ScheduleCreatorAccessRevoked):
                scheduler.add_graph_execution_schedule(**_CREATE)

    access.assert_awaited_once_with("user-1", "org-1", "team-1", "execute")
    assert order == (
        ["validated", "checked", "written"] if may_run else ["validated", "checked"]
    )
