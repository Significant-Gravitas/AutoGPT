"""The calls that hold a live-tenancy barrier across a call outside the
database keep a request's bounds (`backend.data.outside_call_barriers`). The
list is pinned here, so a call joins it or leaves it only with this test, and
each call on it is checked to open its barriers with those bounds. The slow
provider case, against Postgres, is in `outside_call_barriers_db_test.py`."""

from collections.abc import Callable, Coroutine
from types import ModuleType
from typing import Any

import pytest

from backend.api.features.experts import scheduling
from backend.api.features.library import triggers
from backend.data import acting_for as acting_for_module
from backend.data import scoped_writes, tenancy
from backend.data.acting_for import ActingFor
from backend.data.db_manager import DatabaseManager
from backend.data.outside_call_barriers import (
    ACROSS_OUTSIDE_CALLS,
    holds_its_barrier_across_outside_calls,
    keeps_request_bounds,
    request_bounds_kept,
)
from backend.data.scoped_writes import ScopedWriteRefused


def test_the_list_is_the_four_calls_that_hold_a_barrier_across_an_outside_call():
    """PR 4 or 5 moves each one's outside call out of its barrier and takes
    it off the list; nothing else joins it."""
    assert ACROSS_OUTSIDE_CALLS == {
        "backend.api.features.library.triggers.setup_triggered_preset",
        "backend.api.features.library.triggers.update_triggered_preset",
        "backend.api.features.library.triggers.delete_preset_with_webhook_cleanup",
        "backend.api.features.experts.scheduling.create_workflow_schedule",
    }


class _Stopped(Exception):
    """Ends a call at its first barrier, once the barrier has seen it."""


class _FirstBarrier:
    """Stands in for the barrier a call opens first: notes whether the call
    keeps a request's bounds there, and stops it."""

    def __init__(self, seen: list[bool], answer: bool | None = None) -> None:
        self.seen = seen
        self.answer = answer

    def __call__(self, *_args: Any, **_kwargs: Any) -> "_FirstBarrier":
        return self

    async def __aenter__(self) -> bool:
        self.seen.append(keeps_request_bounds())
        if self.answer is None:
            raise _Stopped()
        return self.answer

    async def __aexit__(self, *_exc: object) -> None:
        return None


# Each listed call: its module, the barrier it opens first there, and a call
# that reaches that barrier.
_CALLS: dict[str, tuple[ModuleType, str, Callable[[], Coroutine[Any, Any, object]]]] = {
    "setup_triggered_preset": (
        triggers,
        "live_resource_access_barrier",
        lambda: triggers.setup_triggered_preset(
            user_id="user-1",
            graph_id="graph-1",
            graph_version=1,
            name="Inbound",
            description="",
            trigger_config={},
            agent_credentials={},
            organization_id="org-1",
            team_id="team-1",
        ),
    ),
    "update_triggered_preset": (
        triggers,
        "live_resource_access_barrier",
        lambda: triggers.update_triggered_preset(
            user_id="user-1",
            preset_id="preset-1",
            organization_id="org-1",
            team_id="team-1",
        ),
    ),
    "delete_preset_with_webhook_cleanup": (
        triggers,
        "live_resource_access_barrier",
        lambda: triggers.delete_preset_with_webhook_cleanup(
            user_id="user-1",
            preset_id="preset-1",
            organization_id="org-1",
            team_id="team-1",
        ),
    ),
    "create_workflow_schedule": (
        scheduling,
        "agent_graph_attachment_barrier",
        lambda: scheduling.create_workflow_schedule(
            workflow_row_id="row-1",
            expert_id="expert-1",
            user_id="user-1",
            cron="0 * * * *",
            graph_id="graph-1",
            graph_version=1,
            name="Daily",
            user_timezone="UTC",
        ),
    ),
}


@pytest.mark.parametrize("name", sorted(_CALLS))
async def test_each_listed_call_opens_its_barriers_with_a_requests_bounds(
    name: str, monkeypatch: pytest.MonkeyPatch
):
    module, barrier, call = _CALLS[name]
    seen: list[bool] = []
    monkeypatch.setattr(module, barrier, _FirstBarrier(seen))

    with pytest.raises(_Stopped):
        await call()

    assert seen == [True]
    assert keeps_request_bounds() is False


def test_a_call_off_the_list_cant_keep_a_requests_bounds():
    """A new barrier held across an outside call moves that call out of it
    instead of joining the list unnoticed."""

    async def schedule_a_follow_up() -> None:
        return None

    with pytest.raises(TypeError, match="isn't in ACROSS_OUTSIDE_CALLS"):
        holds_its_barrier_across_outside_calls(schedule_a_follow_up)


def test_work_that_outlives_a_listed_call_has_bounds_of_its_own():
    """Work a listed call starts and that outlives it, as background work does
    (`context_without_live_tenancy_scopes`), doesn't keep the call's bounds."""
    with request_bounds_kept():
        outliving = tenancy.context_without_live_tenancy_scopes()
        assert keeps_request_bounds() is True

    assert outliving.run(keeps_request_bounds) is False


@pytest.mark.parametrize(
    "name, kept",
    [
        ("setup_triggered_preset", True),
        ("update_triggered_preset", True),
        ("delete_preset_with_webhook_cleanup", True),
        ("upsert_execution_output", False),
    ],
)
async def test_the_database_managers_check_keeps_a_listed_writes_bounds(
    name: str, kept: bool, monkeypatch: pytest.MonkeyPatch
):
    """When a call names the scope it writes for, the barrier the database
    manager opens around the write is the first, so it keeps a request's
    bounds for a listed write as the write's own barriers do."""
    seen: list[bool] = []
    monkeypatch.setattr(
        scoped_writes, "live_resource_access_barrier", _FirstBarrier(seen, False)
    )
    token = acting_for_module._call_scope_header.set(
        ActingFor(
            user_id="user-1", organization_id="org-1", team_id=None, access="create"
        ).model_dump_json()
    )
    try:
        with pytest.raises(ScopedWriteRefused):
            await vars(DatabaseManager)[name]()
    finally:
        acting_for_module._call_scope_header.reset(token)

    assert seen == [kept]
