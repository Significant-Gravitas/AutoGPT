"""Common test fixtures for executor tests.

Note: Common fixtures like ``test_user_id`` are defined in the parent
conftest.py (``backend/conftest.py``) and are available here automatically.
"""

import asyncio
import threading
from collections.abc import Iterator

import pytest

from backend.executor import manager
from backend.executor.manager import ExecutionProcessor
from backend.integrations.creds_manager import IntegrationCredentialsManager


@pytest.fixture
def processor() -> Iterator[ExecutionProcessor]:
    """An executor worker with its node-execution and node-evaluation loops
    and its credentials manager, as `on_graph_executor_start` sets it up."""
    proc = ExecutionProcessor()
    proc.creds_manager = IntegrationCredentialsManager()
    loops = [asyncio.new_event_loop() for _ in range(2)]
    threads = [threading.Thread(target=loop.run_forever, daemon=True) for loop in loops]
    for thread in threads:
        thread.start()
    proc.node_execution_loop, proc.node_evaluation_loop = loops
    yield proc
    for loop, thread in zip(loops, threads):
        # Closes the async Redis clients the loop's code opened, as asyncio.run
        # does; loop.close() alone leaves them open (#17087).
        asyncio.run_coroutine_threadsafe(loop.shutdown_asyncgens(), loop).result(10)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)
        loop.close()


@pytest.fixture
def _no_credit_check(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(manager.settings.config, "enable_credit", False)


@pytest.fixture(autouse=True)
def _bypass_paywall(mocker):
    """Make every executor test treat the user as entitled by default.

    ``add_graph_execution`` raises ``UserPaywalledError`` when the
    entitlement check refuses the user in the run's org. Tests in this module
    pass synthetic user_ids and orgs with no rows behind them, so the lookup
    would fail or refuse. Tests of the check itself live beside
    ``backend/data/entitlement.py``.
    """
    # Patch the *bound* name in executor.utils, where the gate fires.
    mocker.patch(
        "backend.executor.utils.require_entitlement",
        new=mocker.AsyncMock(return_value=None),
    )


@pytest.fixture(autouse=True)
def _no_bans(mocker):
    """No owner is banned or closed unless a test says so. Without this the
    lookup goes to a DatabaseManager these tests don't run, and waits out its
    retries."""
    for module in (
        "backend.executor.utils",
        "backend.executor.scheduler",
        "backend.copilot.turn_queue",
    ):
        mocker.patch(
            f"{module}.is_user_refused", new=mocker.AsyncMock(return_value=False)
        )


@pytest.fixture(autouse=True)
def _no_ended_org_plans(mocker):
    """No organization's plan has ended unless a test says so. Without this
    the lookup goes to a plan cache and DatabaseManager these tests don't run,
    and waits out its retries."""
    for module in ("backend.executor.scheduler", "backend.copilot.turn_queue"):
        mocker.patch(
            f"{module}.org_plan_has_ended", new=mocker.AsyncMock(return_value=False)
        )


@pytest.fixture(autouse=True)
def _organizations_on_for_schedules(mocker):
    """A schedule's firing may start its run, a workflow's or an Otto turn's,
    unless a test says otherwise.
    Without this the start gate (`backend.api.org_rollout.background_start_refusal`)
    looks the owner up through a DatabaseManager these tests don't run, and
    waits out its retries. The gate's own tests are beside it, in
    ``backend/api/org_rollout_background_*test.py``."""
    mocker.patch(
        "backend.executor.scheduler.background_start_refusal",
        new=mocker.AsyncMock(return_value=None),
    )


@pytest.fixture(autouse=True)
def _creators_may_still_schedule(mocker):
    """A new schedule's creator may still run workflows where it is made,
    unless a test says otherwise. Without this the check made just before
    its job is written (`backend.executor.scheduler._require_creator_may_run_it`)
    asks a DatabaseManager these tests don't run. Its own tests are in
    ``scheduler_creator_check_test.py``."""
    mocker.patch("backend.executor.scheduler._require_creator_may_run_it")


@pytest.fixture(autouse=True)
def _default_team_untenanted(mocker):
    """Default the born-tenanted fallback to a no-op for executor tests.

    ``add_graph_execution`` now resolves the user's default org/team via
    ``get_user_default_team`` when no organization_id is passed on the create
    path. Executor tests use synthetic user_ids with no personal org, so let
    the resolver return ``(None, None)`` by default — the row stays untenanted,
    matching the pre-fallback behavior every existing test asserts. Tests that
    exercise the fallback override this patch with an explicit org/team.

    Patched at the source module because ``add_graph_execution`` does a
    call-time ``from backend.api.features.orgs.db import get_user_default_team``.
    """
    mocker.patch(
        "backend.api.features.orgs.db.get_user_default_team",
        new=mocker.AsyncMock(return_value=(None, None)),
    )


@pytest.fixture(autouse=True)
def _runners_belong_to_their_org(mocker):
    """Treat the runner as a member of the org/team a run is given.

    ``add_graph_execution`` keeps a run's org/team only if the user belongs to
    it, and checks that against the database. Executor tests use synthetic
    users and orgs, so by default the check passes the given pair through.
    Tests of a run given someone else's org override this patch.
    """
    mocker.patch(
        "backend.executor.utils.resolve_member_tenancy",
        new=mocker.AsyncMock(
            side_effect=lambda user_id, org_id, team_id: (org_id, team_id)
        ),
    )


@pytest.fixture(autouse=True)
def _turn_owners_belong_to_their_org(mocker):
    """Treat a scheduled copilot turn's owner as a member of the org/team it was
    scheduled in. Tests of an owner who has left override the returned mock."""
    orgs = mocker.MagicMock()
    orgs.has_live_resource_access = mocker.AsyncMock(return_value=True)
    orgs.get_user_default_team = mocker.AsyncMock(return_value=(None, None))
    mocker.patch(
        "backend.executor.scheduler.get_database_manager_async_client",
        return_value=orgs,
    )
    return orgs


@pytest.fixture(autouse=True)
def _orgs_are_not_personal(mocker):
    """Treat every org a run is given as a team org, whose balance pays.

    ``add_graph_execution`` reads the org's personal owner to decide which
    ledger the run bills. Tests of a run in its user's personal org override it.
    """
    lookup = mocker.MagicMock()
    lookup.get_personal_org_owner = mocker.AsyncMock(return_value=None)
    return mocker.patch("backend.executor.utils.credit_db", return_value=lookup)


@pytest.fixture(autouse=True)
def _no_teams_experts(mocker):
    """No expert is a team's, for the same reason: whose it is would be asked of
    a DatabaseManager these tests don't run. A team's experts are tested on a
    real one, in ``api/request_path/team_expert_connections_test.py``."""
    mocker.patch(
        "backend.integrations.expert_connections._is_teams",
        new=mocker.AsyncMock(return_value=False),
    )
