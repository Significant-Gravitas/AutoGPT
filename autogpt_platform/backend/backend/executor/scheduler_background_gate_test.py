"""A schedule's firing asks the start gate (`backend.api.org_rollout.
background_start_refusal`) about the scope its run would start in. The gate's
own cases are in ``backend/api/org_rollout_background_*test.py``."""

from types import SimpleNamespace

from backend.executor import scheduler


async def test_a_legacy_unscoped_schedule_is_gated_with_the_scope_it_resolves_to(
    mocker,
):
    """A schedule saved before schedules had a scope names no org or team.
    Its firing resolves one from the workflow's library entry, and the gate is
    asked about that scope, never about none: asked about none, it would
    refuse every legacy schedule of an account with organizations off."""
    gate = mocker.patch(
        "backend.executor.scheduler.background_start_refusal",
        new=mocker.AsyncMock(return_value=None),
    )
    db = mocker.MagicMock()
    db.resolve_unique_library_agent_scope = mocker.AsyncMock(
        return_value=("org-1", "team-1")
    )
    db.has_live_resource_access = mocker.AsyncMock(return_value=True)
    db.increment_onboarding_runs = mocker.AsyncMock()
    mocker.patch.object(scheduler, "get_database_manager_async_client", return_value=db)
    started = mocker.patch.object(
        scheduler.execution_utils,
        "add_graph_execution",
        new=mocker.AsyncMock(return_value=SimpleNamespace(id="run-1")),
    )
    mocker.patch.object(
        scheduler.schedule_skips, "note_run_started", new=mocker.AsyncMock()
    )
    mocker.patch.object(scheduler.product_analytics, "track_schedule_fired")
    args = scheduler.GraphExecutionJobArgs(
        schedule_id="schedule-1",
        user_id="owner",
        graph_id="graph-1",
        graph_version=1,
        cron="0 9 * * *",
        input_data={},
    )

    await scheduler._execute_graph(**args.model_dump())

    gate.assert_awaited_once_with("owner", "org-1", "team-1")
    assert (
        started.await_args.kwargs["organization_id"],
        started.await_args.kwargs["team_id"],
    ) == ("org-1", "team-1")
