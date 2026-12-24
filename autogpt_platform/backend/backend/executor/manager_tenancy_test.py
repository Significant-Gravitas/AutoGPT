import threading
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from prometheus_client import REGISTRY

from backend.data.acting_for import ActingFor
from backend.data.db_accessors import LiveResourceAccessRevoked
from backend.data.execution import (
    ExecutionContext,
    ExecutionStatus,
    GraphExecutionEntry,
    NodeExecutionEntry,
)
from backend.data.model import GraphExecutionStats
from backend.data.scoped_writes import ScopedWriteRefused
from backend.executor.manager import (
    LOCKS_HELD_AT_BILLING,
    ExecutionProcessor,
    _generate_execution_activity,
    _handle_completion_communications,
    _has_live_execution_access,
    _moderate_execution_inputs,
    _moderate_execution_outputs,
)
from backend.executor.run_scope_test_support import RUN_SCOPE, named_scope
from backend.util.exceptions import (
    ExecutionFailureReason,
    InsufficientBalanceError,
    ScopeLocksBusyError,
)


def _graph_execution():
    return GraphExecutionEntry(
        user_id="user-1",
        graph_exec_id="exec-1",
        graph_id="graph-1",
        graph_version=1,
        execution_context=ExecutionContext(
            organization_id="org-1",
            team_id="team-1",
        ),
    )


def _execution_meta(**overrides):
    values = {
        "id": "exec-1",
        "user_id": "user-1",
        "graph_id": "graph-1",
        "graph_version": 1,
        "organization_id": "org-1",
        "team_id": "team-1",
        "status": ExecutionStatus.QUEUED,
        "stats": None,
    }
    values.update(overrides)
    return MagicMock(**values)


def test_live_execution_access_uses_persisted_scope():
    db_client = MagicMock()
    db_client.has_live_resource_access.return_value = False
    graph_exec = _graph_execution()

    assert _has_live_execution_access(db_client, graph_exec) is False
    db_client.has_live_resource_access.assert_called_once_with(
        "user-1", "org-1", "team-1", "execute"
    )


def test_revoked_execution_is_terminated_before_worker_start():
    db_client = MagicMock()
    db_client.get_graph_execution_meta.return_value = _execution_meta()
    db_client.has_live_resource_access.return_value = False
    processor = ExecutionProcessor()
    processor._on_graph_execution = MagicMock()

    with (
        patch("backend.executor.manager.get_db_client", return_value=db_client),
        patch("backend.executor.manager.update_graph_execution_state") as update,
    ):
        processor.on_graph_execution(_graph_execution(), threading.Event(), MagicMock())

    processor._on_graph_execution.assert_not_called()
    update.assert_called_once_with(
        db_client=db_client,
        graph_exec_id="exec-1",
        status=ExecutionStatus.TERMINATED,
    )


def test_persisted_scope_replaces_stale_queue_scope_before_authorization():
    db_client = MagicMock()
    db_client.get_graph_execution_meta.return_value = _execution_meta()
    db_client.has_live_resource_access.return_value = False
    execution = _graph_execution()
    execution.execution_context.organization_id = None
    execution.execution_context.team_id = "wrong-team"
    processor = ExecutionProcessor()
    processor._on_graph_execution = MagicMock()

    with (
        patch("backend.executor.manager.get_db_client", return_value=db_client),
        patch("backend.executor.manager.update_graph_execution_state"),
    ):
        processor.on_graph_execution(execution, threading.Event(), MagicMock())

    db_client.has_live_resource_access.assert_called_once_with(
        "user-1", "org-1", "team-1", "execute"
    )
    processor._on_graph_execution.assert_not_called()


def test_mismatched_queue_identity_is_rejected_before_authorization():
    db_client = MagicMock()
    db_client.get_graph_execution_meta.return_value = _execution_meta(
        graph_id="persisted-graph"
    )
    processor = ExecutionProcessor()
    processor._on_graph_execution = MagicMock()

    with patch("backend.executor.manager.get_db_client", return_value=db_client):
        processor.on_graph_execution(_graph_execution(), threading.Event(), MagicMock())

    db_client.has_live_resource_access.assert_not_called()
    db_client.update_graph_execution_start_time.assert_not_called()
    processor._on_graph_execution.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "operation",
    [_moderate_execution_inputs, _moderate_execution_outputs],
)
async def test_denied_moderation_access_never_reaches_automod(operation):
    db_client = MagicMock()
    db_client.has_live_resource_access = AsyncMock(return_value=False)

    with (
        patch("backend.executor.manager.get_db_async_client", return_value=db_client),
        patch(
            "backend.executor.manager.automod_manager.moderate_graph_execution_inputs",
            new_callable=AsyncMock,
        ) as moderate_inputs,
        patch(
            "backend.executor.manager.automod_manager.moderate_graph_execution_outputs",
            new_callable=AsyncMock,
        ) as moderate_outputs,
    ):
        with pytest.raises(LiveResourceAccessRevoked):
            await operation(_graph_execution())

    moderate_inputs.assert_not_called()
    moderate_outputs.assert_not_called()


@pytest.mark.asyncio
async def test_denied_activity_access_never_fetches_or_sends_execution_content():
    db_client = MagicMock()
    db_client.has_live_resource_access = AsyncMock(return_value=False)

    with (
        patch("backend.executor.manager.get_db_async_client", return_value=db_client),
        patch(
            "backend.executor.manager.generate_activity_status_for_execution",
            new_callable=AsyncMock,
        ) as generate,
    ):
        with pytest.raises(LiveResourceAccessRevoked):
            await _generate_execution_activity(
                _graph_execution(),
                GraphExecutionStats(),
                ExecutionStatus.COMPLETED,
            )

    generate.assert_not_called()


def test_a_run_whose_access_is_gone_posts_nothing_at_completion():
    db_client = MagicMock()
    db_client.has_live_resource_access.return_value = False

    with (
        patch("backend.executor.manager.expert_posts.handle_expert_run_post") as post,
        patch(
            "backend.executor.manager.activity_events.handle_run_completed"
        ) as activity,
        patch(
            "backend.executor.manager.product_analytics.handle_run_finished"
        ) as analytics,
    ):
        result = _handle_completion_communications(
            db_client,
            _graph_execution(),
            ExecutionStatus.COMPLETED,
            GraphExecutionStats(),
            MagicMock(),
        )

    assert result is False
    db_client.has_live_resource_access.assert_called_once_with(
        "user-1", "org-1", "team-1", "execute"
    )
    post.assert_not_called()
    activity.assert_not_called()
    analytics.assert_not_called()


def test_the_completion_posts_are_written_for_the_runs_scope():
    """The expert's post and the activity entry name the run's scope, so the
    database manager checks each in its call; the analytics event, sent
    outside our database, is no write of ours."""
    db_client = MagicMock()
    db_client.has_live_resource_access.return_value = True
    named: dict[str, ActingFor | None] = {}

    with (
        patch(
            "backend.executor.manager.expert_posts.handle_expert_run_post",
            side_effect=lambda *_: named.setdefault("post", named_scope()),
        ),
        patch(
            "backend.executor.manager.activity_events.handle_run_completed",
            side_effect=lambda *_: named.setdefault("activity", named_scope()),
        ),
        patch(
            "backend.executor.manager.product_analytics.handle_run_finished",
            side_effect=lambda *_: named.setdefault("analytics", named_scope()),
        ),
    ):
        result = _handle_completion_communications(
            db_client,
            _graph_execution(),
            ExecutionStatus.COMPLETED,
            GraphExecutionStats(),
            MagicMock(),
        )

    assert result is True
    assert named == {"post": RUN_SCOPE, "activity": RUN_SCOPE, "analytics": None}
    assert named_scope() is None


def _queued_node_execution() -> NodeExecutionEntry:
    return NodeExecutionEntry(
        user_id="user-1",
        graph_exec_id="exec-1",
        graph_id="graph-1",
        graph_version=1,
        node_exec_id="node-exec-1",
        node_id="node-1",
        block_id="block-1",
        inputs={},
        execution_context=ExecutionContext(
            organization_id="org-1",
            team_id="team-1",
        ),
    )


def _run_dispatch(
    processor,
    db_client,
    graph_exec,
    completed=None,
    node_status=None,
    stats=None,
    log_metadata=None,
):
    if completed is None:
        completed = MagicMock()
        completed.result.return_value = None
    processor._cleanup_graph_execution = MagicMock()

    def complete_coroutine(coroutine, _loop):
        coroutine.close()
        return completed

    with (
        patch("backend.executor.manager.get_db_client", return_value=db_client),
        patch("backend.executor.manager.settings.config.enable_credit", False),
        patch("backend.executor.manager.increment_execution_count", return_value=1),
        patch("backend.executor.manager.billing.handle_low_balance"),
        patch(
            "backend.executor.manager.asyncio.run_coroutine_threadsafe",
            side_effect=complete_coroutine,
        ),
        patch(
            "backend.executor.manager.update_node_execution_status",
            new=node_status or MagicMock(),
        ),
        patch("backend.executor.manager.clean_exec_files"),
    ):
        return processor._on_graph_execution(
            graph_exec=graph_exec,
            cancel=threading.Event(),
            log_metadata=log_metadata or MagicMock(),
            execution_stats=stats or GraphExecutionStats(),
            cluster_lock=MagicMock(),
        )[1]


def test_a_refused_charge_ends_the_node_terminated_and_starts_nothing():
    """The database manager refused the node's pre-flight charge: the run's
    user has no access where it runs any more. The node ends TERMINATED, the
    run stops, and the node never starts."""
    db_client = MagicMock()
    queued = MagicMock()
    queued.to_node_execution_entry.return_value = _queued_node_execution()
    db_client.get_node_executions.return_value = [queued]
    db_client.has_live_resource_access.return_value = True
    processor = ExecutionProcessor()
    processor.node_evaluation_loop = MagicMock()
    processor.node_execution_loop = MagicMock()
    processor.on_node_execution = MagicMock()

    status = MagicMock()

    with patch(
        "backend.executor.manager.billing.charge_usage",
        side_effect=ScopedWriteRefused("workspace_access_revoked"),
    ):
        ended = _run_dispatch(
            processor, db_client, _graph_execution(), node_status=status
        )

    assert ended == ExecutionStatus.TERMINATED
    status.assert_any_call(
        db_client=db_client,
        exec_id="node-exec-1",
        status=ExecutionStatus.TERMINATED,
    )
    processor.on_node_execution.assert_not_called()


def test_a_charge_whose_locks_stay_held_fails_the_node_and_pages_nobody():
    """A change kept the scope's locks held through every try of the node's
    pre-flight charge. The node fails, saying to run the workflow again, the
    run ends FAILED with that message, the node never starts, and no
    unknown-error alert is sent."""
    db_client = MagicMock()
    queued = MagicMock()
    queued.to_node_execution_entry.return_value = _queued_node_execution()
    db_client.get_node_executions.return_value = [queued]
    db_client.has_live_resource_access.return_value = True
    processor = ExecutionProcessor()
    processor.node_evaluation_loop = MagicMock()
    processor.node_execution_loop = MagicMock()
    processor.on_node_execution = MagicMock()
    status = MagicMock()

    with (
        patch(
            "backend.executor.manager.billing.charge_usage",
            side_effect=ScopeLocksBusyError("A lock this call needs stayed held"),
        ),
        patch("backend.executor.manager.send_rate_limited_discord_alert") as alert,
    ):
        ended = _run_dispatch(
            processor, db_client, _graph_execution(), node_status=status
        )

    assert ended == ExecutionStatus.FAILED
    assert processor.execution_stats.error == LOCKS_HELD_AT_BILLING
    # Keyed by an id minted for it, so a resend after a lost answer stores
    # the error output once.
    output_id = db_client.upsert_execution_output.call_args.kwargs.get("output_id")
    db_client.upsert_execution_output.assert_called_once_with(
        node_exec_id="node-exec-1",
        output_name="error",
        output_data=LOCKS_HELD_AT_BILLING,
        output_id=output_id,
    )
    assert uuid.UUID(output_id).version == 4
    status.assert_any_call(
        db_client=db_client,
        exec_id="node-exec-1",
        status=ExecutionStatus.FAILED,
    )
    processor.on_node_execution.assert_not_called()
    alert.assert_not_called()


@pytest.mark.parametrize("failing", ["error output", "status"])
def test_a_busy_charge_whose_failure_cant_be_recorded_still_pages_nobody(
    failing: str,
):
    """Recording the node's failure after a busy charge is best effort: a
    write that fails there is logged, the other is still made, and the run
    still ends FAILED without the unknown-error alert."""
    db_client = MagicMock()
    queued = MagicMock()
    queued.to_node_execution_entry.return_value = _queued_node_execution()
    db_client.get_node_executions.return_value = [queued]
    db_client.has_live_resource_access.return_value = True
    processor = ExecutionProcessor()
    processor.node_evaluation_loop = MagicMock()
    processor.node_execution_loop = MagicMock()
    processor.on_node_execution = MagicMock()
    status = MagicMock()
    gone = ConnectionError("The database manager is gone")
    if failing == "error output":
        db_client.upsert_execution_output.side_effect = gone
    else:
        status.side_effect = gone

    with (
        patch(
            "backend.executor.manager.billing.charge_usage",
            side_effect=ScopeLocksBusyError("A lock this call needs stayed held"),
        ),
        patch("backend.executor.manager.send_rate_limited_discord_alert") as alert,
    ):
        ended = _run_dispatch(
            processor, db_client, _graph_execution(), node_status=status
        )

    assert ended == ExecutionStatus.FAILED
    assert processor.execution_stats.error == LOCKS_HELD_AT_BILLING
    db_client.upsert_execution_output.assert_called_once()
    status.assert_called_once()
    alert.assert_not_called()


@pytest.mark.parametrize("refused", ["expert post", "activity entry"])
def test_a_refused_completion_post_stops_the_rest_and_the_analytics_event(
    refused: str,
):
    """The run's user lost access between the check before the posts and a
    post's own check, so that post is refused. Nothing after it is written or
    sent, the analytics event included, and the posts report themselves
    skipped, as when access is gone before the first."""
    db_client = MagicMock()
    db_client.has_live_resource_access.return_value = True
    refusal = ScopedWriteRefused("workspace_access_revoked")
    if refused == "activity entry":
        db_client.create_activity_event.side_effect = refusal

    with (
        patch(
            "backend.executor.expert_posts._post_run_result",
            side_effect=refusal if refused == "expert post" else None,
        ),
        patch(
            "backend.executor.manager.product_analytics.handle_run_finished"
        ) as analytics,
    ):
        result = _handle_completion_communications(
            db_client,
            _graph_execution(),
            ExecutionStatus.COMPLETED,
            GraphExecutionStats(),
            _execution_meta(status=ExecutionStatus.COMPLETED, expert_id=None),
        )

    assert result is False
    analytics.assert_not_called()
    assert db_client.create_activity_event.call_count == (
        0 if refused == "expert post" else 1
    )


@pytest.mark.parametrize("redispatched", [False, True], ids=["charge", "resumed hold"])
def test_the_pre_flight_charge_is_made_for_the_nodes_scope(redispatched: bool):
    """The charge names the node's scope, so the database manager checks it
    in the call that debits."""
    db_client = MagicMock()
    queued = MagicMock()
    node = _queued_node_execution()
    if redispatched:
        node.redispatched_from = ExecutionStatus.REVIEW
    queued.to_node_execution_entry.return_value = node
    db_client.get_node_executions.return_value = [queued]
    db_client.has_live_resource_access.return_value = True
    db_client.has_pending_reviews_for_graph_exec.return_value = False
    processor = ExecutionProcessor()
    processor.node_evaluation_loop = MagicMock()
    processor.node_execution_loop = MagicMock()
    processor.on_node_execution = MagicMock()
    named: list[ActingFor | None] = []

    def charge(**_kwargs):
        named.append(named_scope())
        return 5, 95, 5

    def resumed_hold(_node):
        named.append(named_scope())
        return 5

    async def node_execution(**_kwargs):
        return None

    processor.on_node_execution.side_effect = node_execution
    node_run = MagicMock()
    node_run.result.return_value = None

    with (
        patch("backend.executor.manager.billing.charge_usage", side_effect=charge),
        patch(
            "backend.executor.manager.billing.redispatch_reconcile_baseline",
            side_effect=resumed_hold,
        ),
    ):
        status = _run_dispatch(processor, db_client, _graph_execution(), node_run)

    assert status == ExecutionStatus.COMPLETED
    assert named == [RUN_SCOPE]
    assert named_scope() is None


@pytest.mark.parametrize("kept_access", [True, False], ids=["kept", "lost"])
def test_a_run_reads_its_access_once_more_after_its_last_step(kept_access: bool):
    """With AutoMod off, nothing else reads the run's access after its last
    step. A user who lost it while that step ran ends the run TERMINATED; one
    who kept it ends it COMPLETED."""
    db_client = MagicMock()
    queued = MagicMock()
    queued.to_node_execution_entry.return_value = _queued_node_execution()
    db_client.get_node_executions.return_value = [queued]
    db_client.has_pending_reviews_for_graph_exec.return_value = False
    reads: list[bool] = []

    def access(*_args) -> bool:
        reads.append(True if not reads else kept_access)
        return reads[-1]

    db_client.has_live_resource_access.side_effect = access
    processor = ExecutionProcessor()
    processor.node_evaluation_loop = MagicMock()
    processor.node_execution_loop = MagicMock()

    async def node_execution(**_kwargs):
        return None

    processor.on_node_execution = MagicMock(side_effect=node_execution)
    node_run = MagicMock()
    node_run.result.return_value = None

    with (
        patch("backend.executor.manager.billing.charge_usage", return_value=(0, 0, 0)),
        patch(
            "backend.executor.manager.automod_manager",
            MagicMock(config=MagicMock(enabled=False)),
        ),
    ):
        status = _run_dispatch(processor, db_client, _graph_execution(), node_run)

    assert (status, reads) == (
        ExecutionStatus.COMPLETED if kept_access else ExecutionStatus.TERMINATED,
        [True, kept_access],
    )


def test_a_run_that_failed_keeps_its_failure_after_its_user_lost_access():
    """A run that ended on an error, here a charge the balance couldn't
    cover, ends FAILED whatever its user's access is by then: the read after
    the last step only stops a run that would otherwise end COMPLETED."""
    db_client = MagicMock()
    queued = MagicMock()
    queued.to_node_execution_entry.return_value = _queued_node_execution()
    db_client.get_node_executions.return_value = [queued]
    reads: list[bool] = []

    def access(*_args) -> bool:
        reads.append(not reads)
        return reads[-1]

    db_client.has_live_resource_access.side_effect = access
    processor = ExecutionProcessor()
    processor.node_evaluation_loop = MagicMock()
    processor.node_execution_loop = MagicMock()
    processor.on_node_execution = MagicMock()
    unaffordable = InsufficientBalanceError("Not enough credits", "user-1", 0, 5)

    with (
        patch(
            "backend.executor.manager.billing.charge_usage", side_effect=unaffordable
        ),
        patch("backend.executor.manager.billing.handle_insufficient_funds_notif"),
        patch(
            "backend.executor.manager.automod_manager",
            MagicMock(config=MagicMock(enabled=False)),
        ),
    ):
        status = _run_dispatch(
            processor, db_client, _graph_execution(), node_status=MagicMock()
        )

    assert (status, reads) == (ExecutionStatus.FAILED, [True])


def test_a_charge_refused_for_want_of_credit_keys_its_error_output():
    """The node's pre-flight charge finds too little credit, and the node
    fails with an error output: written under an id minted for it, so a
    resend of the write after a lost answer stores it once."""
    db_client = MagicMock()
    queued = MagicMock()
    queued.to_node_execution_entry.return_value = _queued_node_execution()
    db_client.get_node_executions.return_value = [queued]
    db_client.has_live_resource_access.return_value = True
    processor = ExecutionProcessor()
    processor.node_evaluation_loop = MagicMock()
    processor.node_execution_loop = MagicMock()
    processor.on_node_execution = MagicMock()
    unaffordable = InsufficientBalanceError("Not enough credits", "user-1", 0, 5)

    with (
        patch(
            "backend.executor.manager.billing.charge_usage", side_effect=unaffordable
        ),
        patch("backend.executor.manager.billing.handle_insufficient_funds_notif"),
        patch(
            "backend.executor.manager.automod_manager",
            MagicMock(config=MagicMock(enabled=False)),
        ),
    ):
        _run_dispatch(processor, db_client, _graph_execution(), node_status=MagicMock())

    output_id = db_client.upsert_execution_output.call_args.kwargs.get("output_id")
    db_client.upsert_execution_output.assert_called_once_with(
        node_exec_id="node-exec-1",
        output_name="error",
        output_data=str(unaffordable),
        output_id=output_id,
    )
    assert uuid.UUID(output_id).version == 4


def _one_node_run(reads: list[bool], answer) -> tuple[ExecutionProcessor, MagicMock]:
    """A run of one node that completes, its user's access read through
    *answer*, each answer recorded in *reads*."""
    db_client = MagicMock()
    queued = MagicMock()
    queued.to_node_execution_entry.return_value = _queued_node_execution()
    db_client.get_node_executions.return_value = [queued]
    db_client.has_pending_reviews_for_graph_exec.return_value = False

    def access(*_args) -> bool:
        reads.append(answer(len(reads)))
        return reads[-1]

    db_client.has_live_resource_access.side_effect = access
    processor = ExecutionProcessor()
    processor.node_evaluation_loop = MagicMock()
    processor.node_execution_loop = MagicMock()

    async def node_execution(**_kwargs):
        return None

    processor.on_node_execution = MagicMock(side_effect=node_execution)
    return processor, db_client


def test_a_run_that_reported_a_typed_failure_keeps_it_after_its_user_lost_access():
    """A node reported a typed failure (here a balance that couldn't cover
    it), which fails the run with no error of its own. Its user losing access
    by the end doesn't relabel it TERMINATED: the read after the last step is
    skipped, as for a run that failed on an error."""
    reads: list[bool] = []
    processor, db_client = _one_node_run(reads, lambda read: read == 0)
    node_run = MagicMock()
    node_run.result.return_value = None
    stats = GraphExecutionStats()
    stats.failure_reason = ExecutionFailureReason.INSUFFICIENT_BALANCE

    with (
        patch("backend.executor.manager.billing.charge_usage", return_value=(0, 0, 0)),
        patch(
            "backend.executor.manager.automod_manager",
            MagicMock(config=MagicMock(enabled=False)),
        ),
    ):
        status = _run_dispatch(
            processor, db_client, _graph_execution(), node_run, stats=stats
        )

    assert (status, reads) == (ExecutionStatus.FAILED, [True])


def test_a_run_whose_access_cant_be_read_after_its_last_step_ends_as_it_would():
    """Every step succeeded and each output was checked as it was written,
    so the read after the last step only picks the run's label. When it
    can't be made, the run ends COMPLETED, as it would have, and the failed
    read is counted and logged at error, so a lasting fault shows."""
    reads: list[bool] = []
    failed_before = _final_access_reads_failed()
    log = MagicMock()

    def answer(read: int) -> bool:
        if read:
            raise ConnectionError("The database manager is gone")
        return True

    processor, db_client = _one_node_run(reads, answer)
    node_run = MagicMock()
    node_run.result.return_value = None

    with (
        patch("backend.executor.manager.billing.charge_usage", return_value=(0, 0, 0)),
        patch(
            "backend.executor.manager.automod_manager",
            MagicMock(config=MagicMock(enabled=False)),
        ),
        patch("backend.executor.manager.send_rate_limited_discord_alert") as alert,
    ):
        status = _run_dispatch(
            processor, db_client, _graph_execution(), node_run, log_metadata=log
        )

    assert (status, reads) == (ExecutionStatus.COMPLETED, [True])
    assert db_client.has_live_resource_access.call_count == 2
    alert.assert_not_called()
    assert {
        "counted": _final_access_reads_failed() - failed_before,
        "logged at error, with its traceback": [
            logged.args[0]
            for logged in log.exception.call_args_list
            if "after its last step" in logged.args[0]
        ],
        "logged as a warning": [
            logged.args[0]
            for logged in log.warning.call_args_list
            if "after its last step" in logged.args[0]
        ],
    } == {
        "counted": 1,
        "logged at error, with its traceback": [
            "Could not read the run's access after its last step, so it ends as "
            "it would have"
        ],
        "logged as a warning": [],
    }


def _final_access_reads_failed() -> float:
    return (
        REGISTRY.get_sample_value("execution_manager_final_access_reads_failed_total")
        or 0.0
    )
