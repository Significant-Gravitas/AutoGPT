import inspect
from datetime import datetime, timezone

import pytest
from prisma.enums import (
    DreamPassPhase,
    DreamPassRoute,
    DreamPassStatus,
    DreamPassTrigger,
    ReviewStatus,
)
from pydantic import TypeAdapter

from backend.copilot.dream.fetch import DreamInput
from backend.copilot.dream.pass_record import (
    cancelled,
    cleanup_finished,
    expired,
    reaped,
)
from backend.copilot.dream.schemas import (
    ConsolidatedFact,
    ConsolidationOutput,
    DreamOperations,
    DreamPassUsage,
    PhaseUsage,
)
from backend.copilot.model import ChatSessionSaveFields
from backend.data.lease_holder import LeaseHolder, named_lease
from backend.util.json import to_dict
from backend.util.service import EXPOSED_FLAG

from .db_manager import (
    LEASE_HOLDER_CALLS,
    DatabaseManager,
    DatabaseManagerAsyncClient,
    DatabaseManagerClient,
)
from .dream_pass_models import (
    DreamPassApplied,
    DreamPassOperations,
    DreamPassRecord,
    DreamPassUpdate,
    DreamPhaseOutputs,
)


def test_async_client_exposes_chat_methods() -> None:
    assert hasattr(DatabaseManagerAsyncClient, "delete_chat_session")
    assert hasattr(DatabaseManagerAsyncClient, "set_turn_duration")
    assert hasattr(DatabaseManager, "update_chat_session_llm_route")
    assert hasattr(DatabaseManagerAsyncClient, "update_chat_session_llm_route")


def test_session_fields_are_optional_and_round_trip_through_rpc() -> None:
    """A caller that supplies session fields gets them through unchanged.
    Current executor calls omit them for older-manager compatibility."""
    fields = ChatSessionSaveFields(
        credentials={"github": {"id": "cred-1"}},
        successful_agent_runs={"graph-1": 2},
        successful_agent_schedules={},
        total_prompt_tokens=120,
        total_completion_tokens=30,
    )
    rows = {
        "session_id": "s1",
        "messages": [{"role": "assistant", "content": "hi"}],
        "start_sequence": 3,
    }
    manager = DatabaseManager()
    endpoint = manager._create_fastapi_endpoint(manager.add_chat_messages_batch)
    body = inspect.signature(endpoint).parameters["body"].annotation

    sent = body.model_validate(to_dict({**rows, "session_fields": fields}))
    assert sent.session_fields == fields
    assert body.model_validate(to_dict(rows)).session_fields is None


def test_bot_analytics_methods_registered() -> None:
    for method in (
        "record_bot_event",
        "record_guild_joined",
        "mark_guild_left",
        "sync_guild_presence",
    ):
        assert hasattr(DatabaseManager, method)
        assert hasattr(DatabaseManagerAsyncClient, method)


def test_add_store_agent_rpc_request_schema_is_constructible() -> None:
    manager = DatabaseManager()
    manager._create_fastapi_endpoint(manager.add_store_agent_to_library)


def test_owner_grant_validator_is_registered_on_rpc_service_and_client() -> None:
    assert hasattr(DatabaseManager, "validate_execution_credentials_owner")
    assert hasattr(DatabaseManagerAsyncClient, "validate_execution_credentials_owner")
    manager = DatabaseManager()
    manager._create_fastapi_endpoint(manager.validate_execution_credentials_owner)


def test_shared_memory_access_is_registered_on_rpc_clients() -> None:
    for method in (
        "get_shared_memory_org_access",
        "list_shared_memory_team_access",
        "get_shared_memory_hold_buffer",
    ):
        assert method in DatabaseManager.__dict__
        assert method in DatabaseManagerClient.__dict__
        assert method in DatabaseManagerAsyncClient.__dict__


def test_every_exposed_method_has_a_constructible_rpc_schema() -> None:
    """The service builds them all as it starts. One it can't build stops the
    database manager, and every run and call waiting on it hangs."""
    manager = DatabaseManager()
    failures = []
    for name, method in vars(DatabaseManager).items():
        if not getattr(method, EXPOSED_FLAG, False):
            continue
        try:
            manager._create_fastapi_endpoint(method)
        except Exception as error:
            failures.append(f"{name}: {type(error).__name__}: {error}")

    assert not failures, "\n".join(failures)


_DREAM_PASS_METHODS = (
    "create_dream_pass",
    "update_dream_pass",
    "get_dream_pass",
    "get_dream_pass_for_user",
    "list_open_dream_passes",
    "list_dream_passes",
    "list_expired_dream_passes",
    "list_dream_pass_cleanups",
    "delete_old_dream_passes",
    "erase_dream_passes",
    "add_dream_narrative",
    "blank_dream_narratives",
)


def test_dream_pass_methods_registered() -> None:
    for method in _DREAM_PASS_METHODS:
        assert hasattr(DatabaseManager, method)
        assert hasattr(DatabaseManagerAsyncClient, method)


def test_dream_pass_models_survive_the_rpc_round_trip() -> None:
    """The dream store in the scheduler and the batch executor reaches the
    table over this RPC: an update must arrive, and a record come back, as
    they left (JSON encoded one way, validated from the signature the other)."""
    now = datetime(2026, 9, 26, 3, 0, tzinfo=timezone.utc)
    bundle = DreamInput(
        user_id="u1",
        group_id="user_u1",
        window_start=now,
        window_end=now,
        known_fact_uuids={"f1", "f2"},
    )
    usage = DreamPassUsage(
        phases=[PhaseUsage(phase="consolidate", model="claude-sonnet-5")],
        discount_applied=0.5,
    )
    outputs = DreamPhaseOutputs(
        consolidate=ConsolidationOutput(
            facts=[ConsolidatedFact(content="Nick ships on Fridays", confidence=0.8)]
        )
    )
    operations = DreamPassOperations(
        planned=DreamOperations(summary_for_user="ok"),
        applied=DreamPassApplied(consolidated_count=1),
    )
    update = DreamPassUpdate(
        status=DreamPassStatus.SUBMITTED,
        phase=DreamPassPhase.CONSOLIDATE,
        input_bundle=bundle,
        phase_outputs=outputs,
        operations=operations,
        usage=usage,
        lease_expires_at=now,
    )
    manager = DatabaseManager()
    endpoint = manager._create_fastapi_endpoint(manager.update_dream_pass)
    body = inspect.signature(endpoint).parameters["body"].annotation
    sent = body.model_validate(to_dict({"pass_id": "p1", "update": update}))
    assert sent.update == update
    for stop in (
        expired("stale", not_updated_since=now.replace(microsecond=123000)),
        cancelled("testing", owner_user_id="u1"),
        reaped("lapsed", not_updated_since=now),
        cleanup_finished(),
    ):
        sent = body.model_validate(to_dict({"pass_id": "p1", "update": stop}))
        assert sent.update == stop
        assert sent.update.clear == stop.clear != frozenset()

    record = DreamPassRecord(
        id="p1",
        user_id="u1",
        expert_id=None,
        scope_key="u1",
        route=DreamPassRoute.ANTHROPIC_BATCH,
        trigger=DreamPassTrigger.EVAL,
        phase=DreamPassPhase.CONSOLIDATE,
        status=DreamPassStatus.SUBMITTED,
        skip_reason=None,
        cancel_generation=0,
        provider_batch_id="msgbatch_1",
        lease_token="tok",
        lease_expires_at=now,
        cleanup_pending_at=now,
        input_bundle=bundle,
        phase_outputs=outputs,
        operations=operations,
        usage=usage,
        window_start=now,
        window_end=now,
        error=None,
        created_at=now,
        started_at=now,
        submitted_at=now,
        applied_at=None,
        completed_at=None,
        updated_at=now,
    )
    returned = TypeAdapter(DreamPassRecord | None).validate_python(to_dict(record))
    assert returned == record


def test_the_reaper_and_retention_arguments_survive_the_rpc_round_trip() -> None:
    """The scheduler lists and deletes passes over this RPC: an aware cutoff
    and a limit must arrive as they left. The endpoints are built from the
    class's functions, as the service registers them."""
    cutoff = datetime(2026, 9, 26, 3, 0, 0, 123000, tzinfo=timezone.utc)
    manager = DatabaseManager()
    # Both scans also carry where the reaper's scan cycle stands.
    open_scan = {"after_lapse": cutoff, "after_id": "p1"}
    cleanup_scan = {"marked_through": cutoff, "after_mark": cutoff, "after_id": "p1"}
    for method, args in (
        (
            DatabaseManager.list_expired_dream_passes,
            {"expired_before": cutoff, "limit": 7, **open_scan},
        ),
        (
            DatabaseManager.list_dream_pass_cleanups,
            {"due_before": cutoff, "limit": 7, **cleanup_scan},
        ),
        (
            DatabaseManager.delete_old_dream_passes,
            {"created_before": cutoff, "limit": 7},
        ),
    ):
        endpoint = manager._create_fastapi_endpoint(method)
        body = inspect.signature(endpoint).parameters["body"].annotation
        sent = body.model_validate(to_dict(args))
        assert sent.model_dump() == args


def test_the_audience_consumer_can_read_the_opt_out() -> None:
    assert hasattr(DatabaseManager, "is_marketing_opted_out")
    assert hasattr(DatabaseManagerAsyncClient, "is_marketing_opted_out")


def test_the_gate_spends_an_approval_as_it_read_it_over_the_rpc() -> None:
    """The copilot executor has no Prisma, so the gate spends an approval over
    this RPC. The row's creation time and status must arrive exactly as read,
    or the delete misses the row it read and nothing runs."""
    assert hasattr(DatabaseManagerAsyncClient, "delete_review_as_read")
    args = {
        "node_exec_id": "copilot-gate-bash_exec|abc",
        "user_id": "u1",
        "status": ReviewStatus.APPROVED,
        "created_at": datetime(2026, 11, 17, 8, 0, 0, 123000, tzinfo=timezone.utc),
    }
    endpoint = DatabaseManager()._create_fastapi_endpoint(
        DatabaseManager.delete_review_as_read
    )
    body = inspect.signature(endpoint).parameters["body"].annotation
    sent = body.model_validate(to_dict(args))
    assert sent.model_dump() == args


def test_the_executor_can_record_a_scheduled_run() -> None:
    """The copilot executor has no Prisma of its own. A run's outcome, the
    deepest payload here, crosses this RPC; a schema that cannot be built
    would only show as a warning in the executor's log."""
    assert hasattr(DatabaseManagerAsyncClient, "record_scheduled_run")
    manager = DatabaseManager()
    manager._create_fastapi_endpoint(manager.record_scheduled_run)


def test_the_executor_can_forget_a_deleted_scheduled_chat() -> None:
    """Otto's delete_schedule tool runs in the copilot executor, which has no
    Prisma: a direct call there fails, and its cleanup with it."""
    assert hasattr(DatabaseManagerAsyncClient, "forget_scheduled_chat")
    manager = DatabaseManager()
    manager._create_fastapi_endpoint(manager.forget_scheduled_chat)


def test_the_scheduler_can_check_a_turn_owners_membership() -> None:
    """The scheduler has no Prisma of its own; a scheduled turn's org is
    re-checked through this RPC when it fires."""
    assert hasattr(DatabaseManagerAsyncClient, "is_active_member")
    assert hasattr(DatabaseManagerAsyncClient, "resolve_default_tenancy")
    manager = DatabaseManager()
    manager._create_fastapi_endpoint(manager.is_active_member)


def test_the_scheduler_can_post_a_note_into_a_chat() -> None:
    """The scheduler has no Prisma of its own; a skipped run's note goes
    through this RPC."""
    assert hasattr(DatabaseManagerAsyncClient, "append_session_message")
    manager = DatabaseManager()
    manager._create_fastapi_endpoint(manager.append_session_message)


def test_memory_schedule_methods_registered() -> None:
    """The scheduler and copilot-executor have no Prisma client; the
    schedule registry reaches its rows through these."""
    for method in (
        "get_scope_schedule",
        "claim_scope_schedule",
        "record_scope_jobs",
        "set_scope_state",
        "forget_scope_job",
        "record_scope_run",
        "list_user_scope_schedules",
        "list_scope_schedules",
        "existing_user_ids",
    ):
        assert hasattr(DatabaseManager, method)
        assert hasattr(DatabaseManagerAsyncClient, method)


def test_memory_schedule_rpc_request_schemas_are_constructible() -> None:
    manager = DatabaseManager()
    manager._create_fastapi_endpoint(manager.claim_scope_schedule)
    manager._create_fastapi_endpoint(manager.record_scope_run)
    manager._create_fastapi_endpoint(manager.existing_user_ids)


# While a deploy replaces executors and database managers, each may meet the
# other release. The permission check's request model drops the arguments it
# doesn't know, so a sub-graph must be marked in a way both releases read.


async def _permissions_before_parent_runs(
    user_id: str, graph_id: str, graph_version: int, is_sub_graph: bool = False
) -> None:
    """`validate_graph_execution_permissions` as a database manager from before
    `parent_graph_exec_id` served it."""


def test_a_database_manager_reads_an_older_executors_sub_graph_check() -> None:
    """An older executor marks a sub-graph with `is_sub_graph` alone (how the
    check then goes: graph_test.py)."""
    endpoint = DatabaseManager()._create_fastapi_endpoint(
        DatabaseManager.validate_graph_execution_permissions
    )
    body = inspect.signature(endpoint).parameters["body"].annotation
    sent = body.model_validate(
        {"user_id": "u1", "graph_id": "g1", "graph_version": 1, "is_sub_graph": True}
    )
    assert (sent.is_sub_graph, sent.parent_graph_exec_id) == (True, None)


def test_an_older_database_manager_reads_an_executors_sub_graph_check() -> None:
    """The executor sends the parent run and `is_sub_graph` both
    (input_depth_test.py). An older database manager drops the parent run and
    still sees a sub-graph."""
    endpoint = DatabaseManager()._create_fastapi_endpoint(
        _permissions_before_parent_runs
    )
    body = inspect.signature(endpoint).parameters["body"].annotation
    sent = body.model_validate(
        {
            "user_id": "u1",
            "graph_id": "g1",
            "graph_version": 1,
            "parent_graph_exec_id": "parent-exec",
            "is_sub_graph": True,
        }
    )
    assert sent.model_dump() == {
        "user_id": "u1",
        "graph_id": "g1",
        "graph_version": 1,
        "is_sub_graph": True,
    }


LEASE_CALLS = sorted(LEASE_HOLDER_CALLS)


@pytest.mark.parametrize("client", [DatabaseManagerClient, DatabaseManagerAsyncClient])
@pytest.mark.parametrize("method_name", LEASE_CALLS)
def test_every_call_about_a_lease_goes_to_the_replica_holding_it(
    client, method_name: str
):
    """Acquires, renewals and releases alike, an abandoned acquire's release
    included: each reaches the replica the lease's id names, and a lease
    named for no replica goes to any."""
    holder = LeaseHolder(instance="replica-1", address="10.0.0.5:8005")

    assert client.route(method_name, {"lease_id": named_lease(holder)}) == (
        holder.address
    )
    assert client.route(method_name, {"lease_id": named_lease(None)}) is None
    assert client.route(method_name, {}) is None


@pytest.mark.parametrize("client", [DatabaseManagerClient, DatabaseManagerAsyncClient])
def test_only_the_calls_about_a_lease_are_routed(client) -> None:
    """The routed calls are exactly the client's lease calls, and each names
    its lease in a ``lease_id`` parameter, so a new lease call, or one whose
    parameter is renamed, can't quietly go to any replica; no other call
    routes, whatever it is passed."""
    lease_calls = {
        name
        for name in dir(client)
        if name.endswith(("_lease", "_lease_active")) and not name.startswith("_")
    }

    assert lease_calls == LEASE_HOLDER_CALLS
    for name in lease_calls:
        assert "lease_id" in inspect.signature(getattr(client, name)).parameters, name
    held = named_lease(LeaseHolder(instance="replica-1", address="10.0.0.5:8005"))
    assert client.route("get_graph", {"lease_id": held}) is None
