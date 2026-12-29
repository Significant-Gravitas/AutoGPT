import asyncio
import json
import sqlite3
import threading
from contextlib import closing
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_mock

from backend.blocks.sampling import DataSamplingBlock
from backend.data import execution
from backend.data.execution import ExecutionStatus, NodeExecutionEntry
from backend.data.graph import Node
from backend.data.model import GraphExecutionStats
from backend.executor import manager
from backend.executor.manager import ExecutionProcessor, execute_node
from backend.executor.utils import NodeExecutionProgress


def _processor() -> ExecutionProcessor:
    run = ExecutionProcessor()
    run.creds_manager = MagicMock()
    return run


def _entry(node: Node, item: int, **inputs: Any) -> NodeExecutionEntry:
    return NodeExecutionEntry(
        user_id="user",
        graph_exec_id="run",
        graph_id="graph",
        graph_version=1,
        node_exec_id=str(item),
        node_id=node.id,
        block_id=node.block_id,
        inputs={
            "data": {"id": item},
            "sample_size": 2,
            "sampling_method": "top",
            "accumulate": True,
            **inputs,
        },
    )


async def _accumulate(
    run: ExecutionProcessor, node: Node, item: int, *, run_id="run", **inputs: Any
):
    entry = _entry(node, item, **inputs)
    entry.graph_exec_id = run_id
    return {name: value async for name, value in execute_node(node, entry, run)}


@pytest.fixture
def history(mocker: pytest_mock.MockFixture):
    db = MagicMock(get_pending_node_inputs=AsyncMock(return_value=(0, [])))
    mocker.patch.object(manager, "get_db_async_client", return_value=db)
    return db.get_pending_node_inputs


async def test_sampling_across_block_instances_resets_after_each_sample(history):
    run = _processor()
    node = Node(block_id=DataSamplingBlock().id)
    for first, second in [(1, 2), (3, 4)]:
        assert await _accumulate(run, node, first) == {}
        assert await _accumulate(run, node, second) == {
            "sampled_data": [{"id": first}, {"id": second}],
            "sample_indices": [0, 1],
        }


async def test_sampling_keeps_nodes_and_runs_separate(history):
    run = _processor()
    node = Node(block_id=DataSamplingBlock().id)
    other = Node(block_id=node.block_id)
    assert await _accumulate(run, node, 1) == {}
    assert await _accumulate(run, other, 2) == {}
    assert await _accumulate(run, node, 3, run_id="another") == {}
    assert (await _accumulate(run, node, 4))["sampled_data"] == [{"id": 1}, {"id": 4}]


async def test_non_accumulating_sample_needs_no_history(history):
    node = Node(block_id=DataSamplingBlock().id)
    result = await _accumulate(_processor(), node, 1, sample_size=1, accumulate=False)
    assert result["sampled_data"] == [{"id": 1}]
    history.assert_not_awaited()


async def test_failed_sample_consumes_only_the_failed_batch(history):
    node = Node(block_id=DataSamplingBlock().id)
    run = _processor()
    options = {"sampling_method": "weighted", "weight_key": "w"}
    assert await _accumulate(run, node, 1, **options) == {}
    with pytest.raises(ValueError, match="Weight value"):
        await _accumulate(run, node, 2, data={"w": 2}, **options)
    assert await _accumulate(run, node, 3, data={"w": 3}, **options) == {}
    result = await _accumulate(run, node, 4, data={"w": 4}, **options)
    assert sorted(row["w"] for row in result["sampled_data"]) == [3, 4]


@pytest.fixture
def reads() -> list[list[sqlite3.Row]]:
    return []


@pytest.fixture
def client(history):
    return MagicMock(
        get_node=AsyncMock(
            return_value=Node(id="sample", block_id=DataSamplingBlock().id)
        ),
        get_pending_node_inputs=history,
        has_live_resource_access=AsyncMock(return_value=True),
        upsert_execution_output=AsyncMock(),
        get_node_execution=AsyncMock(return_value=None),
    )


@pytest.fixture
def dispatch(client, history, reads, mocker: pytest_mock.MockFixture):
    """Run the recovery query over the inputs and stats written by execute_node.
    Item numbers are queue positions, independent of the order we dispatch them."""
    with closing(sqlite3.connect(":memory:")) as db:
        db.row_factory = sqlite3.Row
        db.executescript(
            """
            CREATE TABLE AgentGraphExecution (id TEXT, userId TEXT, isDeleted BOOLEAN);
            INSERT INTO AgentGraphExecution VALUES ('run', 'user', FALSE);
            CREATE TABLE AgentNodeExecution (
                id TEXT PRIMARY KEY, agentGraphExecutionId TEXT, agentNodeId TEXT,
                executionStatus TEXT, executionData TEXT, stats TEXT, queuedTime INTEGER
            );
            """
        )

        async def query(sql, *args):
            params = {str(i): arg for i, arg in enumerate(args, start=1)}
            rows = db.execute(sql.format(schema_prefix=""), params).fetchall()
            reads.append(rows)
            return rows

        mocker.patch.object(execution, "query_raw_with_schema", query)
        history.side_effect = execution.get_pending_node_inputs
        node = client.get_node.return_value

        async def settle(*, exec_id, status, execution_data=None, stats=None, **kwargs):
            if status == ExecutionStatus.RUNNING:
                return
            update = execution._get_update_status_data(status, execution_data, stats)
            payload = update.get("executionData")
            stored_stats = update.get("stats")
            assert stored_stats is not None
            db.execute(
                "INSERT OR REPLACE INTO AgentNodeExecution VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    exec_id,
                    "run",
                    node.id,
                    status.value,
                    json.dumps(payload.data) if payload is not None else None,
                    json.dumps(stored_stats.data),
                    int(exec_id),
                ),
            )

        mocker.patch.object(manager, "get_db_async_client", return_value=client)
        mocker.patch.object(manager, "async_update_node_execution_status", settle)
        mocker.patch.object(
            manager, "async_update_graph_execution_state", new=AsyncMock()
        )
        mocker.patch.object(manager, "log_system_credential_cost", new=AsyncMock())
        mocker.patch.object(
            manager.activity_events, "log_node_integration_activity", new=AsyncMock()
        )
        mocker.patch.object(
            manager.billing,
            "charge_reconciled_usage",
            new=AsyncMock(return_value=(0, None)),
        )

        async def execute(run, item, *, progress=None, **inputs):
            client.upsert_execution_output.reset_mock()
            stats = await run.on_node_execution(
                _entry(node, item, **inputs),
                progress or NodeExecutionProgress(),
                None,
                (GraphExecutionStats(), threading.Lock()),
            )
            if stats is None:
                return None
            if stats.error:
                raise stats.error
            return {
                call.kwargs["output_name"]: call.kwargs["output_data"]
                for call in client.upsert_execution_output.await_args_list
            }

        yield execute


async def test_unwritten_checkpoint_stops_later_samples_until_recovery(
    dispatch, mocker
):
    run = _processor()
    patch = mocker.patch.object(
        manager,
        "async_update_node_execution_status",
        side_effect=[None, ConnectionError()],
    )
    assert await dispatch(run, 1) is None
    mocker.stop(patch)
    with pytest.raises(RuntimeError, match="checkpoint"):
        await dispatch(run, 2)
    single = await dispatch(run, 3, accumulate=False, sample_size=1)
    assert single["sampled_data"] == [{"id": 3}]

    resumed = _processor()
    assert await dispatch(resumed, 1) == {}
    assert (await dispatch(resumed, 4))["sampled_data"] == [{"id": 1}, {"id": 4}]


async def test_only_replay_publishes_a_batch_when_the_checkpoint_fails(
    dispatch, mocker
):
    run = _processor()
    assert await dispatch(run, 1) == {}
    progress = NodeExecutionProgress()
    patch = mocker.patch.object(
        manager,
        "async_update_node_execution_status",
        side_effect=[None, ConnectionError()],
    )
    assert await dispatch(run, 2, progress=progress) is None
    assert not progress.output
    mocker.stop(patch)

    await dispatch(_processor(), 2, progress=progress)
    assert [entry.data for entry in progress.output["2"]] == [
        ("sampled_data", [{"id": 1}, {"id": 2}]),
        ("sample_indices", [0, 1]),
    ]


async def test_graph_stats_failure_after_checkpoint_does_not_block_sampling(
    dispatch, mocker
):
    run = _processor()
    patch = mocker.patch.object(
        manager, "async_update_graph_execution_state", side_effect=ConnectionError
    )
    assert await dispatch(run, 1) is None
    mocker.stop(patch)
    assert (await dispatch(run, 2))["sampled_data"] == [{"id": 1}, {"id": 2}]


@pytest.mark.parametrize("failure", [ConnectionError, httpx.ReadTimeout])
@pytest.mark.parametrize("persistent", [False, True])
async def test_dispatcher_retries_the_output_before_the_next_batch(
    dispatch, client, mocker, persistent, failure
):
    run = _processor()
    run.node_execution_loop = run.node_evaluation_loop = asyncio.get_running_loop()
    route = mocker.patch.object(run, "_process_node_output")
    mocker.patch.object(run, "_cleanup_graph_execution")
    node = client.get_node.return_value
    db = mocker.patch.object(manager, "get_db_client").return_value
    db.get_node.return_value = node
    db.get_credits.return_value = 100
    db.has_pending_reviews_for_graph_exec.return_value = False
    rows = []
    for i in (4, 3, 2, 1):
        row = MagicMock(status=ExecutionStatus.QUEUED, queue_time=None)
        row.to_node_execution_entry.return_value = _entry(node, i)
        rows.append(row)
    db.get_node_executions.return_value = rows
    mocker.patch.object(manager, "increment_execution_count", return_value=1)
    mocker.patch.object(manager.billing, "charge_usage", return_value=(0, 100, 0))
    mocker.patch.object(manager.billing, "handle_low_balance")
    mocker.patch.object(manager, "_moderate_execution_inputs", new=AsyncMock())
    mocker.patch.object(manager, "_moderate_execution_outputs", new=AsyncMock())
    writes = []

    async def write(*, node_exec_id, output_name, output_id, **kwargs):
        if node_exec_id == "2" and output_name == "sample_indices":
            writes.append(output_id)
            if persistent or len(writes) == 1:
                raise failure("output write interrupted")

    client.upsert_execution_output.side_effect = write
    _, status = await asyncio.to_thread(
        run._on_graph_execution,
        execution.GraphExecutionEntry(
            user_id="user", graph_exec_id="run", graph_id="graph", graph_version=1
        ),
        threading.Event(),
        MagicMock(),
        GraphExecutionStats(),
        MagicMock(),
    )
    assert len(writes) == 2 and writes[0] == writes[1]
    samples = [
        call.kwargs["output"].data[1]
        for call in route.await_args_list
        if call.kwargs["output"].data[0] == "sampled_data"
    ]
    if persistent:
        assert status == ExecutionStatus.FAILED
        assert samples == []
    else:
        assert status == ExecutionStatus.COMPLETED
        assert samples == [[{"id": 1}, {"id": 2}], [{"id": 3}, {"id": 4}]]


@pytest.mark.parametrize("interrupt_at", ["sampled_data", "sample_indices"])
@pytest.mark.parametrize(
    "failure", [asyncio.CancelledError, ConnectionError, TimeoutError]
)
async def test_interruption_during_output_write_replays_one_sample(
    dispatch, client, interrupt_at, failure
):
    run = _processor()
    assert await dispatch(run, 1) == {}
    saved = {}
    attempts = []

    async def write(*, output_id, output_name, output_data, **kwargs):
        attempts.append((output_id, output_name, output_data))
        if output_name == interrupt_at:
            raise failure
        saved.setdefault(output_id, (output_name, output_data))

    client.upsert_execution_output.side_effect = write
    inputs = {"data": [{"id": i} for i in range(2, 12)], "sampling_method": "random"}
    progress = NodeExecutionProgress()
    with pytest.raises(failure):
        await dispatch(run, 2, progress=progress, **inputs)
    assert not progress.output
    before = attempts.copy()
    attempts.clear()
    client.upsert_execution_output.side_effect = None
    with pytest.raises(RuntimeError, match="checkpoint"):
        await dispatch(run, 5)
    interrupt_at = None
    client.upsert_execution_output.side_effect = write
    resumed = _processor()
    outputs = await dispatch(resumed, 2, progress=progress, **inputs)
    assert len(attempts) == 2
    assert before and all(attempt in attempts for attempt in before)
    assert len(saved) == 2
    assert dict(saved.values()) == outputs
    assert [entry.data for entry in progress.output["2"]] == list(outputs.items())
    assert outputs["sampled_data"] == [{"id": i + 1} for i in outputs["sample_indices"]]
    assert await dispatch(_processor(), 3) == {}


@pytest.mark.parametrize("consumed", [True, False])
async def test_resume_after_termination_restores_only_unconsumed_inputs(
    dispatch, mocker, consumed
):
    run = _processor()
    assert await dispatch(run, 1) == {}
    execute = run._on_node_execution

    async def interrupt(**kwargs):
        timing, status = await execute(**kwargs)
        assert status == ExecutionStatus.COMPLETED
        return timing, ExecutionStatus.TERMINATED

    patch = mocker.patch.object(run, "_on_node_execution", side_effect=interrupt)
    assert await dispatch(run, 2, sample_size=2 if consumed else 3) is not None
    mocker.stop(patch)
    resumed = _processor()
    if consumed:
        assert await dispatch(resumed, 3) == {}
        assert (await dispatch(resumed, 4))["sampled_data"] == [{"id": 3}, {"id": 4}]
    else:
        with pytest.raises(RuntimeError, match="checkpoint"):
            await dispatch(run, 3)
        assert (await dispatch(resumed, 4))["sampled_data"] == [{"id": 1}, {"id": 4}]


async def test_resume_uses_consumption_order_even_when_the_queue_was_reversed(dispatch):
    run = _processor()
    assert await dispatch(run, 2) == {}
    assert (await dispatch(run, 1))["sampled_data"] == [{"id": 2}, {"id": 1}]
    resumed = _processor()
    assert await dispatch(resumed, 4, sample_size=3) == {}
    assert await dispatch(resumed, 3, sample_size=3) == {}
    assert await dispatch(_processor(), 5, sample_size=3) == {
        "sampled_data": [{"id": 4}, {"id": 3}, {"id": 5}],
        "sample_indices": [0, 1, 2],
    }


async def test_resume_ignores_failures_before_consumption_and_normalizes_nulls(
    dispatch,
):
    run = _processor()
    assert await dispatch(run, 1, sample_size=None) == {}
    with pytest.raises(ValueError, match="negative"):
        await dispatch(run, 2, sample_size=-1)
    assert (await dispatch(_processor(), 3))["sampled_data"] == [{"id": 1}, {"id": 3}]


async def test_resume_does_not_reuse_a_batch_that_failed_after_consumption(dispatch):
    run = _processor()
    assert await dispatch(run, 1) == {}
    with pytest.raises(ValueError, match="Weight value"):
        await dispatch(run, 2, sampling_method="weighted", weight_key="w")
    resumed = _processor()
    assert await dispatch(resumed, 3) == {}
    assert (await dispatch(resumed, 4))["sampled_data"] == [{"id": 3}, {"id": 4}]


async def test_resume_reads_only_pending_payloads_and_keeps_overrides_separate(
    dispatch, reads
):
    run = _processor()
    run.nodes_input_masks = {"sample": {"sampling_method": "top"}}
    for i in range(10):
        await dispatch(run, i)
    await dispatch(run, 10)
    assert (await dispatch(_processor(), 11))["sampled_data"] == [
        {"id": 10},
        {"id": 11},
    ]
    assert len(reads) == 2
    assert len(reads[-1]) == 2
    assert reads[-1][0]["payload"] is None
    pending = json.loads(reads[-1][1]["payload"])
    assert pending["data"] == {"id": 10}
    assert "sampling_method" not in pending


async def test_resume_with_all_inputs_supplied_by_run_overrides(dispatch):
    run, resumed = _processor(), _processor()
    overrides = {
        "data": {"id": 1},
        "sample_size": 2,
        "accumulate": True,
        "sampling_method": "top",
    }
    run.nodes_input_masks = resumed.nodes_input_masks = {"sample": overrides}
    assert await dispatch(run, 1, **overrides) == {}
    result = await dispatch(resumed, 2, **overrides)
    assert result["sampled_data"] == [{"id": 1}, {"id": 1}]


@pytest.mark.parametrize("accumulate", [True, False])
def test_resume_classifies_inputs_with_run_overrides(accumulate):
    node = Node(block_id=DataSamplingBlock().id)
    interrupted = _entry(node, 1)
    if accumulate:
        interrupted.inputs.pop("accumulate")
    stored = interrupted.inputs.copy()
    interrupted.redispatched_from = ExecutionStatus.TERMINATED
    queued = _entry(node, 2)
    mask = {node.id: {"accumulate": accumulate}}
    expected = [interrupted, queued] if accumulate else [queued, interrupted]
    assert manager._resume_order([queued, interrupted], mask) == expected
    assert interrupted.inputs == stored


def test_resume_reorders_only_the_buffered_nodes_entries():
    node = Node(block_id=DataSamplingBlock().id)
    first, second = _entry(node, 1), _entry(node, 2)
    unbuffered = _entry(node, 3, accumulate=False)
    assert manager._resume_order([second, unbuffered, first]) == [
        first,
        unbuffered,
        second,
    ]
    second.redispatched_from = ExecutionStatus.RUNNING
    assert manager._resume_order([second, first]) == [second, first]
    second.redispatched_from = ExecutionStatus.TERMINATED
    assert manager._resume_order([second, first]) == [second, first]


async def test_slow_first_lookup_preserves_dispatch_order(dispatch, client):
    node = client.get_node.return_value
    run = _processor()
    progress = NodeExecutionProgress()
    release = asyncio.Event()

    async def get_node(node_id):
        if client.get_node.await_count == 1:
            await release.wait()
        return node

    client.get_node.side_effect = get_node
    tasks = [
        asyncio.create_task(
            run._run_node(
                _entry(node, i),
                node.block,
                progress,
                None,
                (GraphExecutionStats(), threading.Lock()),
                None,
                MagicMock(),
            )
        )
        for i in (1, 2, 3)
    ]
    # Let all three tasks reach their first suspension before releasing the first.
    asyncio.get_running_loop().call_soon(release.set)
    await asyncio.wait_for(asyncio.gather(*tasks), timeout=10)
    assert [
        call.kwargs["output_data"]
        for call in client.upsert_execution_output.await_args_list
    ] == [
        [{"id": 1}, {"id": 2}],
        [0, 1],
    ]
