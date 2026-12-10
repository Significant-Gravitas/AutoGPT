"""A stop that lands after a node's block has finished must not cut its
bookkeeping short: the post-flight charge, the node's final status and the
run's totals are still written before the run's cleanup returns, and the
cancel is not reported as an error.

A stop must also end an Orchestrator that is waiting for one of its tool
nodes, and each run keeps its state on a processor of its own.
"""

import asyncio
import logging
import re
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import Future
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.blocks._base import BlockType
from backend.blocks.orchestrator import ExecutionParams, OrchestratorBlock, ToolInfo
from backend.data.execution import ExecutionContext, ExecutionStatus, NodeExecutionEntry
from backend.data.graph import Node
from backend.data.model import GraphExecutionStats
from backend.executor import manager as manager_module
from backend.executor.manager import ExecutionProcessor, _finish_despite_cancel
from backend.executor.utils import NodeExecutionProgress
from backend.util.decorator import TimingInfo

GRAPH_EXEC_ID = str(uuid.uuid4())

_BLOCK = SimpleNamespace(
    name="AITextGeneratorBlock",
    block_type=BlockType.AI,
    execution_timeout_seconds=None,
)


def _node_exec() -> NodeExecutionEntry:
    return NodeExecutionEntry(
        user_id="user-1",
        graph_exec_id=GRAPH_EXEC_ID,
        graph_id="graph-1",
        graph_version=1,
        node_exec_id="node-exec-1",
        node_id="node-1",
        block_id="block-1",
        inputs={},
        execution_context=ExecutionContext(root_execution_id=GRAPH_EXEC_ID),
    )


async def _completed_block(**kwargs):
    return TimingInfo(cpu_time=0.1, wall_time=1.0), ExecutionStatus.COMPLETED


async def _failing_block(**kwargs):
    raise RuntimeError("provider down")
    yield  # pragma: no cover - makes this an async generator


async def _block_with_no_outputs(**kwargs):
    return
    yield  # pragma: no cover - makes this an async generator


async def _answers_at_once():
    return None


class _Run:
    """The node's collaborators, with the reconciliation charge held open
    until ``charge_answers`` returns."""

    def __init__(self, charge_started, charge_answers=_answers_at_once):
        self.charge_started = charge_started
        self.charge_answers = charge_answers
        self.db_client = MagicMock(
            get_node=AsyncMock(return_value=Node(id="node-1", block_id="block-1")),
            upsert_execution_output=AsyncMock(),
            get_node_execution=AsyncMock(return_value=None),
            # The node runs and writes under live access to its workspace.
            has_live_resource_access=AsyncMock(return_value=True),
            acquire_live_resource_lease=AsyncMock(return_value="lease-1"),
            release_live_resource_lease=AsyncMock(return_value=True),
            is_live_resource_lease_active=AsyncMock(return_value=True),
        )
        self.charge_calls = 0
        self.update_node = AsyncMock()
        self.update_graph = AsyncMock()
        self.graph_stats = GraphExecutionStats()

    async def charge(self, **kwargs):
        self.charge_calls += 1
        self.charge_started.set()
        await self.charge_answers()
        return 7, None

    def patches(self, stack: ExitStack) -> None:
        for target, kwargs in (
            ("backend.executor.manager.get_block", {"return_value": _BLOCK}),
            ("backend.data.graph.get_block", {"return_value": _BLOCK}),
            ("backend.data.graph.get_block_definition", {"return_value": _BLOCK}),
            (
                "backend.executor.manager.get_db_async_client",
                {"return_value": self.db_client},
            ),
            (
                "backend.executor.manager.log_system_credential_cost",
                {"new": AsyncMock()},
            ),
            (
                "backend.executor.manager.activity_events.log_node_integration_activity",
                {"new": AsyncMock()},
            ),
            (
                "backend.executor.manager.billing.charge_reconciled_usage",
                {"new": self.charge},
            ),
            (
                "backend.executor.manager.async_update_node_execution_status",
                {"new": self.update_node},
            ),
            (
                "backend.executor.manager.async_update_graph_execution_state",
                {"new": self.update_graph},
            ),
        ):
            stack.enter_context(patch(target, **kwargs))

    def settled(self) -> list[dict]:
        """The node's final status writes, as opposed to its RUNNING one."""
        return [
            c.kwargs
            for c in self.update_node.await_args_list
            if c.kwargs["status"] != ExecutionStatus.RUNNING
        ]

    def settle_call(self) -> dict:
        [call] = self.settled()
        return call

    def node_run(self, processor: ExecutionProcessor, progress: NodeExecutionProgress):
        return processor.on_node_execution(
            node_exec=_node_exec(),
            node_exec_progress=progress,
            nodes_input_masks=None,
            graph_stats_pair=(self.graph_stats, threading.Lock()),
        )


@contextmanager
def _node_loop():
    """The executor's node loop on its own thread, as in production, so the
    run's thread stops the node with stop() and wait_for_done()."""
    loop = asyncio.new_event_loop()
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        yield loop
    finally:
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=5)
        loop.close()


def _until(flag: threading.Event):
    async def wait():
        while not flag.is_set():
            await asyncio.sleep(0.01)

    return wait


def _start_node(loop, run: _Run, processor, progress: NodeExecutionProgress):
    future = asyncio.run_coroutine_threadsafe(run.node_run(processor, progress), loop)
    progress.add_task("node-exec-1", future)
    return future


def _processor_in_a_run(run: _Run) -> ExecutionProcessor:
    """A processor holding a run's state, as _on_graph_execution leaves it."""
    processor = ExecutionProcessor()
    processor.running_node_execution = defaultdict(NodeExecutionProgress)
    processor.execution_stats = run.graph_stats
    processor.execution_stats_lock = threading.Lock()
    return processor


async def _orchestrator_tool_call(processor: ExecutionProcessor) -> dict:
    """An Orchestrator's call of its tool ``node-1``, which the processor runs
    as ``node-exec-1``. Returns the tool response for the agent loop."""
    db_client = MagicMock(
        get_node=AsyncMock(return_value=Node(id="node-1", block_id="block-1")),
        upsert_execution_input=AsyncMock(
            return_value=(SimpleNamespace(node_exec_id="node-exec-1"), {"url": "x"})
        ),
        get_execution_outputs_by_node_exec_id=AsyncMock(return_value={}),
    )
    tool_info = ToolInfo(
        tool_call=SimpleNamespace(id="call-1"),
        tool_name="fetch",
        tool_def={"function": {"name": "fetch", "_sink_node_id": "node-1"}},
        input_data={"url": "x"},
        field_mapping={},
    )
    params = ExecutionParams(
        user_id="user-1",
        graph_id="graph-1",
        node_id="orchestrator",
        graph_version=1,
        graph_exec_id=GRAPH_EXEC_ID,
        node_exec_id="orchestrator-exec",
        execution_context=ExecutionContext(root_execution_id=GRAPH_EXEC_ID),
    )
    with (
        patch(
            "backend.blocks.orchestrator.get_database_manager_async_client",
            return_value=db_client,
        ),
        patch.object(processor, "charge_node_usage", AsyncMock(return_value=(0, 0))),
    ):
        return await OrchestratorBlock()._execute_single_tool_with_manager(
            tool_info, params, processor
        )


def _start_orchestrator(loop, processor: ExecutionProcessor):
    """Start an Orchestrator node that makes one tool call, tracked by its run.
    Returns what the call handed back to the agent loop, if anything, and an
    event set when the Orchestrator ends."""
    handed_back: list[dict] = []
    ended = threading.Event()

    async def orchestrator():
        try:
            handed_back.append(await _orchestrator_tool_call(processor))
        finally:
            ended.set()

    processor.running_node_execution["orchestrator"].add_task(
        "orchestrator-exec", asyncio.run_coroutine_threadsafe(orchestrator(), loop)
    )
    return handed_back, ended


def _stop_the_run(processor: ExecutionProcessor) -> None:
    """Cancel the run's nodes, as _cleanup_graph_execution does."""
    for progress in processor.running_node_execution.values():
        progress.stop()


@pytest.mark.asyncio
async def test_a_stop_during_the_charge_still_settles_the_node(caplog):
    processor = ExecutionProcessor()
    charge_answers = asyncio.Event()
    run = _Run(asyncio.Event(), charge_answers.wait)

    with ExitStack() as stack:
        run.patches(stack)
        stack.enter_context(
            patch.object(processor, "_on_node_execution", new=_completed_block)
        )
        stack.enter_context(caplog.at_level(logging.WARNING))
        node_run = asyncio.ensure_future(
            run.node_run(processor, NodeExecutionProgress())
        )
        await run.charge_started.wait()
        node_run.cancel()
        await asyncio.sleep(0)
        assert not node_run.done()

        charge_answers.set()
        await node_run

    settled = run.settle_call()
    assert settled["status"] == ExecutionStatus.COMPLETED
    assert settled["stats"]["reconciled_cost_delta"] == 7
    run.update_graph.assert_awaited_once()
    assert run.graph_stats.cost == 7
    assert run.graph_stats.node_count == 1
    assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
    assert any("cancelled" in r.getMessage() for r in caplog.records)


def test_the_runs_cleanup_waits_for_a_stopped_nodes_bookkeeping():
    """The run's thread cancels the node with stop(), whose future is done at
    once, and wait_for_done must still hold the cleanup until the node's
    final status is written."""
    charge_answers = threading.Event()
    run = _Run(threading.Event(), _until(charge_answers))
    processor = ExecutionProcessor()
    progress = NodeExecutionProgress()
    with _node_loop() as loop, ExitStack() as stack:
        run.patches(stack)
        stack.enter_context(
            patch.object(processor, "_on_node_execution", new=_completed_block)
        )
        future = _start_node(loop, run, processor, progress)
        assert run.charge_started.wait(timeout=5)

        assert progress.stop() == ["node-exec-1"]
        assert future.done()
        with pytest.raises(TimeoutError):
            progress.wait_for_done(timeout=0.3)
        assert not run.settled()

        charge_answers.set()
        progress.wait_for_done(timeout=5)

        assert run.settle_call()["status"] == ExecutionStatus.COMPLETED
        run.update_graph.assert_awaited_once()


def test_the_runs_cleanup_waits_for_a_failed_blocks_error_write():
    """The stop lands while a failed block still writes its error output, and
    the write outlasts the unwind grace: the cleanup still waits for it and
    for the bookkeeping, so the node's FAILED status lands first."""
    error_write_started = threading.Event()
    error_write_answers = threading.Event()
    run = _Run(threading.Event())

    async def write_error(**kwargs):
        error_write_started.set()
        await _until(error_write_answers)()

    run.db_client.upsert_execution_output = AsyncMock(side_effect=write_error)
    processor = ExecutionProcessor()
    progress = NodeExecutionProgress()
    with _node_loop() as loop, ExitStack() as stack:
        run.patches(stack)
        stack.enter_context(
            patch("backend.executor.manager.execute_node", new=_failing_block)
        )
        stack.enter_context(
            patch("backend.executor.utils.NODE_UNWIND_GRACE_SECONDS", 0.1)
        )
        _start_node(loop, run, processor, progress)
        assert error_write_started.wait(timeout=5)

        assert progress.stop() == ["node-exec-1"]
        with pytest.raises(TimeoutError):
            progress.wait_for_done(timeout=0.5)
        assert not run.settled()

        error_write_answers.set()
        progress.wait_for_done(timeout=5)

        assert run.charge_calls == 1
        settled = run.settle_call()
        assert settled["status"] == ExecutionStatus.FAILED
        assert settled["stats"]["reconciled_cost_delta"] == 7
        run.update_graph.assert_awaited_once()


def test_a_block_that_ignores_the_stop_holds_the_cleanup_only_briefly():
    """A block that swallows the cancel must not hold a stopped run past the
    unwind grace, or the stop request would time out."""
    release = threading.Event()
    block_started = threading.Event()

    async def stubborn_block(**kwargs):
        block_started.set()
        while not release.is_set():
            try:
                await asyncio.sleep(0.01)
            except asyncio.CancelledError:
                pass
        return TimingInfo(cpu_time=0.1, wall_time=1.0), ExecutionStatus.COMPLETED

    run = _Run(threading.Event())
    processor = ExecutionProcessor()
    progress = NodeExecutionProgress()
    with _node_loop() as loop, ExitStack() as stack:
        run.patches(stack)
        stack.enter_context(
            patch.object(processor, "_on_node_execution", new=stubborn_block)
        )
        stack.enter_context(
            patch("backend.executor.utils.NODE_UNWIND_GRACE_SECONDS", 0.3)
        )
        _start_node(loop, run, processor, progress)
        assert block_started.wait(timeout=5)

        progress.stop()
        progress.wait_for_done(timeout=5)

        release.set()
        deadline = time.monotonic() + 5
        while not run.update_graph.await_count and time.monotonic() < deadline:
            time.sleep(0.01)
        run.update_graph.assert_awaited_once()


def test_a_stopped_run_keeps_its_worker_until_its_blocked_node_ends():
    """A block in a synchronous call holds its loop's thread, so it can't take
    a stop's cancel. The stop still ends the run after the unwind grace, and
    answers promptly, but the worker isn't handed back, to another run or to
    its owner's share, until the block has returned."""
    block_started = threading.Event()
    release = threading.Event()
    run_ended = threading.Event()

    async def block_in_a_synchronous_call(**kwargs):
        block_started.set()
        release.wait(timeout=30)
        return TimingInfo(cpu_time=0.1, wall_time=1.0), ExecutionStatus.COMPLETED

    run = _Run(threading.Event())
    processor = ExecutionProcessor()
    progress = NodeExecutionProgress()

    def stopped_run(run_processor: ExecutionProcessor, *_args):
        # What a stop does: cancel the node, wait out the grace, end the run
        run_processor.running_node_execution = {"node-1": progress}
        _start_node(loop, run, run_processor, progress)
        assert block_started.wait(timeout=5)
        progress.stop(stop_requested=True)
        progress.wait_for_done(timeout=5)
        run_ended.set()

    def worker():
        manager_module._tls.processor = processor
        manager_module.execute_graph(MagicMock(), threading.Event(), MagicMock())

    with _node_loop() as loop, ExitStack() as stack:
        run.patches(stack)
        stack.enter_context(
            patch.object(
                processor, "_on_node_execution", new=block_in_a_synchronous_call
            )
        )
        stack.enter_context(
            patch.object(ExecutionProcessor, "on_graph_execution", new=stopped_run)
        )
        stack.enter_context(
            patch("backend.executor.utils.NODE_UNWIND_GRACE_SECONDS", 0.1)
        )
        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        try:
            assert run_ended.wait(timeout=10)
            thread.join(timeout=1)
            assert thread.is_alive()
        finally:
            release.set()
        thread.join(timeout=10)
        assert not thread.is_alive()
        run.update_graph.assert_awaited_once()


def test_a_held_worker_that_cant_keep_the_runs_lock_says_so_once(caplog):
    """Without the run's lock, another worker can take the run up while its
    stopped node still runs here: the held worker says so, but only once,
    though it tries to refresh the lock every second."""
    node_ended = threading.Event()
    progress = MagicMock(spec=NodeExecutionProgress)
    progress.has_ended.side_effect = node_ended.is_set
    processor = ExecutionProcessor()
    processor.running_node_execution = {"node-1": progress}
    refreshes: list[bool] = []

    def lost_lock_refresh() -> bool:
        refreshes.append(False)
        if len(refreshes) == 2:
            node_ended.set()
        return False

    cluster_lock = MagicMock()
    cluster_lock.refresh.side_effect = lost_lock_refresh
    with caplog.at_level(logging.WARNING, logger=manager_module.__name__):
        processor.wait_for_nodes_to_end(cluster_lock)

    assert len(refreshes) == 2
    lock_warnings = [
        record.getMessage()
        for record in caplog.records
        if "the run's lock" in record.getMessage()
    ]
    assert len(lock_warnings) == 1
    assert "['node-1']" in lock_warnings[0]


def test_a_worker_held_for_long_keeps_saying_how_long(caplog):
    """A block that never returns keeps its worker for good, so the held
    worker repeats its warning, with the time it has waited, every
    STOPPED_NODE_WARNING_SECONDS."""
    node_ended = threading.Event()
    progress = MagicMock(spec=NodeExecutionProgress)
    progress.has_ended.side_effect = node_ended.is_set
    processor = ExecutionProcessor()
    processor.running_node_execution = {"node-1": progress}
    cluster_lock = MagicMock()
    cluster_lock.refresh.side_effect = lambda: node_ended.set() or True

    with (
        patch.object(manager_module, "STOPPED_NODE_WARNING_SECONDS", 0),
        caplog.at_level(logging.WARNING, logger=manager_module.__name__),
    ):
        processor.wait_for_nodes_to_end(cluster_lock)

    still_holding = [
        record.getMessage()
        for record in caplog.records
        if "Still holding this worker" in record.getMessage()
    ]
    assert len(still_holding) == 1
    assert re.search(r"\['node-1'\], \d+s on", still_holding[0])


@pytest.mark.parametrize(
    "added_on_read", [1, 2], ids=["while-listing-the-stopped", "while-holding"]
)
def test_a_node_added_while_the_worker_is_held_is_waited_for_too(
    added_on_read: int,
):
    """A stopped Orchestrator can carry on and run a tool node, adding it to
    the run's nodes from the node loop's thread while the held worker goes
    through them; the worker neither fails on that nor stops waiting early."""
    processor = ExecutionProcessor()
    orchestrator_ended = threading.Event()
    tool_ended = threading.Event()
    tool = MagicMock(spec=NodeExecutionProgress)
    tool.has_ended.side_effect = tool_ended.is_set
    orchestrator = MagicMock(spec=NodeExecutionProgress)
    orchestrator.has_ended.side_effect = orchestrator_ended.is_set
    ended = MagicMock(spec=NodeExecutionProgress)
    reads = 0

    def ended_while_the_tool_node_is_added() -> bool:
        # The other thread adds the tool node right as this one is read
        nonlocal reads
        reads += 1
        if reads == added_on_read:
            processor.running_node_execution["tool"] = tool
        return True

    ended.has_ended.side_effect = ended_while_the_tool_node_is_added
    processor.running_node_execution = {"ended": ended, "orchestrator": orchestrator}
    refreshes = 0

    def refresh() -> bool:
        nonlocal refreshes
        refreshes += 1
        if refreshes == 1:
            orchestrator_ended.set()
        if refreshes == 2:
            tool_ended.set()
        return True

    cluster_lock = MagicMock()
    cluster_lock.refresh.side_effect = refresh
    processor.wait_for_nodes_to_end(cluster_lock)

    # Held until the added tool node ended too, a pass after the Orchestrator
    assert refreshes == 2
    assert tool.has_ended.called


def test_a_tool_node_run_inline_holds_the_cleanup_only_for_itself():
    """The Orchestrator runs a tool node inline from its own long-lived task,
    tracked by a bare future. Once the tool node is done, a stop's cleanup
    must not also wait for the Orchestrator's task to end."""
    tool_done = threading.Event()
    orchestrator_ends = threading.Event()
    run = _Run(threading.Event())
    processor = ExecutionProcessor()
    progress = NodeExecutionProgress()
    progress.add_task("node-exec-1", Future())

    async def orchestrator():
        await run.node_run(processor, progress)
        tool_done.set()
        await _until(orchestrator_ends)()

    with _node_loop() as loop, ExitStack() as stack:
        run.patches(stack)
        stack.enter_context(
            patch("backend.executor.manager.execute_node", new=_block_with_no_outputs)
        )
        orchestrator_run = asyncio.run_coroutine_threadsafe(orchestrator(), loop)
        assert tool_done.wait(timeout=5)
        assert run.settle_call()["status"] == ExecutionStatus.COMPLETED

        progress.stop()
        progress.wait_for_done(timeout=2)

        orchestrator_ends.set()
        orchestrator_run.result(timeout=5)


def test_a_stop_during_a_tool_call_ends_the_orchestrator():
    """The tool node's own task takes the stop's cancel and settles as
    TERMINATED; the Orchestrator must end with the stop rather than read it as
    a failed tool call and carry on after its run has ended."""
    block_started = threading.Event()

    async def waiting_block(**kwargs):
        block_started.set()
        await asyncio.Event().wait()
        yield  # pragma: no cover - makes this an async generator

    run = _Run(threading.Event())
    processor = _processor_in_a_run(run)
    with _node_loop() as loop, ExitStack() as stack:
        run.patches(stack)
        stack.enter_context(
            patch("backend.executor.manager.execute_node", new=waiting_block)
        )
        handed_back, ended = _start_orchestrator(loop, processor)
        assert block_started.wait(timeout=5)

        _stop_the_run(processor)

        assert ended.wait(timeout=5)
        assert handed_back == []
        assert run.settle_call()["status"] == ExecutionStatus.TERMINATED


def test_a_stop_while_a_tool_node_settles_ends_the_orchestrator():
    """A stop that lands once the tool node's block has finished ends in
    on_node_execution's error logger, which returns None; the Orchestrator
    must still end with it."""
    charge_answers = threading.Event()
    run = _Run(threading.Event(), _until(charge_answers))
    processor = _processor_in_a_run(run)
    with _node_loop() as loop, ExitStack() as stack:
        run.patches(stack)
        stack.enter_context(
            patch.object(processor, "_on_node_execution", new=_completed_block)
        )
        handed_back, ended = _start_orchestrator(loop, processor)
        assert run.charge_started.wait(timeout=5)

        _stop_the_run(processor)
        charge_answers.set()

        assert ended.wait(timeout=5)
        assert handed_back == []
        assert run.settle_call()["status"] == ExecutionStatus.COMPLETED


@pytest.mark.asyncio
async def test_a_stopped_tool_node_ends_a_call_whose_task_was_not_cancelled():
    """In extended-thinking mode the tool call runs in the SDK's own task,
    which a stop does not cancel: the stopped tool node alone ends the call."""
    charge_answers = asyncio.Event()
    run = _Run(asyncio.Event(), charge_answers.wait)
    processor = _processor_in_a_run(run)
    with ExitStack() as stack:
        run.patches(stack)
        stack.enter_context(
            patch.object(processor, "_on_node_execution", new=_completed_block)
        )
        tool_call = asyncio.ensure_future(_orchestrator_tool_call(processor))
        await run.charge_started.wait()

        processor.running_node_execution["node-1"].stop()
        charge_answers.set()
        with pytest.raises(asyncio.CancelledError):
            await tool_call


@pytest.mark.asyncio
async def test_a_cancelled_tool_call_releases_the_tool_nodes_future():
    """The block's time limit cancels the Orchestrator's task with its run
    still going: the tool call ends with that cancel, and leaves the future
    the run tracks the tool node by done, so the run doesn't wait on it."""
    block_started = asyncio.Event()

    async def waiting_block(**kwargs):
        block_started.set()
        await asyncio.Event().wait()
        yield  # pragma: no cover - makes this an async generator

    run = _Run(asyncio.Event())
    processor = _processor_in_a_run(run)
    with ExitStack() as stack:
        run.patches(stack)
        stack.enter_context(
            patch("backend.executor.manager.execute_node", new=waiting_block)
        )
        tool_call = asyncio.ensure_future(_orchestrator_tool_call(processor))
        await block_started.wait()

        tool_call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await tool_call

    assert run.settle_call()["status"] == ExecutionStatus.TERMINATED
    assert processor.running_node_execution["node-1"].is_done()


def test_each_run_keeps_its_state_on_a_processor_of_its_own():
    """A tool call made after its run has ended lands in that run's state."""
    runs: list[ExecutionProcessor] = []

    def on_graph_execution(self, graph_exec, cancel, cluster_lock):
        self.running_node_execution = defaultdict(NodeExecutionProgress)
        self.execution_stats = GraphExecutionStats()
        self.execution_stats_lock = threading.Lock()
        runs.append(self)

    with (
        patch.object(
            manager_module._tls, "processor", ExecutionProcessor(), create=True
        ),
        patch.object(ExecutionProcessor, "on_graph_execution", on_graph_execution),
    ):
        for _ in range(2):
            manager_module.execute_graph(MagicMock(), threading.Event(), MagicMock())
    ended_run, next_run = runs

    run = _Run(threading.Event())
    with _node_loop() as loop, ExitStack() as stack:
        run.patches(stack)
        stack.enter_context(
            patch("backend.executor.manager.execute_node", new=_block_with_no_outputs)
        )
        asyncio.run_coroutine_threadsafe(
            _orchestrator_tool_call(ended_run), loop
        ).result(timeout=5)

    assert "node-1" in ended_run.running_node_execution
    assert not next_run.running_node_execution


def test_the_unwind_grace_is_one_deadline_for_the_whole_cleanup():
    """A node whose block ignores the cancel is waited for until the deadline
    the cleanup passes, not for a fresh grace of its own."""
    loop = asyncio.new_event_loop()
    try:
        progress = NodeExecutionProgress()
        progress.track_unwinding("node-exec-1", loop.create_future())

        with pytest.raises(TimeoutError):
            progress.wait_for_done(timeout=0.3)
        progress.wait_for_done(timeout=5, unwind_until=time.time())
    finally:
        loop.close()


@pytest.mark.asyncio
async def test_finishing_despite_cancel_survives_a_second_cancel():
    answers = asyncio.Event()
    finished = []

    async def work():
        await answers.wait()
        finished.append(True)

    caller = asyncio.ensure_future(_finish_despite_cancel(work()))
    await asyncio.sleep(0)
    for _ in range(2):
        caller.cancel()
        await asyncio.sleep(0)
    assert not caller.done()

    answers.set()
    with pytest.raises(asyncio.CancelledError):
        await caller
    assert finished == [True]
