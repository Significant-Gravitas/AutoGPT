"""What a run picked up after its worker went away charges for a step whose
saved input the run overrides, against the real database and its service.

A step can be saved with a value it can't use, and still run fine because the
run sets that field. Picked up after a restart it must cost what it costs
without one. A step whose input really is unusable fails, and costs nothing.
"""

import asyncio
import threading
from collections import Counter, defaultdict
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.request_path.conftest import Accounts
from backend.blocks._base import BlockCost, BlockCostType
from backend.blocks.maths import CalculatorBlock
from backend.blocks.orchestrator import ExecutionParams, OrchestratorBlock
from backend.data.block_cost_config import BLOCK_COSTS
from backend.data.db import prisma
from backend.data.execution import (
    ExecutionContext,
    ExecutionStatus,
    GraphExecutionEntry,
    get_node_executions,
    update_node_execution_status,
    upsert_execution_input,
)
from backend.data.model import GraphExecutionStats, NodeExecutionStats
from backend.executor import billing, manager
from backend.executor.manager import ExecutionProcessor
from backend.executor.utils import NodeExecutionProgress
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")

# Held before the step runs, and what it turns out to use.
ESTIMATE, USED = 3, 1
ADD, UNUSABLE = "Add", "Combine"


class Run(BaseModel):
    """A run of a workflow with one Calculator step, and who pays for it."""

    context: ExecutionContext
    user_id: str
    graph_id: str
    node_id: str
    payer: str


class Wallets:
    """What each payer has paid in all, charges and refunds together: a person
    by their user id, an organization by its own."""

    def __init__(self) -> None:
        self.paid: Counter[str] = Counter()
        self.movements: list[int] = []

    def spend_credits(self, *, user_id: str, cost: int, **_: Any) -> int:
        return self._move(user_id, cost)

    def spend_org_credits(self, *, org_id: str, cost: int, **_: Any) -> int:
        return self._move(org_id, cost)

    def _move(self, payer: str, cost: int) -> int:
        self.paid[payer] += cost
        self.movements.append(cost)
        return 1_000


@pytest.fixture
def wallets(monkeypatch: pytest.MonkeyPatch) -> Wallets:
    """The wallets, and a Calculator priced by what it uses."""
    wallets = Wallets()

    def items(count: int) -> NodeExecutionStats:
        return NodeExecutionStats(
            provider_cost=float(count), provider_cost_type="items"
        )

    async def add(self: Any, input_data: CalculatorBlock.Input, **_: Any):
        self.merge_stats(items(USED))
        yield "result", input_data.a + input_data.b

    for module in (billing, manager):
        monkeypatch.setattr(module.settings.config, "enable_credit", True)
    monkeypatch.setattr(billing, "get_db_client", lambda: wallets)
    monkeypatch.setattr(billing, "handle_low_balance", MagicMock())
    monkeypatch.setattr(billing, "execution_usage_cost", MagicMock(return_value=(0, 0)))
    monkeypatch.setattr(
        billing,
        "get_database_manager_async_client",
        lambda: SimpleNamespace(
            spend_credits=AsyncMock(side_effect=wallets.spend_credits),
            spend_org_credits=AsyncMock(side_effect=wallets.spend_org_credits),
        ),
    )
    monkeypatch.setitem(
        BLOCK_COSTS,
        CalculatorBlock,
        [BlockCost(cost_amount=1, cost_type=BlockCostType.ITEMS)],
    )
    monkeypatch.setattr(
        CalculatorBlock, "max_usage", lambda self, data: items(ESTIMATE)
    )
    monkeypatch.setattr(CalculatorBlock, "run", add)
    return wallets


@pytest_asyncio.fixture(loop_scope="session", params=["personal", "organization"])
async def run(request, server: SpinTestServer, accounts: Accounts) -> Run:
    me = await accounts.personal()
    personal = request.param == "personal"
    org_id, team_id = (
        (me.org_id, me.team_id) if personal else await accounts.team_org(me)
    )
    workflow = await accounts.workflow(me, org_id, team_id)
    node = await prisma.agentnode.create(
        data={
            "agentBlockId": CalculatorBlock().id,
            "agentGraphId": workflow.graph_id,
            "agentGraphVersion": 1,
            "constantInput": SafeJson({"operation": UNUSABLE}),
        }
    )
    execution = await prisma.agentgraphexecution.create(
        data={
            "agentGraphId": workflow.graph_id,
            "agentGraphVersion": 1,
            "userId": me.user_id,
            "organizationId": org_id,
            "teamId": team_id,
            "executionStatus": "RUNNING",
        }
    )
    return Run(
        context=ExecutionContext(
            user_id=me.user_id,
            graph_id=workflow.graph_id,
            graph_exec_id=execution.id,
            graph_version=1,
            organization_id=org_id,
            team_id=team_id,
            bills_own_wallet=personal,
        ),
        user_id=me.user_id,
        graph_id=workflow.graph_id,
        node_id=node.id,
        payer=me.user_id if personal else org_id,
    )


@pytest.fixture
def worker() -> Iterator[ExecutionProcessor]:
    """An executor worker with its own loops, as it sets itself up."""
    processor = ExecutionProcessor()
    processor.creds_manager = IntegrationCredentialsManager()
    processor.running_node_execution = defaultdict(NodeExecutionProgress)
    processor.execution_stats = GraphExecutionStats()
    processor.execution_stats_lock = threading.Lock()
    loops = [asyncio.new_event_loop() for _ in range(2)]
    threads = [threading.Thread(target=loop.run_forever, daemon=True) for loop in loops]
    for thread in threads:
        thread.start()
    processor.node_execution_loop, processor.node_evaluation_loop = loops
    yield processor
    for loop, thread in zip(loops, threads):
        # Closes the async Redis clients the loop's code opened.
        asyncio.run_coroutine_threadsafe(loop.shutdown_asyncgens(), loop).result(10)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=10)
        loop.close()


@pytest.mark.parametrize("interrupted", [False, True], ids=["straight", "restarted"])
async def test_a_restart_doesnt_change_what_an_overridden_step_costs(
    run: Run, wallets: Wallets, worker: ExecutionProcessor, interrupted: bool
):
    """The model calls the step as a tool; the run sets the field whose saved
    value is unusable."""
    masks = {run.node_id: {"operation": ADD}}

    await _call_as_tool(run, worker, masks, {"a": 2, "b": 3}, dies=interrupted)
    if interrupted:
        assert wallets.paid == {run.payer: ESTIMATE}
        await _pick_up(run, worker, masks)

    [step] = await get_node_executions(run.context.graph_exec_id or "")
    assert step.status == ExecutionStatus.COMPLETED
    assert step.output_data["result"] == [5]
    assert wallets.paid == {run.payer: USED}


@pytest.mark.parametrize("interrupted", [False, True], ids=["straight", "restarted"])
@pytest.mark.parametrize(
    "saved, override",
    [(UNUSABLE, {}), (ADD, {"operation": UNUSABLE}), (UNUSABLE, {"a": 7})],
    ids=["saved", "override", "saved-beside-an-override"],
)
async def test_a_tool_call_with_an_unusable_input_costs_nothing(
    run: Run,
    wallets: Wallets,
    worker: ExecutionProcessor,
    saved: str,
    override: dict[str, Any],
    interrupted: bool,
):
    await prisma.agentnode.update(
        where={"id": run.node_id},
        data={"constantInput": SafeJson({"operation": saved})},
    )
    masks = {run.node_id: override}

    await _call_as_tool(run, worker, masks, {"a": 2, "b": 3}, dies=interrupted)
    if interrupted:
        await _pick_up(run, worker, masks)

    [step] = await get_node_executions(run.context.graph_exec_id or "")
    assert step.status == ExecutionStatus.FAILED
    assert "operation" in step.output_data["error"][0]
    assert wallets.movements == []


@pytest.mark.parametrize(
    "masks",
    [{}, {"a": 2}, {"operation": UNUSABLE}],
    ids=["no-override", "another-field", "unusable-override"],
)
@pytest.mark.parametrize("status", [ExecutionStatus.QUEUED, ExecutionStatus.RUNNING])
async def test_a_step_with_an_unusable_input_costs_nothing_after_a_restart(
    run: Run,
    wallets: Wallets,
    worker: ExecutionProcessor,
    masks: dict[str, Any],
    status: ExecutionStatus,
):
    """Such a step is queued only to fail. Nothing is charged for it, nor
    refunded, since nothing was paid."""
    graph_exec_id = run.context.graph_exec_id or ""
    # What the queue stored for it, the run's own values included.
    inputs = {"operation": UNUSABLE, "a": 2, "b": 3, **masks}
    for name, value in inputs.items():
        entry, _ = await upsert_execution_input(
            node_id=run.node_id,
            graph_exec_id=graph_exec_id,
            input_name=name,
            input_data=value,
        )
    for step_status in (ExecutionStatus.QUEUED, status):
        await update_node_execution_status(entry.node_exec_id, step_status, inputs)

    await _pick_up(run, worker, {run.node_id: masks} if masks else None)

    [step] = await get_node_executions(graph_exec_id)
    assert step.status == ExecutionStatus.FAILED
    assert wallets.movements == []


async def _call_as_tool(
    run: Run,
    worker: ExecutionProcessor,
    masks: dict[str, dict[str, Any]],
    arguments: dict[str, Any],
    dies: bool,
) -> None:
    """The Orchestrator runs the step as a tool; *dies* once it is RUNNING."""
    worker.nodes_input_masks = masks
    tool = OrchestratorBlock._build_tool_info_from_args(
        "call-1",
        "add",
        arguments,
        {
            "function": {
                "name": "add",
                "parameters": {"properties": dict.fromkeys(arguments, {})},
                "_field_mapping": {name: name for name in arguments},
                "_sink_node_id": run.node_id,
            }
        },
    )
    params = ExecutionParams(
        user_id=run.user_id,
        graph_id=run.graph_id,
        node_id="orchestrator",
        graph_version=1,
        graph_exec_id=run.context.graph_exec_id or "",
        node_exec_id="orchestrator-exec",
        execution_context=run.context,
    )

    async def nothing_yet(**_: Any):
        return
        yield

    call = OrchestratorBlock()._execute_single_tool_with_manager
    if not dies:
        await call(tool, params, worker)
        return
    with (
        patch.object(manager, "execute_node", nothing_yet),
        patch.object(
            worker, "_settle_node", AsyncMock(side_effect=RuntimeError("gone"))
        ),
    ):
        await call(tool, params, worker)


async def _pick_up(
    run: Run, worker: ExecutionProcessor, masks: dict[str, dict[str, Any]] | None
) -> None:
    """Another worker runs what the first left unfinished."""
    await asyncio.to_thread(
        worker._on_graph_execution,
        graph_exec=GraphExecutionEntry(
            user_id=run.user_id,
            graph_exec_id=run.context.graph_exec_id or "",
            graph_id=run.graph_id,
            graph_version=1,
            nodes_input_masks=masks,
            execution_context=run.context,
        ),
        cancel=threading.Event(),
        log_metadata=MagicMock(),
        execution_stats=GraphExecutionStats(),
        cluster_lock=MagicMock(),
    )
