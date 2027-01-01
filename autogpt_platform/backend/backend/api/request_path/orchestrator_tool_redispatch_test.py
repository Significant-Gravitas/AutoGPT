"""A tool node whose worker goes away while the node runs is picked up again
from its stored row, against Postgres: on the input its first run had, and
charged once for it."""

import threading
from collections import Counter, defaultdict
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from backend.api.request_path.conftest import Accounts
from backend.blocks._base import BlockCost, BlockCostType
from backend.blocks.basic import StoreValueBlock
from backend.blocks.orchestrator import ExecutionParams, OrchestratorBlock
from backend.data.block_cost_config import BLOCK_COSTS
from backend.data.checked_writes_test_support import database_manager
from backend.data.db import prisma
from backend.data.execution import (
    ExecutionContext,
    ExecutionStatus,
    get_node_executions,
)
from backend.data.model import GraphExecutionStats, NodeExecutionStats
from backend.executor import billing, manager
from backend.executor.manager import ExecutionProcessor
from backend.executor.utils import NodeExecutionProgress
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


class _Wallets:
    """What each payer has paid in all, charges and refunds together: a person
    by their user id, an organization by its own."""

    def __init__(self) -> None:
        self.spent: Counter[str] = Counter()

    def spend_credits(self, *, user_id: str, cost: int, **_: Any) -> int:
        self.spent[user_id] += cost
        return 1_000

    def spend_org_credits(self, *, org_id: str, cost: int, **_: Any) -> int:
        self.spent[org_id] += cost
        return 1_000


@pytest.fixture
def wallets(monkeypatch: pytest.MonkeyPatch) -> _Wallets:
    """The wallets, and a price of one credit per item stored, held at what the
    input allows before the block runs."""
    wallets = _Wallets()

    def items(input_data: dict[str, Any]) -> NodeExecutionStats:
        return NodeExecutionStats(
            provider_cost=float(len(input_data.get("input") or [])),
            provider_cost_type="items",
        )

    async def run(self: Any, input_data: Any, **_: Any):
        self.merge_stats(items({"input": input_data.input}))
        yield "output", input_data.input

    monkeypatch.setattr(billing.settings.config, "enable_credit", True)
    monkeypatch.setattr(billing, "get_db_client", lambda: wallets)
    monkeypatch.setattr(billing, "handle_low_balance", MagicMock())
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
        StoreValueBlock,
        [BlockCost(cost_amount=1, cost_type=BlockCostType.ITEMS)],
    )
    monkeypatch.setattr(StoreValueBlock, "max_usage", lambda self, data: items(data))
    monkeypatch.setattr(StoreValueBlock, "run", run)
    return wallets


@pytest.mark.parametrize("where", ["personal", "organization"])
async def test_an_interrupted_tool_runs_again_on_its_input_and_is_charged_once(
    accounts: Accounts,
    wallets: _Wallets,
    monkeypatch: pytest.MonkeyPatch,
    where: str,
):
    me = await accounts.personal()
    org_id, team_id = (
        (me.org_id, me.team_id) if where == "personal" else await accounts.team_org(me)
    )
    payer = me.user_id if where == "personal" else org_id
    workflow = await accounts.workflow(me, org_id, team_id)
    node = await prisma.agentnode.create(
        data={
            "agentBlockId": StoreValueBlock().id,
            "agentGraphId": workflow.graph_id,
            "agentGraphVersion": 1,
            "constantInput": SafeJson({}),
        }
    )
    run = await prisma.agentgraphexecution.create(
        data={
            "agentGraphId": workflow.graph_id,
            "agentGraphVersion": 1,
            "userId": me.user_id,
            "organizationId": org_id,
            "teamId": team_id,
            "executionStatus": "RUNNING",
        }
    )
    context = ExecutionContext(
        user_id=me.user_id,
        graph_exec_id=run.id,
        organization_id=org_id,
        team_id=team_id,
        bills_own_wallet=where == "personal",
    )
    processor = ExecutionProcessor()
    processor.creds_manager = MagicMock()
    processor.running_node_execution = defaultdict(NodeExecutionProgress)
    processor.execution_stats = GraphExecutionStats()
    processor.execution_stats_lock = threading.Lock()
    # The mask stands for the credentials the run was started with.
    masks = {node.id: {"data": {"id": "cred-1"}}}
    processor.nodes_input_masks = masks
    pins = ["input_$_0", "input_$_1", "input_$_2", "data_#_id"]
    clean = {OrchestratorBlock.cleanup(pin): pin for pin in pins}
    tool = OrchestratorBlock._build_tool_info_from_args(
        "call-1",
        "store",
        dict(zip(clean, ["a", "b", "c", "another-workspace"])),
        {
            "function": {
                "name": "store",
                "parameters": {"properties": dict.fromkeys(clean, {})},
                "_field_mapping": clean,
                "_sink_node_id": node.id,
            }
        },
    )
    params = ExecutionParams(
        user_id=me.user_id,
        graph_id=workflow.graph_id,
        node_id="orchestrator",
        graph_version=1,
        graph_exec_id=run.id,
        node_exec_id="orchestrator-exec",
        execution_context=context,
    )

    async def nothing_yet(**_: Any):
        return
        yield

    async with database_manager(monkeypatch) as (client, _):
        monkeypatch.setattr(manager, "get_db_async_client", lambda: client)
        monkeypatch.setattr(
            "backend.blocks.orchestrator.get_database_manager_async_client",
            lambda: client,
        )
        for name in (
            "send_async_execution_update",
            "async_update_graph_execution_state",
            "log_system_credential_cost",
        ):
            monkeypatch.setattr(manager, name, AsyncMock())
        monkeypatch.setattr(
            manager.activity_events, "log_node_integration_activity", AsyncMock()
        )
        # The worker goes away after the node is marked RUNNING.
        with (
            patch.object(manager, "execute_node", nothing_yet),
            patch.object(
                processor, "_settle_node", AsyncMock(side_effect=RuntimeError("gone"))
            ),
        ):
            await OrchestratorBlock()._execute_single_tool_with_manager(
                tool, params, processor
            )

        [row] = await get_node_executions(run.id, statuses=[ExecutionStatus.RUNNING])
        assert wallets.spent == {payer: 3}
        assert row.input_data["input"] == ["a", "b", "c"]
        # A dispatch adds the masks itself. Neither they nor what the model sent
        # under them is stored as the node's input.
        assert "data" not in row.input_data

        # What the run's dispatch does with a row it finds RUNNING.
        entry = row.to_node_execution_entry(context)
        entry.redispatched_from = ExecutionStatus.RUNNING
        entry.pre_flight_charge = billing.redispatch_reconcile_baseline(entry)
        entry.inputs.update(masks[node.id])
        await processor.on_node_execution(
            node_exec=entry,
            node_exec_progress=NodeExecutionProgress(),
            nodes_input_masks=masks,
            graph_stats_pair=(GraphExecutionStats(), threading.Lock()),
        )
        [done] = await get_node_executions(run.id)

    assert done.status == ExecutionStatus.COMPLETED
    assert done.output_data["output"] == [["a", "b", "c"]]
    assert wallets.spent == {payer: 3}
