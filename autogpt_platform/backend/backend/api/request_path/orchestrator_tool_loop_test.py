"""The Orchestrator's whole tool loop, against Postgres and a stand-in for
OpenAI's API on this machine: the model calls a tool whose inputs are pins
(``input_#_name``), the executor runs it, and the model gets its answer."""

import copy
import json
import threading
from collections import defaultdict
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from pydantic import SecretStr

from backend.api.request_path.conftest import Accounts
from backend.blocks.basic import StoreValueBlock
from backend.blocks.orchestrator import OrchestratorBlock
from backend.data.checked_writes_test_support import database_manager
from backend.data.db import prisma
from backend.data.execution import (
    ExecutionContext,
    ExecutionStatus,
    get_node_executions,
)
from backend.data.llm_registry.llm_models import LLMModel
from backend.data.model import APIKeyCredentials, GraphExecutionStats
from backend.executor import manager
from backend.executor.manager import ExecutionProcessor
from backend.executor.utils import NodeExecutionProgress
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


class _FakeOpenAI:
    """Calls the tool with each of *calls* in turn, then says it is done."""

    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self.calls = calls
        self.requests: list[dict[str, Any]] = []

    async def answer(self, request: web.Request) -> web.Response:
        body = await request.json()
        self.requests.append(body)
        turn = len(self.requests)
        if turn <= len(self.calls):
            [tool] = body["tools"]
            # The tool's own parameter names, matched by how each pin ends.
            names = {
                name.split("_")[-1]: name for name in tool["parameters"]["properties"]
            }
            output: dict[str, Any] = {
                "type": "function_call",
                "id": f"fc_{turn}",
                "call_id": f"call_{turn}",
                "name": tool["name"],
                "status": "completed",
                "arguments": json.dumps(
                    {names[pin]: value for pin, value in self.calls[turn - 1].items()}
                ),
            }
        else:
            output = {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {"type": "output_text", "text": "Done.", "annotations": []}
                ],
            }
        return web.json_response(
            {
                "id": f"resp_{turn}",
                "object": "response",
                "created_at": 0,
                "status": "completed",
                "model": body["model"],
                "output": [output],
                "parallel_tool_calls": False,
                "tool_choice": "auto",
                "tools": [],
                "usage": {
                    "input_tokens": 1,
                    "output_tokens": 1,
                    "total_tokens": 2,
                    "input_tokens_details": {"cached_tokens": 0},
                    "output_tokens_details": {"reasoning_tokens": 0},
                },
            }
        )


async def test_the_model_calls_a_tool_by_its_pins_and_reads_the_answer(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """The first call also names a pin under a field the run has masked; the
    second leaves it out."""
    me = await accounts.personal()
    workflow = await accounts.workflow(me)
    orchestrator, tool = [
        await prisma.agentnode.create(
            data={
                "agentBlockId": block.id,
                "agentGraphId": workflow.graph_id,
                "agentGraphVersion": 1,
                "constantInput": SafeJson(saved),
            }
        )
        for block, saved in (
            (OrchestratorBlock(), {}),
            (StoreValueBlock(), {"data": {"id": "saved-on-the-node"}}),
        )
    ]
    for pin in ("input_#_name", "input_#_nickname", "data_#_id"):
        await prisma.agentnodelink.create(
            data={
                "agentNodeSourceId": orchestrator.id,
                "sourceName": "tools",
                "agentNodeSinkId": tool.id,
                "sinkName": pin,
            }
        )
    run = await prisma.agentgraphexecution.create(
        data={
            "agentGraphId": workflow.graph_id,
            "agentGraphVersion": 1,
            "userId": me.user_id,
            "organizationId": me.org_id,
            "teamId": me.team_id,
            "executionStatus": "RUNNING",
        }
    )
    people = [{"name": "Ada", "nickname": "Al"}, {"name": "Bob", "nickname": "Bo"}]
    model = _FakeOpenAI([{**people[0], "id": "from-the-model"}, people[1]])
    app = web.Application()
    app.router.add_post("/v1/responses", model.answer)
    masks = {tool.id: {"data": {"id": "from-the-run"}}}
    processor = ExecutionProcessor()
    processor.creds_manager = MagicMock()
    processor.running_node_execution = defaultdict(NodeExecutionProgress)
    processor.execution_stats = GraphExecutionStats()
    processor.execution_stats_lock = threading.Lock()
    processor.nodes_input_masks = copy.deepcopy(masks)
    ran_on: list[Any] = []

    async def store(self: Any, input_data: Any, **_: Any):
        ran_on.append((input_data.input, input_data.data))
        yield "output", input_data.input

    monkeypatch.setattr(StoreValueBlock, "run", store)
    for name in ("send_async_execution_update", "log_system_credential_cost"):
        monkeypatch.setattr(manager, name, AsyncMock())
    monkeypatch.setattr(manager, "async_update_graph_execution_state", AsyncMock())
    monkeypatch.setattr(
        manager.activity_events, "log_node_integration_activity", AsyncMock()
    )

    async with (
        TestServer(app) as server,
        database_manager(monkeypatch) as (client, _),
    ):
        monkeypatch.setenv("OPENAI_BASE_URL", str(server.make_url("/v1")))
        monkeypatch.setattr(manager, "get_db_async_client", lambda: client)
        monkeypatch.setattr(
            "backend.blocks.orchestrator.get_database_manager_async_client",
            lambda: client,
        )
        outputs = {
            name: value
            async for name, value in OrchestratorBlock().run(
                OrchestratorBlock.Input.model_construct(
                    prompt="Store both people.",
                    model=LLMModel.GPT5_4_MINI,
                    agent_mode_max_iterations=5,
                ),
                credentials=APIKeyCredentials(
                    provider="openai", api_key=SecretStr("not-a-key")
                ),
                graph_id=workflow.graph_id,
                node_id=orchestrator.id,
                graph_exec_id=run.id,
                node_exec_id="orchestrator-exec",
                user_id=me.user_id,
                graph_version=1,
                execution_context=ExecutionContext(
                    user_id=me.user_id,
                    graph_exec_id=run.id,
                    organization_id=me.org_id,
                    team_id=me.team_id,
                ),
                execution_processor=processor,
            )
        }

    assert ran_on == [(person, {"id": "from-the-run"}) for person in people]
    assert processor.nodes_input_masks == masks
    assert outputs["finished"] == "Done."
    rows = await get_node_executions(run.id, node_id=tool.id)
    assert [row.status for row in rows] == [ExecutionStatus.COMPLETED] * 2
    answers = [
        json.loads(item["output"])
        for item in model.requests[-1]["input"]
        if item.get("type") == "function_call_output"
    ]
    assert answers == [{"output": [person]} for person in people]
