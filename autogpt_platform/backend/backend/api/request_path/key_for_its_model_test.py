"""A step whose connection is for another service than the model it was given, as it
runs: with a real connection, and a server of its own in the other service's place."""

from collections.abc import AsyncIterator
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio
from aiohttp import web
from aiohttp.test_utils import TestServer
from pydantic import SecretStr

from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.llm import AITextGeneratorBlock, LLMModel
from backend.copilot import gate, tools
from backend.copilot.model import create_chat_session
from backend.data.execution import ExecutionContext, NodeExecutionEntry
from backend.data.graph import Link, Node
from backend.data.llm_registry.llm_models import is_switched_off
from backend.data.model import APIKeyCredentials
from backend.executor import manager
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.util.exceptions import BlockInputError
from backend.util.json import loads

pytestmark = pytest.mark.asyncio(loop_scope="session")


def _model(provider: str) -> str:
    return next(
        model.value
        for model in LLMModel
        if model.metadata.provider == provider and not is_switched_off(model)
    )


@pytest_asyncio.fixture(loop_scope="session")
async def arrived(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[list[str]]:
    """The keys of the calls that Anthropic gets."""
    keys: list[str] = []

    async def answer(request: web.Request) -> web.Response:
        keys.append(request.headers.get("x-api-key", ""))
        return web.json_response(
            {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude",
                "content": [{"type": "text", "text": "Hello"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 1, "output_tokens": 1},
            }
        )

    app = web.Application()
    app.router.add_post("/v1/messages", answer)
    async with TestServer(app) as server:
        monkeypatch.setenv("ANTHROPIC_BASE_URL", str(server.make_url("")).rstrip("/"))
        yield keys


FROM_ELSEWHERE = " The model may come from another step or from the run's inputs."


@pytest.mark.parametrize("where", ["over a link", "with the run", "in the step"])
async def test_a_step_stops_when_its_connection_is_for_another_service(
    accounts: Accounts, arrived: list[str], where: str
) -> None:
    person = await accounts.personal()
    key = await _connects(person, "openai")
    model = _model("anthropic")

    with pytest.raises(BlockInputError) as refused:
        await _runs(person, key, model, where)

    called = LLMModel(model).metadata.display_name
    assert str(refused.value).endswith(
        f"“Write the report” was given the model {called}, which is Anthropic's, but "
        "the step's connection is to OpenAI. Choose a connection to Anthropic for this "
        "step, or one of OpenAI's models."
        + ("" if where == "in the step" else FROM_ELSEWHERE)
    )
    assert arrived == []


async def test_a_step_runs_with_a_connection_to_its_models_service(
    accounts: Accounts, arrived: list[str]
) -> None:
    person = await accounts.personal()
    key = await _connects(person, "anthropic")

    said = await _runs(person, key, _model("anthropic"), "over a link")

    assert ("response", "Hello") in said
    assert arrived == ["made-up-anthropic-key"]


async def test_a_simulated_step_uses_no_key_and_isnt_refused(
    accounts: Accounts, arrived: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    async def simulated(*_: Any, **__: Any) -> AsyncIterator[tuple[str, Any]]:
        yield "response", "Simulated"

    monkeypatch.setattr(manager, "simulate_block", simulated)
    person = await accounts.personal()
    key = await _connects(person, "openai")

    said = await _runs(person, key, _model("anthropic"), "over a link", dry_run=True)

    assert ("response", "Simulated") in said
    assert arrived == []


async def test_otto_picks_the_key_by_the_model(
    accounts: Accounts, arrived: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single step that Otto runs takes no other, and asks for one instead."""
    monkeypatch.setattr(gate, "gate_mode", AsyncMock(return_value="off"))
    person = await accounts.personal()
    await _connects(person, "openai")
    chat = await create_chat_session(
        person.user_id,
        dry_run=False,
        organization_id=person.org_id,
        team_id=person.team_id,
    )
    asked = {"prompt": "Hi", "model": _model("anthropic")}

    answered = await tools.execute_tool(
        "run_capability",
        {"id": f"block:{AITextGeneratorBlock().id}", "input": asked},
        person.user_id,
        chat,
        "call",
        disabled_groups=(),
        disabled_tools=(),
    )

    said = loads(str(answered.output))
    assert said["type"] == "setup_requirements", said
    assert arrived == []


async def _connects(person: Account, provider: str) -> APIKeyCredentials:
    key = APIKeyCredentials(
        provider=provider, title="Mine", api_key=SecretStr(f"made-up-{provider}-key")
    )
    store = IntegrationCredentialsManager().scoped(person.org_id)
    await store.create(person.user_id, key)
    return key


async def _runs(
    person: Account,
    key: APIKeyCredentials,
    model: str,
    where: str,
    *,
    dry_run: bool = False,
) -> list[tuple[str, Any]]:
    """The step's outputs, as it gets *model* from *where*."""
    meta = key.model_dump(include={"id", "provider", "type", "title"})
    values = {"prompt": "Hi", "credentials": meta}
    node = Node(
        block_id=AITextGeneratorBlock().id,
        input_default=values | ({"model": model} if where == "in the step" else {}),
        metadata={"customized_name": "Write the report"},
    )
    if where == "over a link":
        link = Link(
            source_id="pick", source_name="output", sink_id=node.id, sink_name="model"
        )
        node.input_links = [link]
    entry = NodeExecutionEntry(
        user_id=person.user_id,
        graph_exec_id=str(uuid4()),
        graph_id=str(uuid4()),
        graph_version=1,
        node_exec_id=str(uuid4()),
        node_id=node.id,
        block_id=node.block_id,
        inputs={**values, "model": model},
        execution_context=ExecutionContext(
            user_id=person.user_id,
            organization_id=person.org_id,
            team_id=person.team_id,
            dry_run=dry_run,
        ),
    )
    masks = {node.id: {"model": model}} if where == "with the run" else None
    processor: Any = SimpleNamespace(creds_manager=IntegrationCredentialsManager())
    return [
        output
        async for output in manager.execute_node(
            node, entry, processor, nodes_input_masks=masks
        )
    ]
