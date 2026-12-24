from pathlib import Path
from typing import get_args

import pytest
from autogpt.agents.agent import Agent
from autogpt.agents.prompt_strategies.plan_execute import PlanExecutePromptStrategy
from autogpt.agents.prompt_strategies.reflexion import (
    ReflexionPhase,
    ReflexionPromptStrategy,
)
from autogpt.agents.prompt_strategies.tree_of_thoughts import (
    ToTPhase,
    TreeOfThoughtsPromptStrategy,
)
from autogpt.app.config import PromptStrategyName

from forge.config.workspace_settings import AgentPermissions, WorkspaceSettings
from forge.llm.providers.multi import CHAT_MODELS
from forge.llm.providers.schema import (
    AssistantChatMessage,
    AssistantFunctionCall,
    AssistantToolCall,
    ChatMessage,
    ChatModelResponse,
)
from forge.permissions import CommandPermissionManager
from forge.utils.exceptions import InvalidAgentResponseError

every_strategy = pytest.mark.parametrize("strategy", get_args(PromptStrategyName))

REWOO_PLAN = """Plan: Read the source file.
#E1 = read_file(filename="source.txt")
Plan: Check whether the target exists.
#E2 = get_file_info(filename="target.txt")
Plan: Write the content to the target.
#E3 = write_file(filename="target.txt", contents=#E1)"""


PLAN_EXECUTE_PLAN = """1. Read the source file - Command: read_file
2. Write its content to the target - Command: write_file

{"thoughts": {"observations": "", "reasoning": "", "self_criticism": ""}}"""


def agent_using(
    strategy: str, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> Agent:
    monkeypatch.setenv("PROMPT_STRATEGY", strategy)
    return request.getfixturevalue("agent")


def tool_call_without_text(name: str, **arguments: str) -> AssistantChatMessage:
    """What GPT-5.4 usually replies when it has tools to choose from."""
    function = AssistantFunctionCall(name=name, arguments=arguments)
    return AssistantChatMessage(
        content="",
        tool_calls=[AssistantToolCall(id="1", type="function", function=function)],
    )


async def give_default_permissions(agent: Agent, tmp_path: Path) -> None:
    """Allow what `autogpt run` allows by default, and create a file to read."""
    agent.permission_manager = CommandPermissionManager(
        workspace=agent.file_manager.workspace.root,
        agent_dir=tmp_path,
        workspace_settings=WorkspaceSettings(),
        agent_permissions=AgentPermissions(),
    )
    await agent.file_manager.workspace.write_file("source.txt", "Hello World!")


def script_replies(
    agent: Agent, monkeypatch: pytest.MonkeyPatch, *replies: AssistantChatMessage
) -> list[list[ChatMessage]]:
    """Let the agent's model give these replies. Returns the prompts it gets."""
    remaining = list(replies)
    prompts: list[list[ChatMessage]] = []

    async def reply(prompt, model_name, completion_parser, **_):
        prompts.append(prompt)
        message = remaining.pop(0)
        return ChatModelResponse(
            response=message,
            parsed_result=completion_parser(message),
            llm_info=CHAT_MODELS[model_name],
            prompt_tokens_used=0,
            completion_tokens_used=0,
        )

    monkeypatch.setattr(agent.llm_provider, "create_chat_completion", reply)
    return prompts


@every_strategy
def test_a_tool_call_without_text_is_accepted(
    strategy: str, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    agent = agent_using(strategy, monkeypatch, request)

    proposal = agent.prompt_strategy.parse_response_content(
        tool_call_without_text("read_file", filename="source.txt")
    )

    assert proposal.use_tool.name == "read_file"
    assert proposal.use_tool.arguments == {"filename": "source.txt"}


@every_strategy
def test_a_reply_without_text_or_tool_call_is_rejected(
    strategy: str, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    agent = agent_using(strategy, monkeypatch, request)

    with pytest.raises(InvalidAgentResponseError):
        agent.prompt_strategy.parse_response_content(AssistantChatMessage(content=""))


def test_reflexion_stores_no_lesson_from_a_reply_without_text(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    strategy = agent_using("reflexion", monkeypatch, request).prompt_strategy
    assert isinstance(strategy, ReflexionPromptStrategy)
    strategy.record_action("read_file", {"filename": "missing.txt"})
    strategy.record_result("No such file", success=False)
    assert strategy.current_phase == ReflexionPhase.REFLECTING

    strategy.parse_response_content(tool_call_without_text("list_folder", folder="."))

    assert strategy.memory.reflections == []
    assert strategy.current_phase == ReflexionPhase.PROPOSING
    assert strategy.last_action == {"name": "list_folder", "arguments": {"folder": "."}}


def test_tree_of_thoughts_ignores_replies_without_text(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    strategy = agent_using("tree_of_thoughts", monkeypatch, request).prompt_strategy
    assert isinstance(strategy, TreeOfThoughtsPromptStrategy)
    reply = tool_call_without_text("read_file", filename="source.txt")
    reply.content = """{"thoughts": {"reasoning": "", "evaluation": ""},
        "candidates": [{"thought": "Read the source file"}]}"""
    strategy.parse_response_content(reply)
    assert strategy.tree
    tree = strategy.tree.summary()

    strategy.parse_response_content(tool_call_without_text("finish", reason="done"))
    with pytest.raises(InvalidAgentResponseError):
        strategy.parse_response_content(AssistantChatMessage(content=""))

    assert strategy.tree.summary() == tree
    assert strategy.current_phase == ToTPhase.GENERATING


async def test_rewoo_leaves_its_plan_when_a_step_is_denied(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("rewoo", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    prompts = script_replies(
        agent,
        monkeypatch,
        AssistantChatMessage(content=REWOO_PLAN),
        tool_call_without_text("read_file", filename="source.txt"),
        tool_call_without_text("finish", reason="done"),
    )

    proposed = []
    for _ in range(4):
        proposal = await agent.propose_action()
        proposed.append(proposal.use_tool.name)
        if proposal.use_tool.name != "finish":
            await agent.execute(proposal)

    # Two steps from the plan, then the model decides instead of the plan
    assert proposed == ["read_file", "get_file_info", "read_file", "finish"]
    for prompt in prompts[1:]:
        _, first, second, third = prompt[-1].content.split("Step ")
        assert "Result: Hello World!" in first
        assert "Result: Not executed: Permission denied" in second
        assert "Result:" not in third


async def test_plan_execute_stays_on_a_step_until_it_succeeds(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("plan_execute", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    plan = tool_call_without_text("read_file", filename="missing.txt")  # fails
    plan.content = PLAN_EXECUTE_PLAN
    script_replies(
        agent,
        monkeypatch,
        plan,
        tool_call_without_text("read_file", filename="missing.txt"),  # fails again
        tool_call_without_text("get_file_info", filename="source.txt"),  # not allowed
        tool_call_without_text("read_file", filename="source.txt"),
        tool_call_without_text("finish", reason="done"),
    )
    strategy = agent.prompt_strategy
    assert isinstance(strategy, PlanExecutePromptStrategy)

    current_steps = []
    for _ in range(5):
        proposal = await agent.propose_action()
        assert strategy.current_plan
        current_steps.append(strategy.current_plan.current_step_index)
        if proposal.use_tool.name != "finish":
            await agent.execute(proposal)

    assert current_steps == [0, 0, 0, 0, 1]
