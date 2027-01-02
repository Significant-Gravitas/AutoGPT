import contextlib
from pathlib import Path
from typing import Any, Callable, Optional, get_args
from unittest.mock import AsyncMock, Mock

import pytest
from autogpt.agents.agent import Agent
from autogpt.agents.prompt_strategies.plan_execute import PlanExecutePromptStrategy
from autogpt.agents.prompt_strategies.reflexion import (
    ReflexionPhase,
    ReflexionPromptStrategy,
)
from autogpt.agents.prompt_strategies.rewoo import ReWOOPlan, ReWOOPromptStrategy
from autogpt.agents.prompt_strategies.tree_of_thoughts import Approach
from autogpt.app.config import PromptStrategyName
from autogpt.app.main import _ask_for_follow_up, run_interaction_loop

from forge.config.workspace_settings import AgentPermissions, WorkspaceSettings
from forge.llm.providers.anthropic import AnthropicModelName
from forge.llm.providers.multi import CHAT_MODELS
from forge.llm.providers.schema import (
    AssistantChatMessage,
    AssistantFunctionCall,
    AssistantToolCall,
    ChatMessage,
    ChatModelResponse,
    ToolResultMessage,
)
from forge.models.action import (
    ActionErrorResult,
    ActionProposal,
    ActionSuccessResult,
    combine_results,
)
from forge.permissions import ApprovalScope, CommandPermissionManager
from forge.utils.exceptions import AgentFinished, InvalidAgentResponseError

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
    # To count tokens for Claude models. These tests don't send any requests.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    return request.getfixturevalue("agent")


def tool_call_without_text(name: str, **arguments: str) -> AssistantChatMessage:
    """What GPT-5.4 usually replies when it has tools to choose from."""
    function = AssistantFunctionCall(name=name, arguments=arguments)
    return AssistantChatMessage(
        content="",
        tool_calls=[AssistantToolCall(id="1", type="function", function=function)],
    )


def call(name: str, **arguments: Any) -> AssistantFunctionCall:
    return AssistantFunctionCall(name=name, arguments=arguments)


def tool_calls(*calls: AssistantFunctionCall) -> AssistantChatMessage:
    """A reply that calls several tools at once."""
    return AssistantChatMessage(
        tool_calls=[
            AssistantToolCall(id=f"call_{i}", type="function", function=function)
            for i, function in enumerate(calls)
        ]
    )


def tool_results(prompt: list[ChatMessage]) -> list[tuple[str, bool]]:
    """The results that a prompt has for the tools, and whether they are errors."""
    messages = [m for m in prompt if isinstance(m, ToolResultMessage)]
    assert [m.tool_call_id for m in messages] == [
        f"call_{i}" for i in range(len(messages))
    ]
    return [(message.content, message.is_error) for message in messages]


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
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    *replies: AssistantChatMessage
    | Callable[[list[ChatMessage]], AssistantChatMessage],
    settings: Optional[list[dict[str, Any]]] = None,
) -> list[list[ChatMessage]]:
    """Let the agent's model give these replies, which can depend on the prompt.

    Returns the prompts it gets. Their settings are added to `settings`.
    """
    remaining = list(replies)
    prompts: list[list[ChatMessage]] = []

    async def reply(prompt, model_name, completion_parser, **kwargs):
        prompts.append(prompt)
        if settings is not None:
            settings.append(kwargs)
        message = remaining.pop(0)
        if not isinstance(message, AssistantChatMessage):
            message = message(prompt)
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

    assert proposal
    assert proposal.use_tool.name == "read_file"
    assert proposal.use_tool.arguments == {"filename": "source.txt"}


@every_strategy
def test_a_reply_without_text_or_tool_call_is_rejected(
    strategy: str, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    agent = agent_using(strategy, monkeypatch, request)

    with pytest.raises(InvalidAgentResponseError):
        agent.prompt_strategy.parse_response_content(AssistantChatMessage(content=""))


@every_strategy
async def test_each_command_of_a_reply_gets_its_own_result(
    strategy: str,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    agent = agent_using(strategy, monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    await agent.file_manager.workspace.write_file("other.txt", "Bye!")
    prompts = script_replies(
        agent,
        monkeypatch,
        tool_calls(
            call("read_file", filename="source.txt"),
            call("read_file", filename="missing.txt"),
            call("get_file_info", filename="other.txt"),  # not on the allow list
            call("read_file", filename="other.txt"),
        ),
        tool_calls(call("finish", reason="done")),
    )

    await agent.execute(await agent.propose_action())
    await agent.propose_action()

    source, missing, denied, other = tool_results(prompts[-1])
    assert source == ("Hello World!", False)
    assert "No such file or directory" in missing[0] and missing[1]
    assert "Permission denied for command 'get_file_info'" in denied[0] and denied[1]
    assert other == ("Bye!", False)


async def test_no_command_of_a_reply_runs_if_the_user_wants_something_else(
    agent: Agent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    await give_default_permissions(agent, tmp_path)
    assert agent.permission_manager
    answers = [
        (ApprovalScope.ONCE, "Write in English"),
        (ApprovalScope.DENY, "Leave b.txt alone"),
    ]
    monkeypatch.setattr(
        agent.permission_manager, "prompt_fn", lambda *_: answers.pop(0)
    )
    prompts = script_replies(
        agent,
        monkeypatch,
        tool_calls(
            call("copy_file", source="source.txt", destination="a.txt"),
            call("copy_file", source="source.txt", destination="b.txt"),
            call("copy_file", source="source.txt", destination="c.txt"),
        ),
        tool_calls(call("finish", reason="done")),
    )

    await agent.execute(await agent.propose_action())
    await agent.propose_action()

    workspace = agent.file_manager.workspace
    assert not any(map(workspace.exists, ("a.txt", "b.txt", "c.txt")))
    feedback = "Command not executed. User provided feedback: "
    feedback += "Write in English\nLeave b.txt alone"
    assert tool_results(prompts[-1]) == [(feedback, True)] * 3


async def test_a_comment_of_the_user_survives_an_unusable_reply(
    agent: Agent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    await give_default_permissions(agent, tmp_path)
    agent.event_history.append_user_feedback("Write in English")
    prompts = script_replies(
        agent,
        monkeypatch,
        AssistantChatMessage(content=""),
        tool_calls(call("read_file", filename="source.txt")),
        tool_calls(call("finish", reason="done")),
    )

    with pytest.raises(InvalidAgentResponseError):
        await agent.propose_action()
    await agent.execute(await agent.propose_action())
    await agent.propose_action()

    has_comment = [
        any("Write in English" in message.content for message in prompt)
        for prompt in prompts
    ]
    assert has_comment == [True, True, False]


async def test_a_reply_can_finish_along_with_other_commands(
    agent: Agent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    await give_default_permissions(agent, tmp_path)
    prompts = script_replies(
        agent,
        monkeypatch,
        tool_calls(
            call("finish", reason="It says Bye"),
            call("read_file", filename="missing.txt"),
        ),
        tool_calls(
            call("write_file", filename="target.txt", contents="Hello"),
            call("finish", reason="It says Hello"),
        ),
        tool_calls(call("finish", reason="done")),
    )

    # The model could not know yet that reading would fail
    await agent.execute(await agent.propose_action())
    with pytest.raises(AgentFinished, match="It says Hello"):
        await agent.execute(await agent.propose_action())

    assert tool_results(prompts[-1])[0] == (
        "Not finished, because another command failed",
        True,
    )
    assert agent.file_manager.workspace.read_file("target.txt") == "Hello"
    # Nothing is left to do, so a new task doesn't start with these commands
    assert agent.event_history.current_episode is None


@pytest.mark.parametrize("answer", ["Now count the words", ""])
@pytest.mark.parametrize(
    "others, results, had_finished",
    [
        ([], None, True),
        ([], [ActionSuccessResult(outputs="")], False),  # has a follow-up assignment
        (["read_file"], None, False),  # wasn't executed yet
        (["read_file"], [ActionSuccessResult(outputs="")] * 2, True),
        (["read_file"], [ActionErrorResult(reason="")] * 2, False),
    ],
)
def test_a_resumed_agent_asks_for_a_follow_up_if_it_had_finished(
    agent: Agent,
    monkeypatch: pytest.MonkeyPatch,
    others: list[str],
    results: list[ActionSuccessResult | ActionErrorResult] | None,
    had_finished: bool,
    answer: str,
) -> None:
    agent.state.task = "Read the file"
    ask = Mock(return_value=answer)
    monkeypatch.setattr("autogpt.app.main.clean_input", ask)
    tools = [*map(call, others), call("finish", reason="It says Hello")]
    history = agent.event_history
    history.register_action(
        ActionProposal(thoughts="", use_tool=tools[0], use_tools=tools)  # type: ignore
    )
    if results:
        history.register_result(combine_results(tools, results))

    _ask_for_follow_up(agent)

    assert ask.called is had_finished
    has_next_task = had_finished and bool(answer)
    assert agent.state.task == (answer if has_next_task else "Read the file")
    assert history.first_task == ("Read the file" if has_next_task else None)
    assert history[-1].user_message == (answer if has_next_task else None)


async def test_results_from_the_last_reply_are_shown(
    agent: Agent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Don't leave the loop's Ctrl-C handler behind for the other tests
    monkeypatch.setattr("autogpt.app.main.signal", Mock())
    await give_default_permissions(agent, tmp_path)
    read = call("read_file", filename="source.txt")
    script_replies(
        agent, monkeypatch, tool_calls(read, call("finish", reason="It says Hello"))
    )
    ui = AsyncMock()
    ui.show_spinner = lambda _: contextlib.nullcontext()

    await run_interaction_loop(agent, ui)

    shown = [display.args for display in ui.display_result.call_args_list]
    assert shown == [("read_file: Hello World!",)]


async def test_a_reply_can_finish_although_there_is_too_much_output(
    agent: Agent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    await give_default_permissions(agent, tmp_path)
    agent.config.send_token_limit = 300
    await agent.file_manager.workspace.write_file("long.txt", "word " * 101)
    read = call("read_file", filename="long.txt")
    done = call("finish", reason="Many words: " + "word " * 102)
    script_replies(agent, monkeypatch, tool_calls(read, done))

    with pytest.raises(AgentFinished, match="Many words"):
        await agent.execute(await agent.propose_action())

    result = agent.event_history[-1].result
    assert isinstance(result, ActionSuccessResult) and result.calls
    assert [call_result.status for call_result in result.calls] == ["error", "success"]


async def test_only_the_longest_output_is_left_out_if_there_is_too_much(
    agent: Agent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    await give_default_permissions(agent, tmp_path)
    agent.config.send_token_limit = 300
    await agent.file_manager.workspace.write_file("long.txt", "word " * 101)
    await agent.file_manager.workspace.write_file("medium.txt", "word " * 60)
    script_replies(
        agent,
        monkeypatch,
        tool_calls(
            call("read_file", filename="source.txt"),
            call("read_file", filename="long.txt"),
            call("read_file", filename="medium.txt"),
        ),
    )

    result = await agent.execute(await agent.propose_action())

    assert isinstance(result, ActionSuccessResult) and result.calls
    source, long, medium = result.calls
    assert source == ActionSuccessResult(outputs="Hello World!")
    assert medium == ActionSuccessResult(outputs="word " * 60)
    assert isinstance(long, ActionErrorResult) and "too much output" in long.reason


def test_results_without_a_tokenizer(
    agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first use of one downloads it, and a stop must not wait for that.

    If it isn't available, a long result gets left out, but not that of other commands.
    """
    count_tokens = Mock(side_effect=ConnectionError)
    monkeypatch.setattr(type(agent.llm_provider), "count_tokens", count_tokens)
    agent.config.send_token_limit = 300
    calls = [call("read_file", filename=name) for name in ("a.txt", "b.txt")]
    a, b = ActionSuccessResult(outputs="a" * 20), ActionSuccessResult(outputs="é" * 40)
    result = agent.combine_for_prompt(calls, [a, b])
    assert isinstance(result, ActionSuccessResult) and result.calls == [a, b]
    count_tokens.assert_not_called()

    long = ActionSuccessResult(outputs="é" * 41)
    result = agent.combine_for_prompt(calls, [a, long])
    assert isinstance(result, ActionSuccessResult) and result.calls
    assert result.calls[0] == a and result.calls[1].status == "error"


@pytest.mark.parametrize("other_calls", [0, 1])
async def test_lats_hears_which_action_failed(
    other_calls: int,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    agent = agent_using("lats", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    prompts = script_replies(
        agent,
        monkeypatch,
        tool_calls(
            call("read_file", filename="missing.txt"),
            *[call("read_file", filename="source.txt")] * other_calls,
        ),
        tool_calls(call("finish", reason="done")),
    )

    await agent.execute(await agent.propose_action())
    await agent.propose_action()

    reflection = "Previous reflection: Action failed: '[Errno 2] No such"
    assert any(reflection in message.content for message in prompts[-1])


@pytest.mark.parametrize(
    "other_file, success", [("a.txt", False), ("source.txt", True)]
)
async def test_reflexion_learns_from_a_single_failure_among_several_commands(
    other_file: str,
    success: bool,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    agent = agent_using("reflexion", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    read = [call("read_file", filename=name) for name in ("source.txt", other_file)]
    script_replies(agent, monkeypatch, tool_calls(*read))

    await agent.execute(await agent.propose_action())

    assert isinstance(agent.prompt_strategy, ReflexionPromptStrategy)
    assert agent.prompt_strategy.last_evaluation
    assert agent.prompt_strategy.last_evaluation.success is success


async def test_reflexion_reflects_on_every_command_of_a_reply(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("reflexion", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    prompts = script_replies(
        agent,
        monkeypatch,
        tool_calls(
            call("read_file", filename="source.txt"),
            call("list_folder", folder="."),
        ),
        tool_calls(call("read_file", filename="source.txt")),
        tool_calls(call("read_file", filename="source.txt")),
        tool_calls(call("finish", reason="done")),
    )

    for _ in range(3):
        await agent.execute(await agent.propose_action())
    await agent.propose_action()

    several, single, same_again = (prompt[-1].content for prompt in prompts[1:])
    assert (
        'Action: read_file, list_folder({"1": {"filename": "source.txt"}, '
        '"2": {"folder": "."}})\n'
        "Result: 1. read_file: Hello World!\n\n2. list_folder: ['source.txt']\n"
    ) in several
    # Doing the same again with the same result is worth another reflection
    for prompt in (single, same_again):
        assert (
            'Action: read_file({"filename": "source.txt"})\nResult: Hello World!\n'
        ) in prompt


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


async def test_rewoo_skips_the_steps_that_need_the_result_of_a_failed_step(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("rewoo", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    plan = """Plan: Read a file that does not exist.
#E1 = read_file(filename="missing.txt")
Plan: Copy it.
#E2 = write_file(filename="copy.txt", contents=#E1)
Plan: Write down how that went.
#E3 = write_file(filename="report.txt", contents="Copying: #E2")
Plan: Read the source file, which does not need any of that.
#E4 = read_file(filename="source.txt")"""
    prompts = script_replies(
        agent,
        monkeypatch,
        AssistantChatMessage(content=plan),
        tool_call_without_text("finish", reason="done"),
    )

    proposed = []
    for _ in range(3):
        proposal = await agent.propose_action()
        proposed.append(str(proposal.use_tool))
        if proposal.use_tool.name != "finish":
            await agent.execute(proposal)

    assert proposed == [
        "read_file(filename='missing.txt')",
        "read_file(filename='source.txt')",
        "finish(reason='done')",
    ]
    assert not agent.file_manager.workspace.exists("copy.txt")
    # The model hears what happened to each step before it decides how to go on
    _, first, second, third, fourth = prompts[-1][-1].content.split("Step ")
    assert "Result: Action failed: '[Errno 2] No such file" in first
    assert "Result: Not executed, because there is no #E1" in second
    assert "Result: Not executed, because there is no #E2" in third
    assert "Result: Hello World!" in fourth


def test_rewoo_fills_in_results() -> None:
    plan = ReWOOPlan(execution_results={"#E1": "one", "#E10": "ten"})

    arguments = {
        "whole": "#E1",
        "inside": "#E10, #E1.txt and #E1_a.txt",
        "nested": [{"text": "It says #E1"}],
        "unknown": "#E2",
        "color": "#E1D5C3",
        "number": 1,
    }

    assert plan.substitute_variables(arguments) == {
        "whole": "one",
        "inside": "ten, one.txt and one_a.txt",
        "nested": [{"text": "It says one"}],
        "unknown": "#E2",
        "color": "#E1D5C3",
        "number": 1,
    }


async def test_rewoo_writes_a_result_inside_a_longer_text(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("rewoo", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    plan = """Plan: Read the source file.
#E1 = read_file(filename="source.txt")
Plan: Write a report.
#E2 = write_file(filename="report.txt", contents="It says #E1")"""
    script_replies(agent, monkeypatch, AssistantChatMessage(content=plan))

    for _ in range(2):
        await agent.execute(await agent.propose_action())

    report = agent.file_manager.workspace.read_file("report.txt")
    assert report == "It says Hello World!"


async def test_plan_execute_asks_for_the_step_that_is_next(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("plan_execute", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    plan = tool_call_without_text("read_file", filename="source.txt")
    plan.content = PLAN_EXECUTE_PLAN
    prompts = script_replies(
        agent,
        monkeypatch,
        plan,
        tool_call_without_text("write_file", filename="target.txt", contents="Hello"),
        tool_call_without_text("finish", reason="done"),
    )

    for _ in range(2):
        await agent.execute(await agent.propose_action())
    await agent.propose_action()

    _, second_step, after_the_plan = (prompt[-1].content for prompt in prompts)
    assert "Current Step: Write its content to the target" in second_step
    assert "You have executed all steps of your plan" in after_the_plan
    assert "Write its content to the target -> Executed" in after_the_plan


async def test_plan_execute_makes_a_new_plan_after_three_failures(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("plan_execute", monkeypatch, request)
    agent.state.task = "Copy the source file"
    await give_default_permissions(agent, tmp_path)
    plan = tool_call_without_text("read_file", filename="missing.txt")  # fails
    plan.content = PLAN_EXECUTE_PLAN
    new_plan = tool_call_without_text("read_file", filename="source.txt")
    new_plan.content = PLAN_EXECUTE_PLAN.replace("the source file", "source.txt")
    prompts = script_replies(
        agent,
        monkeypatch,
        plan,
        tool_call_without_text("read_file", filename="missing.txt"),  # fails again
        tool_call_without_text("get_file_info", filename="source.txt"),  # not allowed
        new_plan,
        tool_call_without_text("finish", reason="done"),
    )

    for _ in range(4):
        await agent.execute(await agent.propose_action())
    await agent.propose_action()

    *_, second_try, third_try, replanning, after_it = (p[-1].content for p in prompts)
    for prompt in (second_try, third_try):
        assert "Current Step: Read the source file" in prompt
    assert "You need to adjust your plan" in replanning
    assert "Original Goal: Copy the source file" in replanning
    assert "Failed Step: Read the source file" in replanning
    assert "Error: Permission denied for command 'get_file_info'" in replanning
    # Without this, the model doesn't know which format the plan should have
    assert (
        PlanExecutePromptStrategy.default_configuration.planner_instruction
        in replanning
    )
    assert "Read source.txt -> Executed" in after_it
    assert "Current Step: Write its content to the target" in after_it


async def test_plan_execute_completes_a_step_only_with_its_own_command(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("plan_execute", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    take_notes = tool_call_without_text("write_file", filename="n.txt", contents="Hm")
    plan = take_notes.model_copy(update={"content": PLAN_EXECUTE_PLAN})
    prompts = script_replies(
        agent,
        monkeypatch,
        plan,
        tool_call_without_text("read_file", filename="missing.txt"),  # fails
        take_notes,
        tool_call_without_text("read_file", filename="source.txt"),
        tool_call_without_text("finish", reason="done"),
    )

    for _ in range(4):
        await agent.execute(await agent.propose_action())
    await agent.propose_action()

    *others, after_reading = (prompt[-1].content for prompt in prompts[1:])
    for prompt in others:
        assert "Current Step: Read the source file" in prompt
    assert "Current Step: Write its content to the target" in after_reading


async def test_plan_execute_accepts_any_command_for_a_step_that_names_none(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("plan_execute", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    plan = tool_call_without_text("read_file", filename="source.txt")
    plan.content = PLAN_EXECUTE_PLAN.replace("Command: read_file", "Command: none")
    done = tool_call_without_text("finish", reason="done")
    prompts = script_replies(agent, monkeypatch, plan, done)

    await agent.execute(await agent.propose_action())
    await agent.propose_action()

    assert "Current Step: Write its content to the target" in prompts[-1][-1].content


@pytest.mark.parametrize("reverse", [False, True])
async def test_plan_execute_moves_on_for_every_step_that_was_done(
    reverse: bool,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    agent = agent_using("plan_execute", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    write = call("write_file", filename="target.txt", contents="Hello")
    both_steps = [call("read_file", filename="source.txt"), write]
    if reverse:
        both_steps.reverse()
    plan = tool_calls(
        call("read_file", filename="missing.txt"),  # fails
        write,  # is not what the first step needs
    )
    plan.content = PLAN_EXECUTE_PLAN
    prompts = script_replies(
        agent,
        monkeypatch,
        plan,
        tool_calls(*both_steps),
        tool_calls(call("finish", reason="done")),
    )

    for _ in range(2):
        await agent.execute(await agent.propose_action())
    await agent.propose_action()

    _, first_step, after_the_plan = (prompt[-1].content for prompt in prompts)
    assert "Current Step: Read the source file" in first_step
    assert "- Later: Write its content to the target" in first_step
    assert "You have executed all steps of your plan" in after_the_plan
    assert "✓ Step 2: Write its content to the target" in after_the_plan


@pytest.mark.parametrize(
    "files, current_step",
    [
        (["missing.txt", "source.txt"], "Read the first file"),
        (["source.txt", "missing.txt"], "Read the second file"),
        (["source.txt", "source.txt"], "Compare them"),
    ],
)
async def test_plan_execute_tells_steps_with_the_same_command_apart(
    files: list[str],
    current_step: str,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    agent = agent_using("plan_execute", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    plan = tool_calls(*(call("read_file", filename=name) for name in files))
    plan.content = """1. Read the first file - Command: read_file
2. Read the second file - Command: read_file
3. Compare them - Command: execute_python_code

{"thoughts": {"observations": "", "reasoning": "", "self_criticism": ""}}"""
    done = tool_calls(call("finish", reason="done"))
    prompts = script_replies(agent, monkeypatch, plan, done)

    await agent.execute(await agent.propose_action())
    await agent.propose_action()

    assert f"Current Step: {current_step}" in prompts[-1][-1].content


async def test_plan_execute_does_not_mistake_another_call_for_a_step_that_failed(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("plan_execute", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    plan = tool_calls(
        call("write_file", filename="log.txt", contents="Copying"),
        call("read_file", filename="source.txt"),
        call("write_file", filename="..", contents="Hello World!"),  # fails
    )
    plan.content = PLAN_EXECUTE_PLAN
    done = tool_calls(call("finish", reason="done"))
    prompts = script_replies(agent, monkeypatch, plan, done)

    await agent.execute(await agent.propose_action())
    await agent.propose_action()

    assert "Current Step: Write its content to the target" in prompts[-1][-1].content


async def test_plan_execute_counts_failures_of_the_step_it_has_moved_on_to(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("plan_execute", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    write = call("write_file", filename="..", contents="Hello")  # fails
    plan = tool_calls(
        call("list_folder", folder="missing"),  # fails, but isn't in the plan
        write,
        call("read_file", filename="source.txt"),
    )
    plan.content = PLAN_EXECUTE_PLAN
    prompts = script_replies(
        agent,
        monkeypatch,
        plan,
        tool_calls(write),
        tool_calls(write),
        tool_calls(call("finish", reason="done")),
    )

    for _ in range(3):
        await agent.execute(await agent.propose_action())
    await agent.propose_action()

    replanning = prompts[-1][-1].content
    assert "You need to adjust your plan" in replanning
    assert "Failed Step: Write its content to the target" in replanning
    strategy = agent.prompt_strategy
    assert isinstance(strategy, PlanExecutePromptStrategy) and strategy.current_plan
    assert strategy.current_plan.failed_attempts == 3


async def test_plan_execute_completes_one_step_that_names_no_command_at_a_time(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("plan_execute", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    plan = tool_calls(
        call("read_file", filename="source.txt"), call("list_folder", folder=".")
    )
    plan.content = PLAN_EXECUTE_PLAN.replace(" - Command: read_file", "").replace(
        " - Command: write_file", ""
    )
    done = tool_calls(call("finish", reason="done"))
    prompts = script_replies(agent, monkeypatch, plan, done)

    await agent.execute(await agent.propose_action())
    await agent.propose_action()

    assert "Current Step: Write its content to the target" in prompts[-1][-1].content


async def test_a_new_task_gets_a_new_plan(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    # Don't leave the loop's Ctrl-C handler behind for the other tests
    monkeypatch.setattr("autogpt.app.main.signal", Mock())
    agent = agent_using("plan_execute", monkeypatch, request)
    agent.app_config.noninteractive_mode = False
    await give_default_permissions(agent, tmp_path)
    plan = tool_call_without_text("read_file", filename="source.txt")
    plan.content = PLAN_EXECUTE_PLAN
    done = tool_call_without_text("finish", reason="done")
    prompts = script_replies(agent, monkeypatch, plan, done, done)
    ui = AsyncMock()
    ui.show_spinner = lambda _: contextlib.nullcontext()
    ui.prompt_finish_continuation.side_effect = ["Now translate it", ""]

    await run_interaction_loop(agent, ui)

    first_task, _, second_task = (prompt[-1].content for prompt in prompts)
    for prompt in (first_task, second_task):
        assert "You need to create a step-by-step plan" in prompt
    assert "Now translate it" in second_task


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


@every_strategy
@pytest.mark.parametrize(
    "text, explanation",
    [
        ("I'll read the file.", "I'll read the file."),
        ("It has {braces} in it.", "It has {braces} in it."),
        ('{"thoughts": "Reading it"}', "Reading it"),
        ('{"thoughts": {"reasoning": "Reading it", "plan": "Copy it"}}', "Reading it"),
        ('Sure!\n```json\n{"reasoning": "Reading it"}\n```', "Reading it"),
        # Not what these fields can have
        ('{"reasoning": "Reading it", "plan": 1, "confidence": "high"}', "Reading it"),
        ('{"reasoning": null, "observations": "", "confidence": 90}', ""),
    ],
)
def test_an_action_does_not_need_complete_json(
    strategy: str,
    text: str,
    explanation: str,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    agent = agent_using(strategy, monkeypatch, request)
    reply = tool_call_without_text("read_file", filename="source.txt")
    reply.content = text

    proposal = agent.prompt_strategy.parse_response_content(reply)

    assert proposal
    assert proposal.use_tool.name == "read_file"
    assert proposal.explanation == explanation


@every_strategy
async def test_the_history_is_compressed_unless_a_plan_needs_no_prompt(
    strategy: str,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    agent = agent_using(strategy, monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    compress = AsyncMock()
    monkeypatch.setattr(agent.history, "prepare_messages", compress)
    plan = AssistantChatMessage(
        content=f"{PLAN_EXECUTE_PLAN}\n\n1. [8] Copy it\n\n{REWOO_PLAN}"
    )
    read = tool_call_without_text("read_file", filename="source.txt")
    asks_for_plan = strategy in ("rewoo", "plan_execute", "tree_of_thoughts")
    script_replies(agent, monkeypatch, *([plan] if asks_for_plan else []), *[read] * 2)

    for _ in range(2):
        await agent.execute(await agent.propose_action())

    assert compress.await_count == (1 if strategy == "rewoo" else 2)


async def test_rewoo_can_write_code(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("rewoo", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    plan = r"""Plan: Write a function (it's short).
#E1 = write_file(filename="hi.py", contents="def hi(name=\"you\"):\n    print(name)\n")
Plan: Read it.
#E2 = read_file(filename="hi.py")"""
    script_replies(agent, monkeypatch, AssistantChatMessage(content=plan))

    results = [await agent.execute(await agent.propose_action()) for _ in range(2)]

    code = 'def hi(name="you"):\n    print(name)\n'
    assert agent.file_manager.workspace.read_file("hi.py") == code
    assert results[1] == ActionSuccessResult(outputs=code)


async def test_feedback_on_a_planned_step_reaches_the_model_after_the_plan(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("rewoo", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    assert agent.permission_manager
    agent.permission_manager.prompt_fn = lambda *_: (ApprovalScope.ONCE, "Tidy up")
    plan = """Plan: Copy it.
#E1 = copy_file(source="source.txt", destination="copy.txt")
Plan: Read it.
#E2 = read_file(filename="copy.txt")"""
    done = tool_call_without_text("finish", reason="done")
    prompts = script_replies(
        agent, monkeypatch, AssistantChatMessage(content=plan), done
    )

    for _ in range(2):
        await agent.execute(await agent.propose_action())
    await agent.propose_action()

    assert "Tidy up" in "\n".join(message.content for message in prompts[-1])


async def test_rewoo_gives_every_planned_call_its_own_id(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    """APIs reject prompts with the same ID twice. Those can have plans of two tasks."""
    agent = agent_using("rewoo", monkeypatch, request)
    assert isinstance(agent.prompt_strategy, ReWOOPromptStrategy)
    await give_default_permissions(agent, tmp_path)
    script_replies(agent, monkeypatch, *[AssistantChatMessage(content=REWOO_PLAN)] * 2)

    ids = set()
    for _ in range(2):
        proposal = await agent.propose_action()
        ids.update(tool_call.id for tool_call in proposal.raw_message.tool_calls or [])
        await agent.execute(proposal)
        agent.prompt_strategy.reset()

    assert len(ids) == 2


async def test_plan_execute_gets_its_plan_in_a_reply_of_its_own(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("plan_execute", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    plan = """There are 2 steps. The first one is simple.

1. **Read `source.txt`** to get its content – Command: `read_file`
   - Depends on: nothing
2. Write the target (needs step 1)
   - **Command:** `write_file`

That's all."""
    read = tool_call_without_text("read_file", filename="source.txt")
    prompts = script_replies(
        agent, monkeypatch, AssistantChatMessage(content=plan), read, read
    )

    proposal = await agent.propose_action()
    await agent.execute(proposal)
    await agent.propose_action()

    assert proposal.use_tool.name == "read_file"
    planning, first_step, second_step = (prompt[-1].content for prompt in prompts)
    assert "Reply with only the plan" in planning
    assert "Current Step: Read `source.txt`** to get its content\n" in first_step
    assert "Current Step: Write the target (needs step 1)\n" in second_step


def test_plan_execute_asks_again_if_there_is_no_plan(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    strategy = agent_using("plan_execute", monkeypatch, request).prompt_strategy

    with pytest.raises(InvalidAgentResponseError, match="numbered list"):
        strategy.parse_response_content(AssistantChatMessage(content="Easy!"))


async def test_reflexion_learns_from_failures_in_words(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("reflexion", monkeypatch, request)
    agent.config.smart_llm = AnthropicModelName.CLAUDE5_6_SONNET_v1
    await give_default_permissions(agent, tmp_path)
    prompts = script_replies(
        agent,
        monkeypatch,
        tool_call_without_text("read_file", filename="missing.txt"),
        AssistantChatMessage(content="List the files before reading one."),
        tool_call_without_text("read_file", filename="source.txt"),
        tool_call_without_text("finish", reason="done"),
    )

    for _ in range(2):
        await agent.execute(await agent.propose_action())
    await agent.propose_action()

    # Only the failure takes a reply of its own
    _, reflection, *actions = (prompt[-1].content for prompt in prompts)
    assert "Reply with only the lesson" in reflection
    assert 'Action: read_file({"filename": "missing.txt"})' in reflection
    assert len(actions) == 2
    for prompt in actions:
        assert "List the files before reading one." in prompt


async def test_reflexion_learns_along_with_the_next_action_in_json(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("reflexion", monkeypatch, request)
    await give_default_permissions(agent, tmp_path)
    second = tool_call_without_text("read_file", filename="source.txt")
    second.content = """{"what_failed": "The file is missing",
        "lesson_learned": "List the files before reading one"}"""
    prompts = script_replies(
        agent,
        monkeypatch,
        tool_call_without_text("read_file", filename="missing.txt"),
        second,
        tool_call_without_text("finish", reason="done"),
    )

    await agent.execute(await agent.propose_action())
    proposal = await agent.propose_action()
    assert proposal.explanation == "List the files before reading one"
    assert isinstance(agent.prompt_strategy, ReflexionPromptStrategy)
    (reflection,) = agent.prompt_strategy.memory.reflections
    assert not reflection.success
    assert "Issue: The file is missing" in reflection.to_prompt_text()
    assert "Lesson: List the files before" in reflection.to_prompt_text()
    assert len(prompts) == 2


async def test_tree_of_thoughts_backtracks_when_an_approach_keeps_failing(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, tmp_path: Path
) -> None:
    agent = agent_using("tree_of_thoughts", monkeypatch, request)
    agent.history.config.enable_compression = False
    await give_default_permissions(agent, tmp_path)
    approaches = """1. [6] Copy the file
2. [9] Read and write the file
3. [2] Guess the content"""
    fails = tool_call_without_text("read_file", filename="missing.txt")
    works = tool_call_without_text("read_file", filename="source.txt")
    prompts = script_replies(
        agent,
        monkeypatch,
        AssistantChatMessage(content=approaches),
        *[fails, fails, works, fails, fails, fails],
        *[fails] * 3,
        AssistantChatMessage(content="1. [7] Ask for the content"),
        fails,
    )

    for _ in range(10):
        await agent.execute(await agent.propose_action())

    listing, *instructions = (prompt[-1].content for prompt in prompts)
    assert "List 3 distinct approaches" in listing
    # The best approach comes first. Something that works resets its failures.
    for prompt in instructions[:6]:
        assert "carrying out this approach: Read and write the file\n" in prompt
    for prompt in instructions[6:9]:
        assert "carrying out this approach: Copy the file\n" in prompt
        assert "- Read and write the file (last error: Action failed" in prompt
    # The last one is unlikely to work, so the model thinks of others
    assert "List 3 distinct approaches" in instructions[9]
    assert "- Copy the file (last error: Action failed" in instructions[9]
    assert "carrying out this approach: Ask for the content\n" in instructions[10]


@pytest.mark.parametrize(
    "text, score, description",
    [
        ("[8] Do it", 8, "Do it"),
        ("**[8/10]** Do it", 8, "Do it"),
        ("[8]: Do it", 8, "Do it"),
        ("**[8]:** Do it", 8, "Do it"),
        ("[8] - Do it", 8, "Do it"),
        ("[8]  -  Do it", 8, "Do it"),
        ("[8] : Do it", 8, "Do it"),
        ("[8] ./run.sh does it", 8, "./run.sh does it"),
        ("[8] /tmp has it", 8, "/tmp has it"),
        ("[8] -v shows it", 8, "-v shows it"),
        ("**Do it** (score: 8.5/10)", 8.5, "Do it"),
        ("[Score: 80] Do it", 10, "Do it"),
        ("Do it in 3 steps\n   - Read\n   - Write", 5, "Do it in 3 steps"),
    ],
)
def test_tree_of_thoughts_reads_approaches(
    text: str, score: float, description: str
) -> None:
    approach = Approach.from_text(text)

    assert (approach.score, approach.description) == (score, description)


async def test_steps_of_the_default_strategy_share_the_start_of_their_prompt(
    agent: Agent, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Model providers only charge a fraction for the part that they have cached."""
    await give_default_permissions(agent, tmp_path)
    settings: list[dict[str, Any]] = []
    prompts = script_replies(
        agent,
        monkeypatch,
        tool_calls(call("read_file", filename="source.txt")),
        tool_calls(call("write_file", filename="target.txt", contents="Hello")),
        tool_calls(call("finish", reason="done")),
        settings=settings,
    )

    for _ in range(2):
        await agent.execute(await agent.propose_action())
    await agent.propose_action()

    (first, *_), *others = prompts
    assert first.role == ChatMessage.Role.SYSTEM
    assert all(prompt[0] == first for prompt in others)
    functions = [step["functions"] for step in settings]
    assert functions[0] == functions[1] == functions[2]
