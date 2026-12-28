"""Tests for replies that call several commands at once."""

from unittest.mock import MagicMock

import pytest

from forge.agent.base import BaseAgentConfiguration
from forge.agent.components import ComponentSystemError
from forge.components.action_history import EpisodicActionHistory
from forge.components.action_history.action_history import (
    ActionHistoryComponent,
    ActionHistoryConfiguration,
)
from forge.components.watchdog import WatchdogComponent
from forge.llm.providers.openai import OpenAIModelName
from forge.llm.providers.schema import (
    AssistantChatMessage,
    AssistantFunctionCall,
    AssistantToolCall,
    ChatMessage,
)
from forge.models.action import (
    ActionErrorResult,
    ActionProposal,
    ActionResult,
    ActionSuccessResult,
    combine_results,
)

READ_A, READ_B, READ_C = (
    AssistantFunctionCall(name="read_file", arguments={"filename": f"{name}.txt"})
    for name in "abc"
)
LIST = AssistantFunctionCall(name="list_folder", arguments={"folder": "missing"})
WRITE = AssistantFunctionCall(name="write_file", arguments={"filename": "a.txt"})
SUCCESS = ActionSuccessResult(outputs="line 1\nline 2")
FAILURE = ActionErrorResult.from_exception(FileNotFoundError("No such file"))


def propose(*tools: AssistantFunctionCall, as_tool_calls: int = -1) -> ActionProposal:
    """Propose these commands, called as this many tools (by default, all of them)."""
    first, *others = tools
    return ActionProposal(
        thoughts="",
        use_tool=first,
        use_tools=[first, *others] if others else None,
        raw_message=AssistantChatMessage(
            tool_calls=[
                AssistantToolCall(id=str(i), type="function", function=first)
                for i in range(len(tools) if as_tool_calls < 0 else as_tool_calls)
            ]
        ),
    )


def messages_after(proposal: ActionProposal, result: ActionResult) -> list[ChatMessage]:
    """What the model is told about its last reply."""
    history = EpisodicActionHistory[ActionProposal]()
    history.register_action(proposal)
    history.register_result(result)
    component = ActionHistoryComponent(
        history, len, MagicMock(), ActionHistoryConfiguration()
    )
    _, *results = component.get_messages()
    return results


def test_a_combined_result_keeps_every_result():
    tools = [READ_A, READ_B]

    mixed = combine_results(tools, [SUCCESS, FAILURE])
    failed = combine_results(tools, [FAILURE, FAILURE])

    assert mixed.status == "success"
    assert failed.status == "error"
    proposal = propose(*tools)
    assert proposal.match_results(mixed) == [(READ_A, SUCCESS), (READ_B, FAILURE)]
    assert proposal.match_results(failed) == [(READ_A, FAILURE), (READ_B, FAILURE)]
    assert str(mixed) == (
        "1. read_file:\n```\nline 1\nline 2\n```\n\n"
        "2. read_file: Action failed: 'No such file'"
    )


def test_the_result_of_a_single_command_stays_as_it_is():
    assert combine_results([READ_A], [SUCCESS]) is SUCCESS
    assert propose(READ_A).match_results(SUCCESS) == [(READ_A, SUCCESS)]


def test_results_survive_saving_and_loading_the_history():
    history = EpisodicActionHistory[ActionProposal]()
    history.register_action(propose(READ_A, READ_B))
    history.register_result(combine_results([READ_A, READ_B], [SUCCESS, FAILURE]))

    loaded = EpisodicActionHistory[ActionProposal].model_validate_json(
        history.model_dump_json()
    )

    result = loaded[0].result
    assert isinstance(result, ActionSuccessResult) and result.calls
    assert [str(call) for call in result.calls] == [str(SUCCESS), str(FAILURE)]


NO_FILE, NO_FOLDER = "read_file: No such file", "list_folder: No such folder"


@pytest.mark.parametrize(
    "tools, saved_result, expected",
    [
        (
            [READ_A, LIST, WRITE],
            ActionSuccessResult(outputs={"read_file": "Hello", "_errors": [NO_FOLDER]}),
            [("Hello", False), (NO_FOLDER, True), ("No result returned", True)],
        ),
        (  # It isn't known which of the files could not be read
            [READ_A, READ_B],
            ActionSuccessResult(outputs={"read_file": "Hello", "_errors": [NO_FILE]}),
            [(f"Hello\n\n{NO_FILE}", False)] * 2,
        ),
        (
            [READ_A, LIST],
            ActionErrorResult(reason=f"{NO_FILE}; {NO_FOLDER}"),
            [(f"{NO_FILE}; {NO_FOLDER}", True)] * 2,
        ),
    ],
)
def test_results_that_older_versions_saved_can_still_be_told_apart(
    tools: list[AssistantFunctionCall],
    saved_result: ActionResult,
    expected: list[tuple[str, bool]],
):
    history = EpisodicActionHistory[ActionProposal]()
    history.register_action(propose(*tools))
    history.register_result(saved_result)

    loaded = EpisodicActionHistory[ActionProposal].model_validate_json(
        history.model_dump_json()
    )

    assert loaded[0].result
    results = messages_after(loaded[0].action, loaded[0].result)
    assert [(m.content, getattr(m, "is_error")) for m in results] == expected


def test_the_history_shows_every_command():
    proposal = propose(READ_A, READ_B)
    history = EpisodicActionHistory[ActionProposal]()
    history.register_action(proposal)

    for text in (str(history[0]), history[0].format()):
        assert text.startswith(f"Executed `{READ_A}`, `{READ_B}`")


def test_commands_that_are_not_called_as_tools_each_get_their_own_result():
    proposal = propose(READ_A, READ_B, as_tool_calls=0)
    result = combine_results([READ_A, READ_B], [SUCCESS, FAILURE])

    assert [message.content for message in messages_after(proposal, result)] == [
        "read_file returned: ```\nline 1\nline 2\n```",
        "read_file raised an error: ```\nNo such file\n```",
    ]


def test_tool_calls_that_were_left_out_are_not_reported_as_executed():
    """Older versions saved only the result of the first command."""
    first, *others = messages_after(propose(READ_A, as_tool_calls=3), SUCCESS)

    assert first.content == "line 1\nline 2"
    assert [message.content for message in others] == ["Not executed"] * 2


@pytest.mark.parametrize(
    "tools, repeats",
    [
        ([READ_A, READ_B], True),
        ([READ_A, READ_C], False),
        ([READ_A], False),
    ],
)
def test_the_watchdog_compares_every_command(
    tools: list[AssistantFunctionCall], repeats: bool
):
    history = EpisodicActionHistory[ActionProposal]()
    for proposal in (propose(READ_C), propose(READ_A, READ_B)):
        history.register_action(proposal)
        history.register_result(SUCCESS)
    config = BaseAgentConfiguration(
        big_brain=False,
        fast_llm=OpenAIModelName.GPT6_LUNA,
        smart_llm=OpenAIModelName.GPT6_2_SOL,
    )
    watchdog = WatchdogComponent(config, history)

    if repeats:
        with pytest.raises(ComponentSystemError, match="Repetitive command detected"):
            watchdog.after_parse(propose(*tools))
    else:
        watchdog.after_parse(propose(*tools))
