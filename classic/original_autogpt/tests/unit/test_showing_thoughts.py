"""Models like Claude 5 say little about an action, or only summarize their thinking."""

import contextlib
import logging
from unittest.mock import AsyncMock, Mock

import pytest
from autogpt.agents.agent import Agent
from autogpt.agents.prompt_strategies.one_shot import AssistantThoughts
from autogpt.app.main import run_interaction_loop
from autogpt.app.ui.terminal.provider import TerminalUIProvider
from tests.unit.test_prompt_strategies import call, script_replies, tool_calls


async def test_the_summary_of_its_thinking_replaces_missing_thoughts(
    agent: Agent, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Don't leave the loop's Ctrl-C handler behind for the other tests
    monkeypatch.setattr("autogpt.app.main.signal", Mock())
    only_thinking = tool_calls(call("list_folder", folder="."))
    only_thinking.thinking = "I need to know which files there are."
    with_text = tool_calls(call("finish", reason="done"))
    with_text.thinking = "That was all."
    with_text.content = "There are no files, so I'm done."
    prompts = script_replies(agent, monkeypatch, only_thinking, with_text)
    ui = AsyncMock()
    ui.show_spinner = lambda _: contextlib.nullcontext()

    await run_interaction_loop(agent, ui)

    first, second = (c.kwargs["thoughts"] for c in ui.display_thoughts.call_args_list)
    assert isinstance(first, AssistantThoughts)
    assert first.reasoning == "I need to know which files there are."
    assert isinstance(second, AssistantThoughts)
    assert second.reasoning == "There are no files, so I'm done."
    # Claude could refuse a prompt that shows its thinking
    assert "which files there are" not in "\n".join(m.content for m in prompts[-1])


async def test_blank_thoughts_are_not_displayed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO)
    ui = TerminalUIProvider()
    blank = AssistantThoughts(observations="", reasoning="", self_criticism="", plan=[])

    await ui.display_thoughts("AutoGPT", blank)
    await ui.display_thoughts("AutoGPT", "")
    assert not caplog.records

    await ui.display_thoughts("AutoGPT", blank.model_copy(update={"reasoning": "Hm"}))
    assert [record.message for record in caplog.records] == ["Hm"]
