"""Claude 5 refuses prompts that ask it to write out its reasoning."""

import re
from pathlib import Path
from typing import Any

import pytest
from tests.unit.test_prompt_strategies import (
    agent_using,
    call,
    every_strategy,
    give_default_permissions,
    script_replies,
    tool_calls,
)

from forge.llm.providers import ModelName
from forge.llm.providers.anthropic import AnthropicModelName
from forge.llm.providers.openai import OpenAIModelName
from forge.llm.providers.schema import AssistantChatMessage, ChatMessage

# What https://platform.claude.com/docs/en/build-with-claude/refusals-and-fallback says
# to avoid, in the ways that these prompts used to ask for it
ASKS_FOR_REASONING = re.compile(
    r"reasoning|respond.* JSON|JSON format|thoughts?\??:|self_\w+\??:", re.IGNORECASE
)

PLAN = """1. [9] Read the file - Command: read_file
2. [2] Do nothing - Command: finish

Plan: Read the file.
#E1 = read_file(filename="missing.txt")"""


def reply(prompt: list[ChatMessage]) -> AssistantChatMessage:
    """Plan if asked to. Otherwise, keep trying to read a file that doesn't exist."""
    if "invoke any command yet" in prompt[-1].content or "#E2" in prompt[-1].content:
        return AssistantChatMessage(content=PLAN)
    return tool_calls(call("read_file", filename="missing.txt"))


@pytest.mark.parametrize(
    "model, is_asked",
    [
        (AnthropicModelName.CLAUDE5_5_HAIKU_v1, False),
        (AnthropicModelName.CLAUDE5_6_SONNET_v1, False),
        (AnthropicModelName.CLAUDE5_6_OPUS_v1, False),
        (AnthropicModelName.CLAUDE5_2_FABLE_v1, False),
        (AnthropicModelName.CLAUDE4_6_SONNET_v1, True),
        (OpenAIModelName.GPT4_1, True),
    ],
)
@every_strategy
async def test_only_other_models_are_asked_for_their_reasoning(
    strategy: str,
    model: ModelName,
    is_asked: bool,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    tmp_path: Path,
) -> None:
    agent = agent_using(strategy, monkeypatch, request)
    agent.config.smart_llm = model
    agent.history.config.enable_compression = False
    await give_default_permissions(agent, tmp_path)
    prompts = script_replies(agent, monkeypatch, *[reply] * 30)

    # Enough failures to make a new plan, and to have older steps in the prompt
    for _ in range(8):
        await agent.execute(await agent.propose_action())

    asks = [
        ASKS_FOR_REASONING.findall("\n".join(message.content for message in prompt))
        for prompt in prompts
    ]
    if is_asked:
        assert any(asks)
    else:
        assert asks == [[]] * len(prompts)


@pytest.mark.parametrize(
    "model, budget",
    [
        (AnthropicModelName.CLAUDE4_5_HAIKU_v1, 2000),
        (AnthropicModelName.CLAUDE5_6_SONNET_v1, None),
        (OpenAIModelName.GPT4_1, None),
    ],
)
async def test_only_models_that_take_a_thinking_budget_get_one(
    model: ModelName,
    budget: int | None,
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
) -> None:
    agent = agent_using("one_shot", monkeypatch, request)
    agent.config.smart_llm = model
    agent.app_config.thinking_budget_tokens = 2000
    settings: list[dict[str, Any]] = []
    script_replies(agent, monkeypatch, reply, settings=settings)

    await agent.propose_action()

    assert settings[0].get("thinking_budget_tokens") == budget
