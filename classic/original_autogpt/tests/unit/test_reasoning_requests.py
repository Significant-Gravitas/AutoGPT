"""Claude 5 refuses prompts that ask it to write out its reasoning."""

import json

import pytest
from autogpt.agents.agent import EXPLAIN_BRIEFLY, Agent
from autogpt.agents.prompt_strategies.tree_of_thoughts import (
    TreeOfThoughtsPromptStrategy,
)

from forge.llm.providers import CHAT_MODELS, ModelName
from forge.llm.providers.anthropic import AnthropicModelName
from forge.llm.providers.openai import OpenAIModelName
from forge.llm.providers.schema import (
    AssistantChatMessage,
    AssistantFunctionCall,
    AssistantToolCall,
    ChatModelResponse,
)

FINISH = AssistantToolCall(
    id="1",
    type="function",
    function=AssistantFunctionCall(name="finish", arguments={"reason": "done"}),
)


@pytest.mark.parametrize(
    "model, is_told",
    [
        (AnthropicModelName.CLAUDE5_6_SONNET_v1, True),
        (AnthropicModelName.CLAUDE5_5_HAIKU_v1, True),
        (AnthropicModelName.CLAUDE4_6_SONNET_v1, False),
        (OpenAIModelName.GPT4_1, False),
    ],
)
async def test_claude_5_is_told_to_only_explain_briefly(
    agent: Agent, monkeypatch: pytest.MonkeyPatch, model: ModelName, is_told: bool
) -> None:
    agent.config.smart_llm = model
    system_prompts = []

    async def reply(prompt, completion_parser, **_):
        system_prompts.append(prompt[0].content)
        message = AssistantChatMessage(content="", tool_calls=[FINISH])
        return ChatModelResponse(
            response=message,
            parsed_result=completion_parser(message),
            llm_info=CHAT_MODELS[model],
            prompt_tokens_used=0,
            completion_tokens_used=0,
        )

    monkeypatch.setattr(agent.llm_provider, "create_chat_completion", reply)

    await agent.propose_action()

    assert [EXPLAIN_BRIEFLY in prompt for prompt in system_prompts] == [is_told]


def test_tree_of_thoughts_reads_the_approaches_it_asks_for(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    monkeypatch.setenv("PROMPT_STRATEGY", "tree_of_thoughts")
    strategy = request.getfixturevalue("agent").prompt_strategy
    assert isinstance(strategy, TreeOfThoughtsPromptStrategy)
    candidate = {
        "approach": "Read the file first",
        "leads_to_action": True,
        "action_name": "read_file",
        "action_arguments": {"filename": "source.txt"},
    }
    assert all(f"'{key}'" in strategy.config.generate_instruction for key in candidate)

    strategy._process_generation(json.dumps([candidate]))

    [read] = strategy.pending_candidates
    assert read.thought == "Read the file first"
    assert read.leads_to_action
    assert read.action_name == "read_file"
    assert read.action_arguments == {"filename": "source.txt"}
