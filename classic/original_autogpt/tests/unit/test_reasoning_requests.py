"""Claude 5 refuses prompts that ask it to write out its reasoning."""

import pytest
from autogpt.agents.agent import EXPLAIN_BRIEFLY, Agent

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


@pytest.mark.parametrize(
    "model, warns",
    [
        (AnthropicModelName.CLAUDE5_6_SONNET_v1, True),
        (OpenAIModelName.GPT4_1, False),
    ],
)
def test_tree_of_thoughts_warns_that_claude_5_refuses_it(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    caplog: pytest.LogCaptureFixture,
    model: ModelName,
    warns: bool,
) -> None:
    monkeypatch.setenv("PROMPT_STRATEGY", "tree_of_thoughts")
    monkeypatch.setenv("SMART_LLM", model)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")

    request.getfixturevalue("agent")

    assert (f"{model.value} refuses" in caplog.text) is warns
