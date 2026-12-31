"""Grok models called directly on the user's own xAI API key."""

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import SecretStr, TypeAdapter

from backend.blocks import llm
from backend.data.block_cost_config import BLOCK_COSTS
from backend.data.model import APIKeyCredentials
from backend.integrations.credentials_store import DEFAULT_CREDENTIALS
from backend.integrations.providers import ProviderName
from backend.util.llm import providers

DIRECT_MODELS = ["grok-4.7", "grok-4.3"]

USER_CREDENTIALS = APIKeyCredentials(
    id="0c1b9b0e-6f4e-4a53-9a55-3f1f5d0f6a11",
    provider="xai",
    api_key=SecretStr("xai-test-key"),
    title="My xAI key",
)


@pytest.mark.parametrize("slug", DIRECT_MODELS)
def test_the_node_asks_for_an_xai_key_for_a_direct_grok_model(slug):
    schema = llm.AITextGeneratorBlock.Input.get_field_schema("credentials")

    assert llm.LLMModel(slug).metadata.provider == ProviderName.XAI
    assert schema["discriminator_mapping"][slug] == ProviderName.XAI


def test_the_model_blocks_accept_an_xai_credential():
    credentials = TypeAdapter(llm.AICredentials).validate_python(
        {"provider": "xai", "id": USER_CREDENTIALS.id, "type": "api_key"}
    )

    assert credentials.provider == ProviderName.XAI


def test_openrouter_grok_models_stay_on_openrouter():
    assert llm.LLMModel("x-ai/grok-4.7").metadata.provider == "open_router"


@pytest.mark.parametrize(
    "spelling", ["x-ai/grok-4.3", "xai/grok-4.3", "openrouter/grok-4.7"]
)
def test_a_prefixed_spelling_never_picks_a_direct_model(spelling):
    with pytest.raises(ValueError):
        llm.LLMModel(spelling)


@pytest.mark.parametrize("slug", DIRECT_MODELS)
def test_prompts_stop_well_below_xais_long_prompt_price(slug):
    assert llm.LLMModel(slug).max_input_tokens == 180_000


@pytest.mark.parametrize("slug", DIRECT_MODELS)
def test_blocks_show_a_call_on_the_users_own_key_as_free(slug):
    amounts = {
        cost.cost_amount
        for costs in BLOCK_COSTS.values()
        for cost in costs
        if cost.cost_filter.get("model") == llm.LLMModel(slug)
    }

    assert amounts == {0}


def test_the_platform_has_no_xai_key_to_give_free_calls_on():
    """Direct Grok models cost no credits, so they must never run on our key."""
    assert ProviderName.XAI not in {c.provider for c in DEFAULT_CREDENTIALS}


async def test_the_call_goes_to_xai_with_the_users_key(mocker):
    response = MagicMock()
    response.choices = [MagicMock(finish_reason="stop")]
    response.choices[0].message.content = "hi"
    response.choices[0].message.tool_calls = None
    response.usage.prompt_tokens = 3
    response.usage.completion_tokens = 1
    response.usage.prompt_tokens_details = None
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=response)
    openai_client = mocker.patch.object(
        providers.openai, "AsyncOpenAI", return_value=client
    )

    result = await llm.llm_call(
        credentials=USER_CREDENTIALS,
        llm_model=llm.LLMModel("grok-4.7"),
        prompt=[{"role": "user", "content": "hello"}],
        max_tokens=100,
        on_abandoned=None,
    )

    assert result.response == "hi"
    assert openai_client.call_args.kwargs["base_url"] == "https://api.grok.com/v1"
    assert openai_client.call_args.kwargs["api_key"] == "xai-test-key"
    assert client.chat.completions.create.call_args.kwargs["model"] == "grok-4.7"
