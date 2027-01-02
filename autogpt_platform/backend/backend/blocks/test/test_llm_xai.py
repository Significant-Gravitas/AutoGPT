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
from backend.util.llm.providers import NO_REASONING_MAX_TOKENS, small_call_xai_reasoning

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
def test_no_block_prices_or_calls_free_a_call_on_the_users_own_key(slug):
    """No credits, but not free: xAI counts the tokens against the user."""
    priced = [
        cost
        for costs in BLOCK_COSTS.values()
        for cost in costs
        if cost.cost_filter.get("model") == llm.LLMModel(slug)
    ]

    assert priced == []


def test_the_platform_has_no_xai_key_to_run_uncharged_calls_on():
    """Direct Grok models cost no credits, so they must never run on our key."""
    assert ProviderName.XAI not in {c.provider for c in DEFAULT_CREDENTIALS}


@pytest.fixture
def xai_client(mocker):
    response = MagicMock()
    response.choices = [MagicMock(finish_reason="stop")]
    response.choices[0].message.content = "hi"
    response.choices[0].message.tool_calls = None
    response.usage.prompt_tokens = 3
    response.usage.completion_tokens = 1
    response.usage.prompt_tokens_details = None
    client = MagicMock()
    client.chat.completions.create = AsyncMock(return_value=response)
    client.opened_with = mocker.patch.object(
        providers.openai, "AsyncOpenAI", return_value=client
    )
    return client


async def _ask(slug: str, max_tokens: int):
    return await llm.llm_call(
        credentials=USER_CREDENTIALS,
        llm_model=llm.LLMModel(slug),
        prompt=[{"role": "user", "content": "hello"}],
        max_tokens=max_tokens,
        on_abandoned=None,
    )


async def test_the_call_goes_to_xai_with_the_users_key(xai_client):
    result = await _ask("grok-4.7", 100)

    assert result.response == "hi"
    opened = xai_client.opened_with.call_args.kwargs
    assert opened["base_url"] == "https://api.grok.com/v1"
    assert opened["api_key"] == "xai-test-key"
    assert xai_client.chat.completions.create.call_args.kwargs["model"] == "grok-4.7"


async def test_v0_still_goes_to_its_own_url_from_the_shared_table(xai_client):
    await llm.llm_call(
        credentials=USER_CREDENTIALS.model_copy(update={"provider": "v0"}),
        llm_model=llm.LLMModel("v0-1.5-md"),
        prompt=[{"role": "user", "content": "hello"}],
        max_tokens=16,
        on_abandoned=None,
    )

    assert xai_client.opened_with.call_args.kwargs["base_url"] == (
        "https://api.v0.dev/v1"
    )
    assert "extra_body" not in xai_client.chat.completions.create.call_args.kwargs


@pytest.mark.parametrize("slug, effort", [("grok-4.7", "low"), ("grok-4.3", "none")])
async def test_a_short_call_reasons_as_little_as_the_model_allows(
    xai_client, slug, effort
):
    await _ask(slug, 16)

    sent = xai_client.chat.completions.create.call_args.kwargs
    assert sent["extra_body"] == {"reasoning_effort": effort}
    assert sent["max_tokens"] == 16


@pytest.mark.parametrize("slug, effort", [("grok-4.7", "low"), ("grok-4.3", "none")])
async def test_a_call_at_the_cut_off_reasons_as_little_as_the_model_allows(
    xai_client, slug, effort
):
    await _ask(slug, NO_REASONING_MAX_TOKENS)

    sent = xai_client.chat.completions.create.call_args.kwargs
    assert sent["extra_body"] == {"reasoning_effort": effort}
    assert sent["max_tokens"] == NO_REASONING_MAX_TOKENS


@pytest.mark.parametrize("slug", DIRECT_MODELS)
async def test_a_call_one_token_past_the_cut_off_keeps_the_models_own_reasoning(
    xai_client, slug
):
    await _ask(slug, NO_REASONING_MAX_TOKENS + 1)

    sent = xai_client.chat.completions.create.call_args.kwargs
    assert "extra_body" not in sent
    assert sent["max_tokens"] == NO_REASONING_MAX_TOKENS + 1


@pytest.mark.parametrize("slug", DIRECT_MODELS)
async def test_a_long_call_keeps_the_models_own_reasoning(xai_client, slug):
    await _ask(slug, 4000)

    assert "extra_body" not in xai_client.chat.completions.create.call_args.kwargs


@pytest.mark.parametrize(
    ("model", "max_tokens", "expected"),
    [
        ("grok-4.7", 16, ("low", 16)),
        ("grok-4.3", 16, ("none", 16)),
        ("grok-4.7", NO_REASONING_MAX_TOKENS, ("low", NO_REASONING_MAX_TOKENS)),
        ("grok-4.3", NO_REASONING_MAX_TOKENS, ("none", NO_REASONING_MAX_TOKENS)),
        (
            "grok-4.7",
            NO_REASONING_MAX_TOKENS + 1,
            (None, NO_REASONING_MAX_TOKENS + 1),
        ),
        (
            "grok-4.3",
            NO_REASONING_MAX_TOKENS + 1,
            (None, NO_REASONING_MAX_TOKENS + 1),
        ),
        ("grok-4.7", 4000, (None, 4000)),
        # A model xAI does not list, or another provider's model on the shared
        # plain OpenAI-compatible branch, goes as it is.
        ("grok-unknown", 16, (None, 16)),
        ("v0-1.5-md", 16, (None, 16)),
    ],
)
def test_the_xai_small_call_reasoning_helper(model, max_tokens, expected):
    assert small_call_xai_reasoning(model, max_tokens) == expected
