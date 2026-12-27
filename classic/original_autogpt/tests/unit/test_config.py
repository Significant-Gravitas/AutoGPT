"""
Test cases for the config class, which handles the configuration settings
for the AI and ensures it behaves as a singleton.
"""

import asyncio
import os
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from autogpt.app.config import (
    GPT_3_MODEL,
    GPT_4_MODEL,
    AppConfig,
    ConfigBuilder,
    assert_config_has_required_llm_api_keys,
)
from autogpt.app.configurator import apply_overrides_to_config
from autogpt.app.settings.validators import validate_model_name
from openai.pagination import AsyncPage
from openai.types import Model
from pydantic import SecretStr

from forge.llm.providers import CHAT_MODELS, ModelName, MultiProvider
from forge.llm.providers.anthropic import AnthropicModelName
from forge.llm.providers.groq import GroqModelName
from forge.llm.providers.llamafile import LlamafileModelName
from forge.llm.providers.openai import OpenAIModelName


def test_initial_values(config: AppConfig) -> None:
    """
    Test if the initial values of the config class attributes are set correctly.
    """
    assert config.continuous_mode is True  # Default is now True
    assert config.tts_config.speak_mode is False
    # LLM defaults may vary based on environment config
    assert config.fast_llm is not None
    assert config.smart_llm is not None


@pytest.mark.asyncio
@mock.patch("openai.resources.models.AsyncModels.list")
async def test_fallback_to_gpt3_if_gpt4_not_available(
    mock_list_models: Any, config: AppConfig
) -> None:
    """
    Test if models update to GPT_3_MODEL if GPT_4_MODEL is not available.
    """
    config.fast_llm = GPT_4_MODEL
    config.smart_llm = GPT_4_MODEL

    mock_list_models.return_value = asyncio.Future()
    mock_list_models.return_value.set_result(
        AsyncPage(
            data=[Model(id=GPT_3_MODEL, created=0, object="model", owned_by="AutoGPT")],
            object="Models",  # no idea what this should be, but irrelevant
        )
    )

    await apply_overrides_to_config(config=config)

    assert config.fast_llm == GPT_3_MODEL
    assert config.smart_llm == GPT_3_MODEL


@pytest.mark.parametrize(
    "model, replacement",
    [
        (OpenAIModelName.GPT4_TURBO, OpenAIModelName.GPT6_2_SOL),
        (OpenAIModelName.O3, OpenAIModelName.GPT6_1_TERRA),
        (OpenAIModelName.GPT3_ROLLING, OpenAIModelName.GPT6_LUNA),
        (LlamafileModelName.MISTRAL_7B_INSTRUCT, OpenAIModelName.GPT6_LUNA),
        (OpenAIModelName.EMBEDDING_v3_S, OpenAIModelName.GPT6_LUNA),
    ],
)
async def test_a_model_that_is_gone_is_replaced_by_one_that_costs_no_more(
    config: AppConfig,
    monkeypatch: pytest.MonkeyPatch,
    model: ModelName,
    replacement: OpenAIModelName,
    caplog: pytest.LogCaptureFixture,
) -> None:
    current = [info for name, info in CHAT_MODELS.items() if name.startswith("gpt-6")]
    monkeypatch.setattr(
        MultiProvider, "get_available_chat_models", mock.AsyncMock(return_value=current)
    )
    config.smart_llm = model

    await apply_overrides_to_config(config)

    assert config.smart_llm == replacement
    assert f"Setting smart_llm to {replacement.value}." in caplog.text


GPT = (GPT_4_MODEL, GPT_3_MODEL)
CLAUDE = (AnthropicModelName.CLAUDE_SONNET, AnthropicModelName.CLAUDE_HAIKU)
GROQ = (GroqModelName.GPT_OSS_120B, GroqModelName.GPT_OSS_20B)


@pytest.mark.parametrize(
    "env, models",
    [
        ({}, GPT),
        ({"OPENAI_API_KEY": "x", "ANTHROPIC_API_KEY": "x", "GROQ_API_KEY": "x"}, GPT),
        ({"ANTHROPIC_API_KEY": "x", "GROQ_API_KEY": "x"}, CLAUDE),
        ({"ANTHROPIC_AUTH_TOKEN": "x"}, CLAUDE),
        ({"GROQ_API_KEY": "x"}, GROQ),
        (
            {"ANTHROPIC_API_KEY": "x", "SMART_LLM": "claude-opus-5-6"},
            (AnthropicModelName.CLAUDE_OPUS, AnthropicModelName.CLAUDE_HAIKU),
        ),
    ],
)
def test_the_default_models_depend_on_the_api_keys(
    env: dict[str, str],
    models: tuple[str, str],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    for name in ("OPENAI", "ANTHROPIC", "GROQ"):
        monkeypatch.delenv(f"{name}_API_KEY", raising=False)
    for name in ("ANTHROPIC_AUTH_TOKEN", "SMART_LLM", "FAST_LLM"):
        monkeypatch.delenv(name, raising=False)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    config = ConfigBuilder.build_config_from_env(workspace=tmp_path)

    assert (config.smart_llm, config.fast_llm) == models


@pytest.mark.asyncio
async def test_claude_needs_only_an_auth_token(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    """CI has no Anthropic API key, only a short-lived ANTHROPIC_AUTH_TOKEN."""
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "sk-ant-oat01-test")
    config.smart_llm = config.fast_llm = AnthropicModelName.CLAUDE_SONNET

    with mock.patch("autogpt.app.config.logger") as logger:
        await assert_config_has_required_llm_api_keys(config)

    logger.warning.assert_not_called()
    logger.error.assert_not_called()


@pytest.mark.asyncio
async def test_claude_without_a_credential_says_what_to_set(
    config: AppConfig, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An empty variable counts as unset, as when a CI job got no token.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "")
    config.smart_llm = config.fast_llm = AnthropicModelName.CLAUDE_SONNET

    with mock.patch("autogpt.app.config.logger") as logger:
        with pytest.raises(ValueError, match="Anthropic is unavailable"):
            await assert_config_has_required_llm_api_keys(config)

    logger.error.assert_called_once_with(
        "Set your Anthropic API key in .env or as an environment variable"
    )


def test_missing_azure_config(config: AppConfig) -> None:
    assert config.openai_credentials is not None

    config_file = config.app_data_dir / "azure_config.yaml"
    with pytest.raises(FileNotFoundError):
        config.openai_credentials.load_azure_config(config_file)

    config_file.write_text("")
    with pytest.raises(ValueError):
        config.openai_credentials.load_azure_config(config_file)

    assert config.openai_credentials.api_type != SecretStr("azure")
    assert config.openai_credentials.api_version is None
    assert config.openai_credentials.azure_model_to_deploy_id_map is None


@pytest.fixture
def config_with_azure(config: AppConfig):
    config_file = config.app_data_dir / "azure_config.yaml"
    config_file.write_text(f"""
azure_api_type: azure
azure_api_version: 2023-06-01-preview
azure_endpoint: https://dummy.openai.azure.com
azure_model_map:
    {config.fast_llm}: FAST-LLM_ID
    {config.smart_llm}: SMART-LLM_ID
    {config.embedding_model}: embedding-deployment-id-for-azure
""")
    os.environ["USE_AZURE"] = "True"
    os.environ["AZURE_CONFIG_FILE"] = str(config_file)
    config_with_azure = ConfigBuilder.build_config_from_env(workspace=config.workspace)
    yield config_with_azure
    del os.environ["USE_AZURE"]
    del os.environ["AZURE_CONFIG_FILE"]


def test_azure_config(config_with_azure: AppConfig) -> None:
    assert (credentials := config_with_azure.openai_credentials) is not None
    assert credentials.api_type == SecretStr("azure")
    assert credentials.api_version == SecretStr("2023-06-01-preview")
    assert credentials.azure_endpoint == SecretStr("https://dummy.openai.azure.com")
    assert credentials.azure_model_to_deploy_id_map == {
        config_with_azure.fast_llm: "FAST-LLM_ID",
        config_with_azure.smart_llm: "SMART-LLM_ID",
        config_with_azure.embedding_model: "embedding-deployment-id-for-azure",
    }

    fast_llm = config_with_azure.fast_llm
    smart_llm = config_with_azure.smart_llm
    assert (
        credentials.get_model_access_kwargs(config_with_azure.fast_llm)["model"]
        == "FAST-LLM_ID"
    )
    assert (
        credentials.get_model_access_kwargs(config_with_azure.smart_llm)["model"]
        == "SMART-LLM_ID"
    )

    # Emulate --gpt4only
    config_with_azure.fast_llm = smart_llm
    assert (
        credentials.get_model_access_kwargs(config_with_azure.fast_llm)["model"]
        == "SMART-LLM_ID"
    )
    assert (
        credentials.get_model_access_kwargs(config_with_azure.smart_llm)["model"]
        == "SMART-LLM_ID"
    )

    # Emulate --gpt3only
    config_with_azure.fast_llm = config_with_azure.smart_llm = fast_llm
    assert (
        credentials.get_model_access_kwargs(config_with_azure.fast_llm)["model"]
        == "FAST-LLM_ID"
    )
    assert (
        credentials.get_model_access_kwargs(config_with_azure.smart_llm)["model"]
        == "FAST-LLM_ID"
    )


@pytest.mark.parametrize("model", CHAT_MODELS)
def test_settings_recognize_every_model(model: str) -> None:
    assert validate_model_name(model) == (True, "")


@pytest.mark.parametrize(
    "model, warning",
    [
        ("gpt-4-typo", "'gpt-4-typo' is not a recognized model name"),
        (
            "text-embedding-3-small",
            "'text-embedding-3-small' is not a recognized model name",
        ),
        ("gemma-7b-it", "'gemma-7b-it' is replaced by 'openai/gpt-oss-20b'"),
    ],
)
def test_settings_warn_about_unknown_and_retired_models(
    model: str, warning: str
) -> None:
    assert validate_model_name(model) == (True, f"Note: {warning}")
