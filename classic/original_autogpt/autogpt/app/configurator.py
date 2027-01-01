"""Configurator module."""

from __future__ import annotations

import logging
from typing import Container, Literal, Optional

import click
from autogpt.app.config import GPT_3_MODEL, GPT_4_MODEL, AppConfig

from forge.llm.providers import CHAT_MODELS, ModelName, MultiProvider
from forge.llm.providers.openai import OpenAIModelName

logger = logging.getLogger(__name__)


async def apply_overrides_to_config(
    config: AppConfig,
    continuous: bool = False,
    continuous_limit: Optional[int] = None,
    skip_reprompt: bool = False,
    skip_news: bool = False,
) -> None:
    """Updates the config object with the given arguments.

    Args:
        config (Config): The config object to update.
        continuous (bool): Whether to run in continuous mode.
        continuous_limit (int): The number of times to run in continuous mode.
        skip_reprompt (bool): Whether to skip the re-prompting messages on start.
        speak (bool): Whether to enable speak mode.
        debug (bool): Whether to enable debug mode.
        log_level (int): The global log level for the application.
        log_format (str): The format for the log(s).
        log_file_format (str): Override the format for the log file.
        skips_news (bool): Whether to suppress the output of latest news on startup.
    """
    config.continuous_mode = False

    if continuous:
        logger.warning(
            "Continuous mode is not recommended. It is potentially dangerous and may"
            " cause your AI to run forever or carry out actions you would not usually"
            " authorise. Use at your own risk.",
        )
        config.continuous_mode = True

        if continuous_limit:
            config.continuous_limit = continuous_limit

    # Check if continuous limit is used without continuous mode
    if continuous_limit and not continuous:
        raise click.UsageError("--continuous-limit can only be used with --continuous")

    # Check availability of configured LLMs; fallback to other LLM if unavailable
    config.fast_llm, config.smart_llm = await check_models(
        (config.fast_llm, "fast_llm"), (config.smart_llm, "smart_llm")
    )

    if skip_reprompt:
        config.skip_reprompt = True

    if skip_news:
        config.skip_news = True


async def check_models(
    *models: tuple[ModelName, Literal["smart_llm", "fast_llm"]]
) -> tuple[ModelName, ...]:
    """Check if models are available for use. Replace the ones that aren't."""
    multi_provider = MultiProvider()
    available = {info.name for info in await multi_provider.get_available_chat_models()}

    checked_models: list[ModelName] = []
    for model, model_type in models:
        if model not in available:
            replacement = _get_replacement(model, available)
            logger.warning(
                f"{model} is not available. "
                f"Setting {model_type} to {replacement.value}."
            )
            model = replacement
        checked_models.append(model)

    return tuple(checked_models)


def _get_replacement(model: ModelName, available: Container[ModelName]) -> ModelName:
    """Get the best of the current OpenAI models that costs no more than this model."""
    old = CHAT_MODELS.get(model)
    for replacement in (GPT_4_MODEL, OpenAIModelName.GPT6_1_TERRA):
        new = CHAT_MODELS[replacement]
        if (
            old  # Not every name is that of a chat model
            and replacement in available
            and new.prompt_token_cost <= old.prompt_token_cost
            and new.completion_token_cost <= old.completion_token_cost
        ):
            return replacement
    return GPT_3_MODEL
