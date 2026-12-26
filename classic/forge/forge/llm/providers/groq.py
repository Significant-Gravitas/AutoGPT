from __future__ import annotations

import enum
import logging
from typing import Any, Optional

import tiktoken
from pydantic import SecretStr

from forge.models.config import UserConfigurable

from ._openai_base import BaseOpenAIChatProvider
from .schema import (
    ChatModelInfo,
    ModelProviderBudget,
    ModelProviderConfiguration,
    ModelProviderCredentials,
    ModelProviderName,
    ModelProviderSettings,
    ModelTokenizer,
)

logger = logging.getLogger(__name__)


class GroqModelName(str, enum.Enum):
    GPT_OSS_120B = "openai/gpt-oss-120b"
    GPT_OSS_20B = "openai/gpt-oss-20b"

    @classmethod
    def _missing_(cls, value: object) -> Optional[GroqModelName]:
        """Keep configurations and agents working that use a retired model."""
        if replacement := RETIRED_MODELS.get(str(value)):
            logger.warning(
                f"{value} is no longer supported. Using {replacement.value} instead."
            )
        return replacement


RETIRED_MODELS = {
    "mixtral-8x7b-32768": GroqModelName.GPT_OSS_120B,
    "gemma-7b-it": GroqModelName.GPT_OSS_20B,
}
"""Models that Groq has shut down, and what to use instead"""

GROQ_CHAT_MODELS = {
    info.name: info
    for info in [
        ChatModelInfo(
            name=GroqModelName.GPT_OSS_120B,
            provider_name=ModelProviderName.GROQ,
            prompt_token_cost=0.33 / 1e6,
            completion_token_cost=0.71 / 1e6,
            max_tokens=131_072,
            has_function_call_api=True,
        ),
        ChatModelInfo(
            name=GroqModelName.GPT_OSS_20B,
            provider_name=ModelProviderName.GROQ,
            prompt_token_cost=0.17 / 1e6,
            completion_token_cost=0.36 / 1e6,
            max_tokens=131_072,
            has_function_call_api=True,
        ),
    ]
}


class GroqCredentials(ModelProviderCredentials):
    """Credentials for Groq."""

    api_key: SecretStr = UserConfigurable(from_env="GROQ_API_KEY")  # type: ignore
    api_base: Optional[SecretStr] = UserConfigurable(
        default=None, from_env="GROQ_API_BASE_URL"
    )

    def get_api_access_kwargs(self) -> dict[str, str]:
        return {
            k: v.get_secret_value()
            for k, v in {
                "api_key": self.api_key,
                "base_url": self.api_base,
            }.items()
            if v is not None
        }


class GroqSettings(ModelProviderSettings):
    credentials: Optional[GroqCredentials]  # type: ignore
    budget: ModelProviderBudget  # type: ignore


class GroqProvider(BaseOpenAIChatProvider[GroqModelName, GroqSettings]):
    CHAT_MODELS = GROQ_CHAT_MODELS
    MODELS = CHAT_MODELS

    default_settings = GroqSettings(
        name="groq_provider",
        description="Provides access to Groq's API.",
        configuration=ModelProviderConfiguration(),
        credentials=None,
        budget=ModelProviderBudget(),
    )

    _settings: GroqSettings
    _configuration: ModelProviderConfiguration
    _credentials: GroqCredentials
    _budget: ModelProviderBudget

    def __init__(
        self,
        settings: Optional[GroqSettings] = None,
        logger: Optional[logging.Logger] = None,
    ):
        super(GroqProvider, self).__init__(settings=settings, logger=logger)

        from groq import AsyncGroq

        self._client = AsyncGroq(
            **self._credentials.get_api_access_kwargs()  # type: ignore
        )

    def get_tokenizer(self, model_name: GroqModelName) -> ModelTokenizer[Any]:
        # The models that Groq offers were made by OpenAI
        return tiktoken.get_encoding("o200k_base")
