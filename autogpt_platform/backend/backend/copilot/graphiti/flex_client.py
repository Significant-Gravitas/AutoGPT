"""Graphiti LLM client that runs on OpenAI's flex tier.

Extends AutoGPT's ``GraphitiOpenAIClient`` compatibility adapter to inject
``service_tier="flex"`` on every underlying LLM call. Used by the
nightly community-rebuild path: ~50% discount, best-effort latency
(worst-case ~15min queue) — acceptable for scheduled non-interactive
work, not for live chat ingest.

``service_tier`` rides through ``extra_body`` so the same client works
against both backends:

- **OpenAI native** picks the param off the request body and routes
  the call onto the flex queue.
- **OpenRouter** forwards ``extra_body`` keys to the upstream model,
  reaching the same flex tier for OpenAI/Google-backed models and
  silently ignoring it for providers without a flex equivalent.

We intentionally do NOT pass ``service_tier`` as a top-level SDK
kwarg — the openai-python SDK doesn't expose it as a typed kwarg on
every release, so ``extra_body`` is the forward-compatible path
(mirrors what ``backend.util.llm.providers._call_openai_responses``
does).
"""

from typing import Any

from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from backend.util.llm.providers import OPENAI_LEAST_REASONING_EFFORT

from .llm_client import GraphitiOpenAIClient
from .models import is_luna_model, is_reasoning_model


class FlexOpenAIClient(GraphitiOpenAIClient):
    """Add flex-tier routing to ``GraphitiOpenAIClient``.

    Luna requests delegate to the parent adapter; other models retain the
    upstream request shape with ``service_tier`` injected here.
    """

    SERVICE_TIER = "flex"

    @classmethod
    def _effort(cls, model: str, reasoning: str | None) -> str | None:
        """The effort sent for *reasoning*. graphiti-core's default,
        ``"auto"``, is a sentinel the API refuses: it becomes the model's
        least effort when we know it, else graphiti-core's own pick."""
        if reasoning == "auto":
            least = OPENAI_LEAST_REASONING_EFFORT.get(model.removeprefix("openai/"))
            if least is not None:
                return least
        return cls._resolve_reasoning_effort(model, reasoning)

    async def _create_structured_completion(
        self,
        model: str,
        messages: list[ChatCompletionMessageParam],
        temperature: float | None,
        max_tokens: int,
        response_model: type[BaseModel],
        reasoning: str | None = None,
        verbosity: str | None = None,
    ):
        if is_luna_model(model):
            return await super()._create_structured_completion(
                model,
                messages,
                temperature,
                max_tokens,
                response_model,
                reasoning,
                verbosity,
            )
        reasoning_model = is_reasoning_model(model)

        request_kwargs: dict[str, Any] = {
            "model": model,
            "input": messages,
            "max_output_tokens": max_tokens,
            "text_format": response_model,
            "extra_body": {"service_tier": self.SERVICE_TIER},
        }

        temperature_value = temperature if not reasoning_model else None
        if temperature_value is not None:
            request_kwargs["temperature"] = temperature_value

        effort = self._effort(model, reasoning)
        if reasoning_model and effort:
            request_kwargs["reasoning"] = {"effort": effort}

        if reasoning_model and verbosity is not None:
            request_kwargs["text"] = {"verbosity": verbosity}

        return await self.client.responses.parse(**request_kwargs)

    async def _create_completion(
        self,
        model: str,
        messages: list[ChatCompletionMessageParam],
        temperature: float | None,
        max_tokens: int,
        response_model: type[BaseModel] | None = None,
        reasoning: str | None = None,
        verbosity: str | None = None,
    ):
        if is_luna_model(model):
            return await super()._create_completion(
                model,
                messages,
                temperature,
                max_tokens,
                response_model,
                reasoning,
                verbosity,
            )
        reasoning_model = is_reasoning_model(model)

        return await self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature if not reasoning_model else None,
            max_tokens=max_tokens,
            response_format={"type": "json_object"},
            extra_body={"service_tier": self.SERVICE_TIER},
        )
