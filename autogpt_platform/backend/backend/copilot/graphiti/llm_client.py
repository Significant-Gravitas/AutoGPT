from typing import Any

import openai
from graphiti_core.llm_client import OpenAIClient
from graphiti_core.llm_client.anthropic_client import AnthropicClient
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.prompts.models import Message
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from .extraction_prompts import prepare_extraction_messages
from .models import bare_model, is_luna_model, is_reasoning_model

# The fewest output tokens the Responses API takes.
_SMALLEST_ANSWER_TOKENS = 16


class _Ready(BaseModel):
    ok: bool

    @classmethod
    def model_validate_json(cls, json_data: Any, **_kwargs: Any) -> "_Ready":
        """Takes any text. The SDK parses the answer before handing over the
        response, and one cut short would raise and hide its status."""
        return cls.model_construct()


class FailedAnswer(Exception):
    """The provider took the request (HTTP 200) and then failed to answer it."""

    def __init__(self, code: object):
        super().__init__("the provider failed to answer")
        self.code = code


async def ask_smallest_anthropic(llm: AnthropicClient) -> None:
    """``GraphitiOpenAIClient.ask_smallest`` for Claude: extraction's forced
    tool call, cut off at a few tokens. Raises what the refusal raises."""
    tools, tool_choice = llm._create_tool(_Ready)
    await llm.client.messages.create(
        model=llm.model,
        max_tokens=_SMALLEST_ANSWER_TOKENS,
        temperature=llm.temperature,
        system="Health check.",
        messages=[{"role": "user", "content": "Set ok to true."}],
        tools=tools,
        tool_choice=tool_choice,
    )


class GraphitiOpenAIClient(OpenAIClient):
    """Preserve non-reasoning extraction on Luna with graphiti-core 0.30.2,
    and send any other model a request it takes: graphiti-core knows only
    the gpt-5, o1 and o3 families as reasoning models, so it would send a
    gpt-6 model ``temperature``, and its ``"auto"`` effort as is."""

    # Set by a subclass to route every call onto that OpenAI service tier.
    SERVICE_TIER: str | None = None

    @classmethod
    def _effort(cls, model: str, reasoning: str | None) -> str | None:
        """The effort sent for *reasoning*. graphiti-core's default,
        ``"auto"``, is a sentinel the API refuses: it becomes the model's
        least effort when we know it, else graphiti-core's own pick."""
        if reasoning == "auto":
            # Imported here: the providers module loads the database client,
            # which the scripted-model test harness imports this one without.
            from backend.util.llm.providers import OPENAI_LEAST_REASONING_EFFORT

            least = OPENAI_LEAST_REASONING_EFFORT.get(bare_model(model))
            if least is not None:
                return least
        return cls._resolve_reasoning_effort(model, reasoning)

    def _service_tier(self) -> dict[str, Any]:
        return (
            {"extra_body": {"service_tier": self.SERVICE_TIER}}
            if self.SERVICE_TIER
            else {}
        )

    async def generate_response(
        self,
        messages: list[Message],
        response_model: type[BaseModel] | None = None,
        max_tokens: int | None = None,
        model_size: ModelSize = ModelSize.medium,
        group_id: str | None = None,
        prompt_name: str | None = None,
        *,
        attribute_extraction: bool = False,
    ) -> dict[str, Any]:
        """Apply Luna's extraction policy while bypassing attribute extraction."""
        if (
            is_luna_model(self._get_model_for_size(model_size))
            and not attribute_extraction
        ):
            messages = prepare_extraction_messages(
                messages, response_model, prompt_name
            )
        return await super().generate_response(
            messages,
            response_model,
            max_tokens,
            model_size,
            group_id,
            prompt_name,
            attribute_extraction=attribute_extraction,
        )

    async def ask_smallest(self) -> None:
        """Send the request extraction sends, with one field to answer, to see
        that the provider takes and answers it. An answer cut short at the token
        limit counts. Raises what the provider's refusal raises, or
        ``FailedAnswer``."""
        try:
            return await self._ask_smallest(_SMALLEST_ANSWER_TOKENS)
        except openai.BadRequestError:
            # Some providers answer 400 when an answer reaches so low a limit.
            # Only a 400 at extraction's own limit is one extraction gets too.
            pass
        await self._ask_smallest(self.max_tokens)

    async def _ask_smallest(self, max_tokens: int) -> None:
        response = await self._create_structured_completion(
            model=self._get_model_for_size(ModelSize.medium),
            messages=[{"role": "user", "content": "Health check: set ok to true."}],
            temperature=self.temperature,
            max_tokens=max_tokens,
            response_model=_Ready,
            reasoning=self.reasoning,
            verbosity=self.verbosity,
        )
        if response.error is not None or response.status in ("failed", "cancelled"):
            raise FailedAnswer(response.error.code if response.error else None)
        cut_short = response.incomplete_details
        if cut_short is not None and cut_short.reason == "content_filter":
            raise FailedAnswer("content_filter")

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
        if not is_luna_model(model):
            reasoning_model = is_reasoning_model(model)
            request: dict[str, Any] = {
                "model": model,
                "input": messages,
                "max_output_tokens": max_tokens,
                "text_format": response_model,
                **self._service_tier(),
            }
            if temperature is not None and not reasoning_model:
                request["temperature"] = temperature
            effort = self._effort(model, reasoning)
            if reasoning_model and effort:
                request["reasoning"] = {"effort": effort}
            if reasoning_model and verbosity is not None:
                request["text"] = {"verbosity": verbosity}
            return await self.client.responses.parse(**request)

        kwargs: dict[str, Any] = {
            "model": model,
            "input": messages,
            "max_output_tokens": max_tokens,
            "text_format": response_model,
            "reasoning": {"effort": "none"},
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        kwargs.update(self._service_tier())
        return await self.client.responses.parse(**kwargs)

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
        if not is_luna_model(model):
            request = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
                **self._service_tier(),
            }
            if temperature is not None and not is_reasoning_model(model):
                request["temperature"] = temperature
            return await self.client.chat.completions.create(**request)

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_completion_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "reasoning_effort": "none",
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        kwargs.update(self._service_tier())
        return await self.client.chat.completions.create(**kwargs)
