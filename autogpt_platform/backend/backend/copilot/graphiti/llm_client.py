from typing import TYPE_CHECKING, Any

from graphiti_core.llm_client import OpenAIClient
from graphiti_core.llm_client.config import ModelSize
from graphiti_core.prompts.models import Message
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

from .extraction_prompts import prepare_extraction_messages
from .models import bare_model, is_luna_model, is_reasoning_model

if TYPE_CHECKING:
    # Not imported at runtime: ``usage`` loads the billing stack and so the
    # Prisma client, which the scripted-model test harness imports this
    # module without.
    from .usage import MemoryUsageSink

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

    def __init__(self, code: str | None):
        super().__init__("the provider failed to answer")
        self.code = code


class GraphitiOpenAIClient(OpenAIClient):
    """Preserve non-reasoning extraction on Luna with graphiti-core 0.30.2,
    and send any other model a request it takes: graphiti-core knows only
    the gpt-5, o1 and o3 families as reasoning models, so it would send a
    gpt-6 model ``temperature``, and its ``"auto"`` effort as is."""

    # Set by a subclass to route every call onto that OpenAI service tier.
    SERVICE_TIER: str | None = None
    usage_sink: "MemoryUsageSink | None" = None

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

    def _meter(self, response: Any, model: str) -> None:
        """Charge a billed attempt even when graphiti later rejects the body."""
        sink = self.usage_sink
        if sink is None:
            return
        from .usage import usage_from_response

        prompt, completion, cached, reported, tier = usage_from_response(response)
        discount = 0.5 if (tier or self.SERVICE_TIER) == "flex" else 0.0
        sink.report(
            "extraction",
            model=model,
            base_url=getattr(self.config, "base_url", None),
            input_tokens=prompt,
            output_tokens=completion,
            cache_read_tokens=cached,
            discount=discount,
            reported_cost=reported,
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
        response = await self._create_structured_completion(
            model=self._get_model_for_size(ModelSize.medium),
            messages=[{"role": "user", "content": "Health check: set ok to true."}],
            temperature=self.temperature,
            max_tokens=_SMALLEST_ANSWER_TOKENS,
            response_model=_Ready,
            reasoning=self.reasoning,
            verbosity=self.verbosity,
        )
        if response.error is not None or response.status in ("failed", "cancelled"):
            raise FailedAnswer(response.error.code if response.error else None)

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
            return await self._parse_and_meter(request, model)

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
        return await self._parse_and_meter(kwargs, model)

    async def _parse_and_meter(self, request: dict[str, Any], model: str):
        """Meter the provider response before schema parsing can reject it."""
        from openai.lib._parsing._responses import (
            parse_response,
            type_to_text_format_param,
        )

        create_request = dict(request)
        text_format = create_request.pop("text_format")
        text = dict(create_request.get("text") or {})
        text["format"] = type_to_text_format_param(text_format)
        create_request["text"] = text
        raw = await self.client.responses.create(**create_request)
        self._meter(raw, model)
        return parse_response(
            input_tools=[],
            text_format=text_format,
            response=raw,
        )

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
            response = await self.client.chat.completions.create(**request)
            self._meter(response, model)
            return response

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
        response = await self.client.chat.completions.create(**kwargs)
        self._meter(response, model)
        return response
