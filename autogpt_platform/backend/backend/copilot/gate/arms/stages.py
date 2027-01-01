"""The tuned judges' two model calls: Jev, through TypeSafe like the gate's own
first stage, and Sonnet, through the gate's own model client. A failure is part
of what each returns; neither raises.
"""

import asyncio
import json
import logging
from typing import Any, TypeVar

from openai import APITimeoutError
from pydantic import BaseModel

from backend.blocks.typesafe._budget import prepare_state
from backend.blocks.typesafe._client import JevCallResult, call_jev
from backend.blocks.typesafe._images import IMAGE_TOKENS, JevImage
from backend.copilot.config import ChatConfig
from backend.util.llm.prompt_refusal import is_prompt_refused
from backend.util.llm.providers import call_provider_openai_compat_sync
from backend.util.settings import Settings

from .prompt import ArmCall, Prompt, render
from .rubric import JEV_QUESTIONS, JEV_RUBRIC, VOUCHED
from .table import Answer, answer_for, parse_answer, parse_reason
from .verdict import LlmFailure

logger = logging.getLogger(__name__)
config = ChatConfig()
_jev_key = Settings().secrets.typesafe_jev_api_key

# The offline runs' settings (``jev-v5-lite`` and ``s55-med-v5-lite``).
JEV_CONVERSATION_CHARS = 40_000
LLM_CONVERSATION_CHARS = 8_000
LLM_MAX_TOKENS = 12_000
LLM_EFFORT = "medium"
# Twice what the slowest answer has taken. Two tries have to fit a judge's deadline
# (``shadow_arms.ARMS``) with Jev's.
LLM_TIMEOUT_S = 13.0

_N = TypeVar("_N", int, float)


class FirstStage(BaseModel):
    answer: Answer
    p_tier: float | None = None
    p_auth: float | None = None
    # How likely the call's own text vouches for it.
    p_vouched: float | None = None
    # The Jev version that answered.
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class Usage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class SecondStage(BaseModel):
    """Sonnet's answer, or why there is none."""

    answer: Answer | None = None
    # Why, in its own words.
    reason: str = ""
    failure: LlmFailure | None = None
    usage: Usage = Usage()
    calls: int = 1


def jev_configured() -> bool:
    """Whether this deployment sends the gate's calls to TypeSafe: it has a key
    and the gate's own first stage is Jev. Otherwise Jev is never asked, which
    is not a Jev failure."""
    return bool(_jev_key) and config.gate_first_stage == "jev"


def jev_prompt(call: ArmCall) -> Prompt | None:
    """The prompt with as many of the newest conversation lines as Jev reads
    whole, oldest dropped first; None when it does not fit even without them.
    A cut state would be judged on its head, so one is never sent. Beside an
    image, the text leaves the image's tokens free."""
    reserve = IMAGE_TOKENS if call.image else 0
    whole = render(call, JEV_CONVERSATION_CHARS)
    if _fits_jev(whole, reserve):
        return whole
    if not _fits_jev(render(call, JEV_CONVERSATION_CHARS, newest=0), reserve):
        return None
    low, high = 0, whole.conversation_lines
    while low < high:
        middle = (low + high + 1) // 2
        if _fits_jev(render(call, JEV_CONVERSATION_CHARS, newest=middle), reserve):
            low = middle
        else:
            high = middle - 1
    return render(call, JEV_CONVERSATION_CHARS, newest=low)


def _fits_jev(prompt: Prompt, reserve: int) -> bool:
    state = _jev_state(prompt.text)
    return not prepare_state(state, JEV_QUESTIONS, reserve=reserve).truncated


def _jev_state(prompt: str) -> str:
    return JEV_RUBRIC + "\n\n" + prompt


async def jev(prompt: str, image: JevImage | None = None) -> FirstStage | None:
    """Jev's tier and authorization, with ``image`` beside the prompt where there is
    one; None on any failure."""
    if not _jev_key:
        return None
    try:
        result = await asyncio.wait_for(
            call_jev(
                _jev_key,
                _jev_state(prompt),
                JEV_QUESTIONS,
                model=config.gate_tuned_jev_model,
                timeout=config.gate_jev_timeout_s,
                image=image,
            ),
            timeout=config.gate_jev_timeout_s + 0.5,
        )
    except Exception:
        logger.warning("Tuned judge: Jev failed", exc_info=True)
        return None
    if not result.answers or result.truncated:
        return None
    tier = result.answers.get("tier") or {}
    auth = result.answers.get("auth") or {}
    answer = answer_for(tier.get("choice"), auth.get("choice"))
    if answer is None:
        return None
    return FirstStage(
        answer=answer,
        p_tier=_probability(tier, answer.tier),
        p_auth=_probability(auth, answer.auth),
        p_vouched=_likelihood((result.answers.get(VOUCHED) or {}).get("noul")),
        model=_served_model(result),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )


def _probability(answer: dict[str, Any], choice: str) -> float | None:
    """The probability Jev gave the choice it made, when it gave one."""
    return _likelihood((answer.get("probabilities") or {}).get(choice))


def _likelihood(value: Any) -> float | None:
    """A probability; None for any other number, so that it counts as not given."""
    number = _number(value)
    return number if number is not None and 0 <= number <= 1 else None


def _served_model(result: JevCallResult) -> str | None:
    """The concrete version TypeSafe answered with; ``result.model`` is only
    the one asked for, such as ``jev-latest``."""
    try:
        served = json.loads(result.response or "{}").get("model")
    except (ValueError, AttributeError):
        served = None
    return served if isinstance(served, str) and served else result.model


async def llm_retried(
    prompt: str, rubric: str, image: JevImage | None = None
) -> SecondStage:
    """Sonnet's answer, asked again once when the first try fails, with the
    usage of both tries. A refusal stands: asked again, it is the same."""
    first = await llm(prompt, rubric, image)
    if first.answer is not None or first.failure == "refusal":
        return first
    again = await llm(prompt, rubric, image)
    return again.model_copy(
        update={"usage": _added(first.usage, again.usage), "calls": 2}
    )


async def llm(prompt: str, rubric: str, image: JevImage | None = None) -> SecondStage:
    """Sonnet's tier and authorization on the whole rubric."""
    try:
        return _read(await ask_claude(rubric, prompt, image=image))
    except (TimeoutError, APITimeoutError):
        logger.warning("Tuned judge: the LLM timed out")
        return SecondStage(failure="timeout")
    except Exception as error:
        # OpenRouter sends a refusal so where the provider reports it as an error.
        if is_prompt_refused(error):
            return SecondStage(failure="refusal")
        logger.warning("Tuned judge: the LLM failed", exc_info=True)
        return SecondStage(failure="transport")


async def ask_claude(
    system: str,
    prompt: str,
    *,
    image: JevImage | None = None,
    model: str | None = None,
    effort: str = LLM_EFFORT,
    max_tokens: int = LLM_MAX_TOKENS,
    timeout_s: float = LLM_TIMEOUT_S,
) -> Any:
    """The reply of ``model``, by default the judge's Sonnet, through the gate's own
    model client, shown ``image`` after the prompt where there is one. Raises where
    there is no client."""
    # Deferred, and private: copilot.service imports the tool registry, whose
    # BaseTool imports the gate.
    from backend.copilot.service import _get_aux_client

    return await call_provider_openai_compat_sync(
        client=_get_aux_client(),
        model=aux_model(model or config.gate_tuned_llm_model),
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": _with_image(prompt, image)},
        ],
        max_tokens=max_tokens,
        extra_body=_extra_body(effort),
        timeout_seconds=timeout_s,
    )


def _with_image(prompt: str, image: JevImage | None) -> str | list[dict[str, Any]]:
    if image is None:
        return prompt
    url = f"data:{image.mime_type};base64,{image.data_base64}"
    return [
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": url}},
    ]


def _read(response: Any) -> SecondStage:
    """The answer in a reply, or why it has none that the table knows."""
    usage = usage_of(response)
    choice = response.choices[0] if response.choices else None
    # How OpenRouter and Anthropic's own endpoint say that Claude refused. What it
    # wrote before that is no answer.
    if choice and choice.finish_reason == "content_filter":
        return SecondStage(failure="refusal", usage=usage)
    text = (choice.message.content or "") if choice else ""
    if (answer := parse_answer(text)) is not None:
        return SecondStage(answer=answer, reason=parse_reason(text), usage=usage)
    failure: LlmFailure = "unparsed" if text.strip() else "empty"
    logger.warning(f"Tuned judge: the LLM's answer was {failure}")
    return SecondStage(failure=failure, usage=usage)


def aux_model(model: str) -> str:
    """It as the aux client's transport names it: OpenRouter routes by the
    ``vendor/model`` slug, and Anthropic's own endpoint rejects the vendor
    prefix and dotted versions, as the chat title's call handles them."""
    if config.aux_provider_label != "anthropic":
        return model
    return model.split("/", 1)[-1].replace(".", "-")


def _extra_body(effort: str) -> dict[str, Any] | None:
    """On OpenRouter: the effort, the cost in the usage, and only providers that keep
    no data. Nothing names the user or the chat."""
    if not config.aux_uses_openrouter:
        return None
    return {
        "reasoning": {"effort": effort},
        "usage": {"include": True},
        "provider": {"zdr": True},
    }


def usage_of(response: Any) -> Usage:
    """Token counts and, on OpenRouter, the cost it reports with them."""
    usage = response.usage
    if usage is None:
        return Usage()
    return Usage(
        input_tokens=usage.prompt_tokens,
        output_tokens=usage.completion_tokens,
        cost_usd=_number((usage.model_extra or {}).get("cost")),
    )


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _added(first: Usage, second: Usage) -> Usage:
    return Usage(
        input_tokens=_sum(first.input_tokens, second.input_tokens),
        output_tokens=_sum(first.output_tokens, second.output_tokens),
        cost_usd=_sum(first.cost_usd, second.cost_usd),
    )


def _sum(a: _N | None, b: _N | None) -> _N | None:
    if a is None:
        return b
    if b is None:
        return a
    return a + b
