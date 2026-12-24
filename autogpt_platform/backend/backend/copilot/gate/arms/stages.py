"""The tuned judges' two model calls: Jev, through TypeSafe like the gate's own
first stage, and Sonnet, through the gate's own model client. Each returns None
on any failure; nothing here raises.
"""

import asyncio
import json
import logging
from typing import Any, TypeVar

from pydantic import BaseModel

from backend.blocks.typesafe._budget import prepare_state
from backend.blocks.typesafe._client import JevCallResult, call_jev
from backend.copilot.config import ChatConfig
from backend.util.llm.providers import call_provider_openai_compat_sync
from backend.util.settings import Settings

from .prompt import ArmCall, Prompt, render
from .rubric import JEV_QUESTIONS, JEV_RUBRIC, RUBRIC
from .table import Answer, answer_for, parse_answer

logger = logging.getLogger(__name__)
config = ChatConfig()
_jev_key = Settings().secrets.typesafe_jev_api_key

# The offline runs' settings (``jev-v5-lite`` and ``s55-med-v5-lite``).
JEV_CONVERSATION_CHARS = 40_000
LLM_CONVERSATION_CHARS = 8_000
LLM_MAX_TOKENS = 12_000
LLM_EFFORT = "medium"
LLM_TIMEOUT_S = 20.0

_N = TypeVar("_N", int, float)


class FirstStage(BaseModel):
    answer: Answer
    p_tier: float | None = None
    p_auth: float | None = None
    # The Jev version that answered.
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class Usage(BaseModel):
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


def jev_configured() -> bool:
    """Whether this deployment sends the gate's calls to TypeSafe: it has a key
    and the gate's own first stage is Jev. Otherwise Jev is never asked, which
    is not a Jev failure."""
    return bool(_jev_key) and config.gate_first_stage == "jev"


def jev_prompt(call: ArmCall) -> Prompt | None:
    """The prompt with as many of the newest conversation lines as Jev reads
    whole, oldest dropped first; None when it does not fit even without them.
    A cut state would be judged on its head, so one is never sent."""
    whole = render(call, JEV_CONVERSATION_CHARS)
    if _fits_jev(whole):
        return whole
    if not _fits_jev(render(call, JEV_CONVERSATION_CHARS, newest=0)):
        return None
    low, high = 0, whole.conversation_lines
    while low < high:
        middle = (low + high + 1) // 2
        if _fits_jev(render(call, JEV_CONVERSATION_CHARS, newest=middle)):
            low = middle
        else:
            high = middle - 1
    return render(call, JEV_CONVERSATION_CHARS, newest=low)


def _fits_jev(prompt: Prompt) -> bool:
    return not prepare_state(_jev_state(prompt.text), JEV_QUESTIONS).truncated


def _jev_state(prompt: str) -> str:
    return JEV_RUBRIC + "\n\n" + prompt


async def jev(prompt: str) -> FirstStage | None:
    """Jev's tier and authorization; None on any failure."""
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
            ),
            timeout=config.gate_jev_timeout_s + 0.5,
        )
    except Exception:
        logger.warning("Tuned shadow judge: Jev failed", exc_info=True)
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
        model=_served_model(result),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )


def _probability(answer: dict[str, Any], choice: str) -> float | None:
    """The probability Jev gave the choice it made, when it gave one."""
    value = (answer.get("probabilities") or {}).get(choice)
    return _number(value)


def _served_model(result: JevCallResult) -> str | None:
    """The concrete version TypeSafe answered with; ``result.model`` is only
    the one asked for, such as ``jev-latest``."""
    try:
        served = json.loads(result.response or "{}").get("model")
    except (ValueError, AttributeError):
        served = None
    return served if isinstance(served, str) and served else result.model


async def llm_retried(prompt: str) -> tuple[Answer | None, Usage, int]:
    """Sonnet's answer, asked again once when the first try fails, with the
    usage of both tries and how many were made."""
    answer, usage = await llm(prompt)
    if answer is not None:
        return answer, usage, 1
    again, more = await llm(prompt)
    return again, _added(usage, more), 2


async def llm(prompt: str) -> tuple[Answer | None, Usage]:
    """Sonnet's tier and authorization on the whole rubric; None on any
    failure or an answer outside the table."""
    # Deferred, and private: copilot.service imports the tool registry, whose
    # BaseTool imports the gate.
    from backend.copilot.service import _get_aux_client

    try:
        response = await call_provider_openai_compat_sync(
            client=_get_aux_client(),
            model=_aux_model(),
            messages=[
                {"role": "system", "content": RUBRIC},
                {"role": "user", "content": prompt},
            ],
            max_tokens=LLM_MAX_TOKENS,
            extra_body=_extra_body(),
            timeout_seconds=LLM_TIMEOUT_S,
        )
        text = (response.choices[0].message.content or "") if response.choices else ""
        usage = _usage(response.usage)
    except Exception:
        logger.warning("Tuned shadow judge: the LLM failed", exc_info=True)
        return None, Usage()
    return parse_answer(text), usage


def _aux_model() -> str:
    """Sonnet as the aux client's transport names it: OpenRouter routes by the
    ``vendor/model`` slug, and Anthropic's own endpoint rejects the vendor
    prefix and dotted versions, as the chat title's call handles them."""
    model = config.gate_tuned_llm_model
    if config.aux_provider_label != "anthropic":
        return model
    return model.split("/", 1)[-1].replace(".", "-")


def _extra_body() -> dict[str, Any] | None:
    """On OpenRouter: the offline effort, the cost in the usage, and only
    providers that keep no data. Nothing names the user or the chat."""
    if not config.aux_uses_openrouter:
        return None
    return {
        "reasoning": {"effort": LLM_EFFORT},
        "usage": {"include": True},
        "provider": {"zdr": True},
    }


def _usage(usage: Any) -> Usage:
    """Token counts and, on OpenRouter, the cost it reports in ``usage``."""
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
