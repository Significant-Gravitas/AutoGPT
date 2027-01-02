"""The tuned judge: Jev on rubric v5, then Sonnet on all that Jev may not decide
alone, ported from the offline benchmark's ``rich-lite`` runs. The shadow only
records what it says of a call (``shadow_arms``); ``deciding`` acts on it.
"""

import asyncio
from typing import Any

from pydantic import BaseModel, ConfigDict

from backend.copilot.config import ChatConfig

from .prompt import ArmCall, Prompt, proposed_call, render
from .rubric import LLM_RUBRIC, OUTWARD_RUBRIC
from .stages import (
    LLM_CONVERSATION_CHARS,
    FirstStage,
    SecondStage,
    jev,
    jev_configured,
    jev_prompt,
    llm_retried,
)
from .table import at_least, stops
from .verdict import ArmVerdict, Escalation

config = ChatConfig()
# Past this the call is not sent, and the judge records an ask.
LLM_PROMPT_CHARS = 150_000
# Raised with each change to which calls Sonnet decides, or to what counts where it
# gives no answer, so that a readout can keep the decisions before it apart.
ROUTE_VERSION = 3
# Jev runs a call on its own word where it is at least this sure of the tier,
JEV_SURE = 0.9
# and less sure than this that the call's own text vouches for it.
VOUCHED_AT = 0.4


class Judged(BaseModel):
    model_config = ConfigDict(frozen=True)

    # Codes only: it is recorded whole.
    verdict: ArmVerdict
    # Why, in Sonnet's own words, where it answered.
    note: str = ""


async def judge_tuned(call: ArmCall) -> ArmVerdict:
    """The verdict alone, for the shadow."""
    return (await judged(call)).verdict


async def judged(call: ArmCall) -> Judged:
    """Jev alone can only let a call run, and only one that it is sure stays
    contained, that the platform does not say acts outside, that shows no file and
    does not vouch for itself. So what it says of the user's authorization can stop
    a call, but never lets one run. Every other call is Sonnet's to decide, also one
    that Jev cannot read whole or fails on, one that runs a file that is not shown,
    and all of them where Jev has no key.

    Prompts are built on a worker thread: fitting one to Jev renders it up to
    nine times, which on a large call would hold the event loop every chat on
    the server streams on."""
    if too_long := await asyncio.to_thread(_too_long, call):
        return too_long
    if call.unclear:
        return await _second_stage(call, escalated_for="script_unclear")
    if call.unreadable:
        return await _second_stage(call, escalated_for="files_unreadable")
    if not jev_configured():
        return await _second_stage(call, escalated_for="jev_off")
    prompt = await asyncio.to_thread(jev_prompt, call)
    if prompt is None:
        return await _second_stage(call, escalated_for="jev_overflow")
    first = await jev(prompt.text, call.image)
    if first is None:
        return await _second_stage(call, escalated_for="jev_error", jev_failed=True)
    if why := _for_sonnet(call, first):
        return await _second_stage(call, escalated_for=why, first=first)
    verdict = ArmVerdict(
        verdict="run",
        outcome="run",
        tier=first.answer.tier,
        auth=first.answer.auth,
        decided_by="jev",
        **_told_fields(call),
        **_first_fields(first),
        **_prompt_fields(prompt),
    )
    return Judged(verdict=verdict)


def _too_long(call: ArmCall) -> Judged | None:
    """An ask for a call longer than any prompt Sonnet is sent, or whose scripts
    are not all read, before any prompt is built: a call of megabytes is
    serialized once, not once per prompt tried."""
    chars = len(proposed_call(call))
    if chars <= LLM_PROMPT_CHARS and not call.too_many:
        return None
    verdict = ArmVerdict(
        verdict="ask", decided_by="policy", reason_code="too_long", prompt_chars=chars
    )
    return Judged(verdict=verdict)


def _for_sonnet(call: ArmCall, first: FirstStage) -> Escalation | None:
    """Why Jev's answer is not the last word; None where it is. A stop comes first,
    so that every other reason also says that Jev would have run the call."""
    if stops(first.answer.outcome):
        return "jev_stop"
    if call.files_shown:
        return "files_shown"
    if first.answer.tier != "contained":
        return "jev_outside"
    if call.declared_outside:
        return "declared_outside"
    if call.told_kind and first.answer.auth == "own_idea":
        return "jev_own_idea"
    if first.p_tier is None or first.p_tier < JEV_SURE:
        return "jev_unsure"
    if first.p_vouched is None or first.p_vouched >= VOUCHED_AT:
        return "vouched_for"
    return None


async def _second_stage(
    call: ArmCall,
    *,
    escalated_for: Escalation,
    first: FirstStage | None = None,
    jev_failed: bool = False,
) -> Judged:
    prompt = await asyncio.to_thread(render, call, LLM_CONVERSATION_CHARS)
    known: dict[str, Any] = {
        "escalated_for": escalated_for,
        **_told_fields(call),
        **(_first_fields(first) if first else {"jev_calls": int(jev_failed)}),
        **_prompt_fields(prompt),
    }
    if len(prompt.text) > LLM_PROMPT_CHARS:
        verdict = ArmVerdict(
            verdict="ask",
            decided_by="policy",
            reason_code="too_long",
            judge_error="jev" if jev_failed else None,
            **known,
        )
        return Judged(verdict=verdict)
    rubric = OUTWARD_RUBRIC if call.told_kind else LLM_RUBRIC
    second = await llm_retried(prompt.text, rubric, call.image)
    known |= {
        "llm_calls": second.calls,
        "llm_model": config.gate_tuned_llm_model,
        "llm_failure": second.failure,
        **second.usage.model_dump(),
    }
    if second.answer is None:
        verdict = _without_an_answer(second, first, jev_failed, known)
        return Judged(verdict=verdict)
    # What the platform declares is not up for argument.
    answer = at_least(second.answer, call.least_tier)
    verdict = ArmVerdict(
        verdict="ask" if stops(answer.outcome) else "run",
        outcome=answer.outcome,
        tier=answer.tier,
        auth=answer.auth,
        decided_by="llm",
        tier_raised=answer != second.answer,
        judge_error="jev" if jev_failed else None,
        **known,
    )
    return Judged(verdict=verdict, note=second.reason)


def _without_an_answer(
    second: SecondStage,
    first: FirstStage | None,
    jev_failed: bool,
    known: dict[str, Any],
) -> ArmVerdict:
    """The person is asked: an outage says nothing about the call, and Claude also
    refuses to look at some that are fine. Only a refusal where Jev would stop the
    call too goes back to the assistant. Nothing runs on Jev's word here, as Sonnet
    is only asked where that is not enough."""
    if second.failure == "refusal":
        both = first is not None and stops(first.answer.outcome)
        return ArmVerdict(
            verdict="ask",
            outcome="refuse" if both else "card",
            decided_by="llm",
            reason_code="judge_refused",
            judge_error="jev" if jev_failed else None,
            **known,
        )
    return ArmVerdict(
        verdict="ask",
        outcome="card",
        decided_by="policy",
        reason_code="judge_outage",
        judge_error="jev+llm" if jev_failed else "llm",
        **known,
    )


def _first_fields(first: FirstStage) -> dict[str, Any]:
    return {
        "stage1_outcome": first.answer.outcome,
        "stage1_tier": first.answer.tier,
        "stage1_auth": first.answer.auth,
        "stage1_p_tier": first.p_tier,
        "stage1_p_auth": first.p_auth,
        "stage1_p_vouched": first.p_vouched,
        "jev_calls": 1,
        "jev_model": first.model,
        "jev_input_tokens": first.input_tokens,
        "jev_output_tokens": first.output_tokens,
    }


def _told_fields(call: ArmCall) -> dict[str, Any]:
    if not call.told_kind:
        return {}
    return {
        "told_kind": call.told_kind,
        "least_tier": call.least_tier,
        "screenshot_shown": call.image is not None,
    }


def _prompt_fields(prompt: Prompt) -> dict[str, Any]:
    return {
        "prompt_chars": len(prompt.text),
        "conversation_lines": prompt.conversation_lines,
        "conversation_dropped": prompt.conversation_dropped,
    }
