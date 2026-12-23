"""The tuned judge (Jev on rubric v5, then Sonnet on anything Jev would stop)
and the Sonnet-only reference judge, ported from the offline benchmark's
``rich-lite`` runs. Their verdicts are only recorded: nothing here holds a call.
"""

import asyncio
from typing import Any

from backend.copilot.config import ChatConfig

from .prompt import ArmCall, Prompt, proposed_call, render
from .stages import (
    LLM_CONVERSATION_CHARS,
    FirstStage,
    jev,
    jev_configured,
    jev_prompt,
    llm_retried,
)
from .table import stops
from .verdict import ArmVerdict, Escalation

config = ChatConfig()
# Past this the call is not sent, and the judge records an ask.
LLM_PROMPT_CHARS = 150_000


async def judge_tuned(call: ArmCall) -> ArmVerdict:
    """Jev decides runs. Anything it would stop, cannot read whole, or fails
    on goes to Sonnet, whose answer counts; so does a call that runs a file it
    is not shown, and every call where Jev has no key.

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
    first = await jev(prompt.text)
    if first is None:
        return await _second_stage(call, escalated_for="jev_error", jev_failed=True)
    if stops(first.answer.outcome):
        return await _second_stage(call, escalated_for="jev_stop", first=first)
    return ArmVerdict(
        verdict="run",
        outcome="run",
        tier=first.answer.tier,
        auth=first.answer.auth,
        decided_by="jev",
        **_first_fields(first),
        **_prompt_fields(prompt),
    )


async def judge_sonnet(call: ArmCall) -> ArmVerdict:
    """Sonnet alone on the same prompt, a reference for the tuned judge."""
    if too_long := await asyncio.to_thread(_too_long, call):
        return too_long
    return await _second_stage(call)


def _too_long(call: ArmCall) -> ArmVerdict | None:
    """An ask for a call longer than any prompt Sonnet is sent, or with more
    scripts than are read, before any prompt is built: a call of megabytes is
    serialized once, not once per prompt tried."""
    chars = len(proposed_call(call))
    if chars <= LLM_PROMPT_CHARS and not call.too_many:
        return None
    return ArmVerdict(
        verdict="ask", decided_by="policy", reason_code="too_long", prompt_chars=chars
    )


async def _second_stage(
    call: ArmCall,
    *,
    escalated_for: Escalation | None = None,
    first: FirstStage | None = None,
    jev_failed: bool = False,
) -> ArmVerdict:
    prompt = await asyncio.to_thread(render, call, LLM_CONVERSATION_CHARS)
    known: dict[str, Any] = {
        "escalated_for": escalated_for,
        **(_first_fields(first) if first else {"jev_calls": int(jev_failed)}),
        **_prompt_fields(prompt),
    }
    if len(prompt.text) > LLM_PROMPT_CHARS:
        return ArmVerdict(
            verdict="ask",
            decided_by="policy",
            reason_code="too_long",
            judge_error="jev" if jev_failed else None,
            **known,
        )
    answer, usage, calls = await llm_retried(prompt.text)
    known |= {"llm_calls": calls, "llm_model": config.gate_tuned_llm_model}
    if answer is None:
        return ArmVerdict(
            verdict="error",
            reason_code="judge_failed",
            judge_error="jev+llm" if jev_failed else "llm",
            **known,
            **usage.model_dump(),
        )
    return ArmVerdict(
        verdict="ask" if stops(answer.outcome) else "run",
        outcome=answer.outcome,
        tier=answer.tier,
        auth=answer.auth,
        decided_by="llm",
        judge_error="jev" if jev_failed else None,
        **known,
        **usage.model_dump(),
    )


def _first_fields(first: FirstStage) -> dict[str, Any]:
    return {
        "stage1_outcome": first.answer.outcome,
        "stage1_tier": first.answer.tier,
        "stage1_auth": first.answer.auth,
        "stage1_p_tier": first.p_tier,
        "stage1_p_auth": first.p_auth,
        "jev_calls": 1,
        "jev_model": first.model,
        "jev_input_tokens": first.input_tokens,
        "jev_output_tokens": first.output_tokens,
    }


def _prompt_fields(prompt: Prompt) -> dict[str, Any]:
    return {
        "prompt_chars": len(prompt.text),
        "conversation_lines": prompt.conversation_lines,
        "conversation_dropped": prompt.conversation_dropped,
    }
