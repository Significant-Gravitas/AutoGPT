"""What a shadow judge decided about one call, in codes only: no arguments,
messages, file contents or reason text."""

from typing import Literal

from pydantic import BaseModel

from .table import Outcome

Escalation = Literal[
    "jev_stop",
    "jev_error",
    "jev_off",
    "jev_overflow",
    "files_unreadable",
    "script_unclear",
]
Failed = Literal["jev", "llm", "jev+llm"]
# Why a judge recorded no answer: its models failed, or the shadow ran out of
# time, room or inputs for it.
FailureReason = Literal["judge_failed", "timeout", "skipped_in_flight", "inputs_failed"]


class ArmVerdict(BaseModel):
    verdict: Literal["run", "ask", "error"]
    outcome: Outcome | None = None
    tier: str | None = None
    auth: str | None = None
    decided_by: Literal["jev", "llm", "policy"] | None = None
    # ``table``: the judge answered; ``too_long``: the call was too long to
    # send, or runs too many scripts, an ask.
    reason_code: Literal["table", "too_long"] | FailureReason = "table"
    # Why Sonnet was asked, in the tuned judge.
    escalated_for: Escalation | None = None
    stage1_outcome: Outcome | None = None
    stage1_tier: str | None = None
    stage1_auth: str | None = None
    stage1_p_tier: float | None = None
    stage1_p_auth: float | None = None
    jev_calls: int = 0
    llm_calls: int = 0
    # The Jev version that answered, which ``jev-latest`` alone would hide.
    jev_model: str | None = None
    llm_model: str | None = None
    judge_error: Failed | None = None
    prompt_chars: int = 0
    conversation_lines: int = 0
    conversation_dropped: int = 0
    # Jev's, kept apart from Sonnet's below; TypeSafe reports no cost.
    jev_input_tokens: int | None = None
    jev_output_tokens: int | None = None
    # Sonnet's, both tries.
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None
