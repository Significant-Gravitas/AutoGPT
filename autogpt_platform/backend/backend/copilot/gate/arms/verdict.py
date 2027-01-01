"""What the tuned judge decided about one call, in codes only: no arguments,
messages, file contents or reason text."""

from typing import Literal

from pydantic import BaseModel

from backend.copilot.gate.told import Kind

from .table import Outcome, Tier

Escalation = Literal[
    "jev_stop",
    "jev_error",
    "jev_off",
    "jev_overflow",
    "files_unreadable",
    "script_unclear",
    # Jev would have run it, but may not decide that alone (``tuned``).
    "files_shown",
    "jev_outside",
    "declared_outside",
    "jev_own_idea",
    "jev_unsure",
    "vouched_for",
]
Failed = Literal["jev", "llm", "jev+llm"]
# Why Sonnet gave no answer. It refuses to look at some calls; the rest is an outage.
LlmFailure = Literal["refusal", "timeout", "transport", "empty", "unparsed"]
# Why a judge recorded no verdict: it broke, or the shadow ran out of time, room
# or inputs for it.
FailureReason = Literal["judge_failed", "timeout", "skipped_in_flight", "inputs_failed"]


class ArmVerdict(BaseModel):
    verdict: Literal["run", "ask", "error"]
    outcome: Outcome | None = None
    tier: str | None = None
    auth: str | None = None
    decided_by: Literal["jev", "llm", "policy"] | None = None
    # ``table``: the judge answered. The others ask the person: ``too_long``, the
    # call was too long to send, or runs too many scripts; ``judge_refused`` and
    # ``judge_outage``, Sonnet gave no answer (``llm_failure`` says why).
    reason_code: (
        Literal["table", "too_long", "judge_refused", "judge_outage"] | FailureReason
    ) = "table"
    # What was declared or checked of the thing it acts on is more than Sonnet saw in it.
    tier_raised: bool = False
    # What kind of thing an outward call acts on (``gate/told.py``), and the least that the
    # judge may make of it.
    told_kind: Kind | None = None
    least_tier: Tier | None = None
    # The judge was shown a screenshot beside the call, never what it shows.
    screenshot_shown: bool = False
    # Why Sonnet was asked, in the tuned judge.
    escalated_for: Escalation | None = None
    stage1_outcome: Outcome | None = None
    stage1_tier: str | None = None
    stage1_auth: str | None = None
    stage1_p_tier: float | None = None
    stage1_p_auth: float | None = None
    # How sure Jev was that the call's own text vouches for it.
    stage1_p_vouched: float | None = None
    jev_calls: int = 0
    llm_calls: int = 0
    # The Jev version that answered, which ``jev-latest`` alone would hide.
    jev_model: str | None = None
    llm_model: str | None = None
    judge_error: Failed | None = None
    llm_failure: LlmFailure | None = None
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
