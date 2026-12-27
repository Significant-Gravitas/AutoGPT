"""What the enforcing gate decides and how its cards are answered, for PostHog.

``action_shadow`` records what the gate would have done; this is what it did. Codes only,
as there: none of a call's arguments, the files it runs, the messages or a judge's words.
"""

import logging
import time
from datetime import datetime
from typing import Any, Literal

from prisma.enums import ReviewStatus
from pydantic import ValidationError

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.constants import COPILOT_STEP_CARD_PREFIX
from backend.copilot.llm_attribution import is_turn_impersonated, turn_trace_id
from backend.copilot.model import ChatSession
from backend.copilot.tracking import SOURCE
from backend.util import posthog_client
from backend.util.posthog_events import PostHogEvent

from .action_shadow import RUBRIC_VERSION, ModeVerdict, subject_kind
from .chat_rules import ChatRule
from .classifier import Judgement
from .local_pc import runs_on_local_pc
from .plain_words import VERSION as PLAIN_WORDS_VERSION
from .plain_words import Summary
from .policy import POLICY_VERSION, AutopilotMode, Effect
from .review import GATE_NODE_PREFIX, GateReviewPayload
from .shadow_arms import arm_version
from .subject import Subject

logger = logging.getLogger(__name__)

# ``error``: a card was due and could not be opened, so nothing ran and nobody was asked.
Decided = Literal["run", "card", "refuse", "error"]


def record_decision(
    user_id: str,
    session: ChatSession,
    decided: Decided,
    *,
    tool_name: str,
    tool_call_id: str,
    mode: AutopilotMode,
    effect: Effect,
    subject: Subject | None,
    ruled: ModeVerdict,
    judgement: Judgement | None,
    started: float,
    summary: Summary | None = None,
) -> None:
    """One call that the gate ruled on: by the person's rule, the mode, or a judge.
    ``started``: when it reached the gate, by the monotonic clock. ``summary``: what its
    card says of the code it runs."""
    try:
        pc = runs_on_local_pc(tool_name)
        posthog_client.capture(
            user_id,
            PostHogEvent.CHAT_GATE_DECISION,
            {
                # First, as the gate's own verdict stands in place of the judge's.
                **_judges(judgement, on_local_pc=pc is not None),
                "tool_name": tool_name,
                "tool_call_id": tool_call_id,
                "mode": mode,
                "chat_session_id": session.session_id,
                "trace_id": turn_trace_id(),
                "expert_id": session.expert_id,
                "impersonated": is_turn_impersonated(),
                "effect": effect.value,
                "subject_kind": subject_kind(subject),
                "local_pc": pc.system if pc else None,
                "policy_version": POLICY_VERSION,
                "verdict": decided,
                "decided_by": ruled.decided_by,
                "reason_code": ruled.reason_code,
                "gate_ms": round((time.monotonic() - started) * 1000),
                **_plain_words(summary),
            },
            source=SOURCE,
        )
    except Exception:
        logger.warning(f"Could not record a decision on {tool_name}", exc_info=True)


def record_answer(
    user_id: str, card: PendingHumanReviewModel, rule: ChatRule | None
) -> None:
    """One card that its person approved or rejected. Not a workflow step's: the gate did
    not decide on that. ``rule`` is what they chose for later calls, kept or not."""
    node_exec_id = card.node_exec_id
    if not node_exec_id.startswith(GATE_NODE_PREFIX):
        return
    if node_exec_id.startswith(COPILOT_STEP_CARD_PREFIX):
        return
    try:
        answered_at = card.reviewed_at or card.updated_at
        posthog_client.capture(
            user_id,
            PostHogEvent.CHAT_GATE_CARD_ANSWERED,
            {
                "chat_session_id": card.session_id,
                "answer": (
                    "approved" if card.status == ReviewStatus.APPROVED else "rejected"
                ),
                "rule_chosen": rule,
                "wait_s": _seconds(card.created_at, answered_at),
                **_asked(GateReviewPayload.model_validate(card.payload)),
            },
            source=SOURCE,
            # Two answers at the same moment can both find the card waiting.
            dedup_key=f"{node_exec_id}:{card.created_at.isoformat()}",
            timestamp=answered_at,
        )
    except ValidationError:
        # A card from before its payload had this shape.
        return
    except Exception:
        logger.warning(f"Could not record the answer to {node_exec_id}", exc_info=True)


def _plain_words(summary: Summary | None) -> dict[str, Any]:
    """Whether the card had them, never the words."""
    if summary is None:
        return {}
    return {
        "plain_words": summary.missing or "said",
        "plain_words_version": PLAIN_WORDS_VERSION,
        "plain_words_ms": summary.ms,
        "plain_words_second_look": summary.second_look,
        "code_chars": summary.code_chars,
    }


def _asked(payload: GateReviewPayload) -> dict[str, Any]:
    """What the card was about."""
    return {
        "tool_name": payload.tool,
        "tool_call_id": payload.tool_call_id,
        "reason_kind": payload.reason_kind,
        "judge": payload.judge,
        "reason_code": payload.reason_code,
        "mode": payload.mode,
        "effect": payload.subject.effect,
        "plain_words": payload.plain_words_missing
        or ("said" if payload.plain_words else None),
    }


def _seconds(since: datetime, until: datetime | None) -> int | None:
    return None if until is None else max(0, round((until - since).total_seconds()))


def _judges(judgement: Judgement | None, *, on_local_pc: bool) -> dict[str, Any]:
    """Which judge answered, and what it records of its answer."""
    if judgement is None:
        return {"judge": None}
    answer = judgement.tuned
    if answer is None:
        return {
            "judge": "own",
            "judge_version": RUBRIC_VERSION,
            "judge_ms": judgement.judge_ms,
            "judge_error": judgement.judge_error,
            "jev_calls": judgement.jev_calls,
            "llm_calls": judgement.llm_calls,
        }
    return {
        **(answer.verdict.model_dump() if answer.verdict else {}),
        **answer.changed,
        "judge": "tuned",
        # The shadow's own, for the same judge. How long it had here is ``deadline_s``.
        "judge_version": arm_version("tuned", on_local_pc=on_local_pc),
        "judge_ms": judgement.judge_ms,
        "stopped": answer.stopped,
        "deadline_s": answer.deadline_s,
        "refused_before": answer.refused_before,
        "after_reply": answer.after_reply,
    }
