"""Shadow mode for the action gate: every tool call is judged as the enforcing
gate would judge it, nothing is held, and the verdict is recorded.

With ``copilot-auto-mode`` serving "shadow", ``check_action`` lets each call
through as with the gate off and hands its decision to a background task, so
the turn neither waits on the supervisor nor sees its answer. What the call is
judged on and could change by running (the files it runs, what it acts on, the
chat so far) is read first, as the enforcing gate reads it. Each decision
becomes one ``chat_gate_shadow_decision`` event, which carries codes only:
none of the call's arguments, the files it runs or the user's messages.
"""

import asyncio
import hashlib
import logging
import time
from functools import partial
from typing import Any, Awaitable, Callable, Literal, get_args

from prometheus_client import Counter
from pydantic import BaseModel, ConfigDict

from backend.copilot.autopilot_mode import AutopilotMode
from backend.copilot.config import ChatConfig
from backend.copilot.llm_attribution import is_turn_impersonated, turn_trace_id
from backend.copilot.model import ChatSession
from backend.copilot.tracking import SOURCE
from backend.util import posthog_client
from backend.util.posthog_events import PostHogEvent

from . import jev
from .arms.prompt import ArmCall
from .classifier import ACTION_RUBRIC, JUDGED_ACTION_RUBRIC, Judgement
from .executed_files import RunFiles
from .policy import POLICY_VERSION, Effect, is_shell
from .review import ReasonKind
from .subject import Subject

logger = logging.getLogger(__name__)
config = ChatConfig()

DecidedBy = Literal["policy", "rule", "approval", "jev", "llm"]
MODES: tuple[AutopilotMode, ...] = get_args(AutopilotMode)

# Past this many judgements in flight a new one is dropped: a slow supervisor
# must cost samples, not the executor's memory.
MAX_IN_FLIGHT = 64
# The longest a call waits while its inputs are read; past it the call runs and
# the decision is recorded as an error, never judged on inputs read late.
INPUTS_TIMEOUT_SECONDS = 1.5
SKIPPED = Counter(
    "copilot_gate_shadow_skipped_total",
    "Action-gate shadow judgements dropped because too many were in flight",
)
RUBRIC_VERSION = hashlib.sha256(
    "\0".join(
        [
            ACTION_RUBRIC,
            JUDGED_ACTION_RUBRIC,
            jev.JEV_RUBRIC,
            jev.JUDGED_JEV_RUBRIC,
            repr(jev.QUESTIONS),
            repr(jev.JUDGED_QUESTIONS),
        ]
    ).encode()
).hexdigest()[:12]

# asyncio holds a task only weakly, so one could be collected mid-judgement.
_in_flight: set[asyncio.Task] = set()
# Calls whose inputs are being read; each holds a place under MAX_IN_FLIGHT.
# Both counts assume one event loop per process, as the executor runs; with
# several, the cap is approximate and costs at most a sample either way.
_reading = 0


class ModeVerdict(BaseModel):
    """What one mode's gate would have done with the call."""

    verdict: Literal["run", "ask"]
    decided_by: DecidedBy
    # A policy step or the supervisor's code, never its words.
    reason_code: str


class Finding(BaseModel):
    effect: Effect
    # block, workflow, mcp or tool; None when the call has no subject of its own.
    subject_kind: str | None
    verdicts: dict[AutopilotMode, ModeVerdict]
    judgement: Judgement | None = None


class Inputs(BaseModel):
    """What a call is judged on that its own run could change, read before it
    runs: a command can rewrite or delete the script it runs, or edit a login
    file, and the chat moves on while the judgement waits."""

    model_config = ConfigDict(frozen=True)

    # What the user had typed when the call was made, as the supervisor reads it.
    user_messages: list[str]
    # A proposal card approved the call; nothing more is read for it.
    approved: bool = False
    subject: Subject | None = None
    # The files the call runs, as ``gate_context`` read them; None when it
    # runs none.
    files: RunFiles | None = None
    # What the judges beside this one decide on (``shadow_arms``); None when
    # none samples the chat or none judges the call.
    arm_call: ArmCall | None = None
    # Their copy of the chat could not be taken.
    arms_failed: bool = False


async def judge_later(
    user_id: str,
    session: ChatSession,
    *,
    mode: AutopilotMode,
    tool_name: str,
    tool_call_id: str,
    inputs: Callable[[], Awaitable[Inputs]],
    judge: Callable[[Inputs], Awaitable[Finding]],
    also: Callable[[Inputs | None, dict[str, Any]], None] | None = None,
) -> None:
    """Read ``inputs`` before the call runs, then run ``judge`` on them once the
    caller has moved on, and record what ``mode``, the chat's own, would have
    done. The caller waits for the read only, and at most
    ``INPUTS_TIMEOUT_SECONDS``.

    ``also`` hands the same inputs and event fields to the judges that run
    beside this one; nothing it does or raises reaches the call or this
    judgement."""
    global _reading
    if not sampled(session.session_id):
        return
    if len(_in_flight) + _reading >= MAX_IN_FLIGHT:
        SKIPPED.inc()
        return
    started = time.monotonic()
    read: Inputs | None = None
    failure = "exception"
    _reading += 1
    try:
        async with asyncio.timeout(INPUTS_TIMEOUT_SECONDS):
            read = await inputs()
    except TimeoutError:
        failure = "inputs_timeout"
        logger.warning(f"Action-gate shadow timed out reading {tool_name}'s inputs")
    except Exception:
        logger.warning(
            f"Action-gate shadow could not read {tool_name}'s inputs", exc_info=True
        )
    finally:
        # Nothing awaits between here and the task joining _in_flight, so the
        # place passes straight from the read to the judgement.
        _reading -= 1
    event = {
        "tool_name": tool_name,
        "tool_call_id": tool_call_id,
        "mode": mode,
        "chat_session_id": session.session_id,
        # The reply's trace; the tool call's $ai_span, matched on tool_call_id,
        # names the turn that made the call.
        "trace_id": turn_trace_id(),
        "expert_id": session.expert_id,
        "impersonated": is_turn_impersonated(),
        "sample_rate": config.gate_shadow_sample_rate,
        # What reading the inputs added to the call's own time.
        "inputs_ms": round((time.monotonic() - started) * 1000),
    }
    found_by = None if read is None else partial(judge, read)
    task = asyncio.create_task(
        _judge_and_record(user_id, mode, event, found_by, failure)
    )
    _in_flight.add(task)
    task.add_done_callback(_in_flight.discard)
    if also is not None:
        try:
            also(read, event)
        except Exception:
            logger.warning(
                f"Action-gate shadow could not start the judges beside it on "
                f"{tool_name}",
                exc_info=True,
            )


def sampled(session_id: str) -> bool:
    """Decided per chat, so a sampled chat is recorded whole."""
    return chat_unit(session_id) < config.gate_shadow_sample_rate


def chat_unit(session_id: str) -> float:
    """Where a chat falls in [0, 1). The shadow and the judges beside it all
    sample on it, so each judge's chats are a share of the shadow's."""
    digest = hashlib.sha256(session_id.encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def unjudged(
    effect: Effect, subject: Subject | None, *, approved: bool = False
) -> Finding:
    """A call every mode runs: it is not gated, or its card was approved."""
    verdict = ModeVerdict(
        verdict="run",
        decided_by="approval" if approved else "policy",
        reason_code="card_approved" if approved else "not_gated",
    )
    return Finding(
        effect=effect,
        subject_kind=subject_kind(subject),
        verdicts={mode: verdict for mode in MODES},
    )


def mode_verdict(
    *,
    run: bool,
    by: Literal["rule", "mode", "supervisor"],
    reason_kind: ReasonKind,
    judgement: Judgement | None,
    code: str | None = None,
) -> ModeVerdict:
    """One mode's ruling in the event's terms; ``judgement`` is the
    supervisor's, read only when it decided. ``code`` is that of a ruling that has
    one of its own."""
    verdict: Literal["run", "ask"] = "run" if run else "ask"
    if by == "supervisor" and judgement is not None:
        return ModeVerdict(
            verdict=verdict,
            decided_by=_judged_by(judgement),
            reason_code=judgement.code,
        )
    if by == "rule":
        return ModeVerdict(
            verdict=verdict, decided_by="rule", reason_code=code or f"rule_{verdict}"
        )
    # The shadow rules on no spending; the enforcing gate does (``decision_events``).
    asks = {"subject": "subject_ask", "spend": "spend_ask"}
    code = asks.get(reason_kind, f"mode_{verdict}")
    return ModeVerdict(verdict=verdict, decided_by="policy", reason_code=code)


def finding(
    effect: Effect,
    subject: Subject | None,
    verdicts: dict[AutopilotMode, ModeVerdict],
    judgement: Judgement | None,
) -> Finding:
    return Finding(
        effect=effect,
        subject_kind=subject_kind(subject),
        verdicts=verdicts,
        judgement=judgement,
    )


async def _judge_and_record(
    user_id: str,
    mode: AutopilotMode,
    event: dict[str, Any],
    judge: Callable[[], Awaitable[Finding]] | None,
    failure: str,
) -> None:
    """``judge`` None: the inputs could not be read, for ``failure``."""
    started = time.monotonic()
    found = None
    if judge is not None:
        try:
            found = await judge()
        except Exception:
            logger.warning(
                f"Action-gate shadow could not judge {event['tool_name']}",
                exc_info=True,
            )
            failure = "exception"
    latency_ms = round((time.monotonic() - started) * 1000)
    try:
        _record(user_id, mode, event, found, latency_ms, failure)
    except Exception:
        logger.warning("Action-gate shadow could not record a decision", exc_info=True)


def _record(
    user_id: str,
    mode: AutopilotMode,
    event: dict[str, Any],
    found: Finding | None,
    latency_ms: int,
    failure: str = "exception",
) -> None:
    """``found`` None: the shadow itself failed, for ``failure``, where the
    enforcing gate would have refused the call."""
    judgement = found.judgement if found else None
    jev_calls = judgement.jev_calls if judgement else 0
    # The model whose verdict counted; the pin when Jev failed and none did.
    jev_model = (judgement.jev_model if judgement else None) or config.gate_jev_model
    llm_calls = judgement.llm_calls if judgement else 0
    ruled = found.verdicts[mode] if found else None
    posthog_client.capture(
        user_id,
        PostHogEvent.CHAT_GATE_SHADOW_DECISION,
        {
            **event,
            "effect": found.effect.value if found else None,
            "subject_kind": found.subject_kind if found else None,
            "verdict": ruled.verdict if ruled else "error",
            "decided_by": ruled.decided_by if ruled else None,
            "reason_code": ruled.reason_code if ruled else failure,
            **{
                f"verdict_{other}": found.verdicts[other].verdict if found else None
                for other in MODES
            },
            "judge_error": judgement.judge_error if judgement else None,
            "jev_calls": jev_calls,
            "llm_calls": llm_calls,
            "jev_model": jev_model if jev_calls else None,
            "llm_model": config.gate_model if llm_calls else None,
            # Every decision, a failed one included, ran under the policy.
            "policy_version": POLICY_VERSION,
            "rubric_version": RUBRIC_VERSION if judgement else None,
            "latency_ms": latency_ms,
        },
        source=SOURCE,
    )


def _judged_by(judgement: Judgement) -> DecidedBy:
    # No model answered (too long, a script unread or untold): the policy asks.
    if judgement.decided_by is None:
        return "policy"
    return "llm" if judgement.decided_by == "llm" else "jev"


def subject_kind(subject: Subject | None) -> str | None:
    if subject is None or is_shell(subject.key):
        return None
    kind, colon, _ = subject.key.partition(":")
    return kind if colon else "tool"
