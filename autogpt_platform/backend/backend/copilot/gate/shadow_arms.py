"""Judges that run beside the action gate's own in shadow mode (``arms/``).

Each judges the same calls as the gate's shadow, on inputs read before the call
ran, in the background. Each is sampled per chat within the shadow's own
sample, has its own cap on judgements in flight and its own deadline, and
records one ``chat_gate_shadow_arm_decision`` event per call, in codes only,
also when it could not judge. Nothing here holds a call or costs the gate's own
shadow its judgement.
"""

import asyncio
import functools
import hashlib
import json
import logging
import time
from typing import Any, Awaitable, Callable

from prometheus_client import Counter
from pydantic import BaseModel, ConfigDict

from backend.blocks import get_block_definition
from backend.copilot.config import ChatConfig
from backend.copilot.model import ChatSession
from backend.copilot.tracking import SOURCE
from backend.util import posthog_client
from backend.util.posthog_events import PostHogEvent

from .action_shadow import Inputs, chat_unit, subject_kind
from .arms.facts import OUTSIDE, least_tier
from .arms.prompt import ArmCall, BlockFacts, Row
from .arms.rubric import LLM_RUBRIC, RUBRIC_SHA256, VOUCHED_QUESTION
from .arms.stages import (
    JEV_CONVERSATION_CHARS,
    LLM_CONVERSATION_CHARS,
    LLM_EFFORT,
    LLM_MAX_TOKENS,
    LLM_TIMEOUT_S,
)
from .arms.tuned import (
    JEV_SURE,
    LLM_PROMPT_CHARS,
    ROUTE_VERSION,
    VOUCHED_AT,
    judge_sonnet,
    judge_tuned,
)
from .arms.verdict import ArmVerdict, FailureReason
from .executed_files import RunFiles
from .policy import POLICY_VERSION, Effect, effect_for
from .shadow_copy import rows_before
from .subject import Subject

logger = logging.getLogger(__name__)
config = ChatConfig()


class Arm(BaseModel):
    model_config = ConfigDict(frozen=True)

    name: str
    judge: Callable[[ArmCall], Awaitable[ArmVerdict]]
    # Past this many of its judgements in flight, a call is recorded as skipped.
    max_in_flight: int
    deadline_s: float


ARMS: dict[str, Arm] = {
    "tuned": Arm(name="tuned", judge=judge_tuned, max_in_flight=32, deadline_s=30.0),
    "sonnet": Arm(name="sonnet", judge=judge_sonnet, max_in_flight=16, deadline_s=30.0),
}
SKIPPED = Counter(
    "copilot_gate_shadow_arm_skipped_total",
    "Shadow judge decisions not made because that judge had too many in flight",
    ["arm"],
)
# asyncio holds a task only weakly; each judge counts only its own.
_in_flight: dict[str, set[asyncio.Task]] = {name: set() for name in ARMS}

if unknown := sorted(set(config.gate_shadow_arms) - set(ARMS)):
    logger.warning(
        f"Ignoring unknown shadow judges in CHAT_GATE_SHADOW_ARMS: {unknown}"
    )


class Snapshot(BaseModel):
    """The judges' copy of the chat before the call."""

    model_config = ConfigDict(frozen=True)

    # None when the copy could not be taken.
    rows: tuple[Row, ...] | None


def rates() -> dict[str, float]:
    """Each judge's share of the shadow's chats, 0 to 1."""
    return config.gate_shadow_arms


def sampled_arms(session_id: str) -> list[tuple[Arm, float]]:
    """The judges this chat is sampled for, with their rates."""
    unit = chat_unit(session_id)
    return [
        (ARMS[name], rate)
        for name, rate in rates().items()
        if name in ARMS and unit < config.gate_shadow_sample_rate * rate
    ]


def snapshot(
    session: ChatSession, tool_name: str, tool_call_id: str
) -> Snapshot | None:
    """A copy of the chat rows before the call, for a chat some judge samples;
    None for any other. Taken before the call runs, from memory, and never
    raises: a failed copy is recorded as the judges' failure, not the gate's."""
    if not sampled_arms(session.session_id):
        return None
    try:
        return Snapshot(rows=rows_before(session.messages, tool_name, tool_call_id))
    except Exception:
        logger.warning("Shadow judges could not copy the chat", exc_info=True)
        return Snapshot(rows=None)


def arm_call(
    snapshot: Snapshot | None,
    *,
    tool_name: str,
    args_of: Callable[[], dict[str, Any]],
    user_messages: list[str],
    subject: Subject | None,
    effect: Effect,
    files: RunFiles | None,
) -> tuple[ArmCall | None, bool]:
    """What the judges decide on, and whether their inputs failed. No judge
    gets a call no mode gates. ``args_of`` gives the call's arguments as the
    gate's own judge reads them, copied only for a call some judge decides.
    Never raises: a call that cannot be read is the judges' failure."""
    if snapshot is None or effect is Effect.UNGATED:
        return None, False
    if snapshot.rows is None:
        return None, True
    try:
        call = ArmCall(
            tool_name=tool_name,
            args=_detached(args_of()),
            user_messages=tuple(user_messages),
            rows=snapshot.rows,
            block=_block_facts(subject),
            declared_outside=effect in OUTSIDE,
            least_tier=least_tier(subject.key if subject else "", effect),
            files_shown=bool(files and files.shown),
            unreadable=tuple(files.unreadable) if files else (),
            unclear=tuple(files.unclear) if files else (),
            too_many=bool(files and (files.too_many or files.cut)),
        )
    except Exception:
        logger.warning(
            f"Shadow judges could not read {tool_name}'s call", exc_info=True
        )
        return None, True
    return call, False


def launch(user_id: str, read: Inputs | None, event: dict[str, Any]) -> None:
    """Start each sampled judge on the call in the background, or record why it
    cannot judge it. ``event`` is the gate's shadow event's own fields. A judge
    that cannot start costs no other judge its turn."""
    for arm, rate in sampled_arms(event["chat_session_id"]):
        try:
            _start(user_id, arm, rate, read, event)
        except Exception:
            logger.warning(
                f"Shadow judge {arm.name} could not start on {event['tool_name']}",
                exc_info=True,
            )


def _start(
    user_id: str, arm: Arm, rate: float, read: Inputs | None, event: dict[str, Any]
) -> None:
    if read is None or read.arms_failed:
        _record(user_id, arm, rate, event, read, _failed("inputs_failed"), 0)
        return
    if read.arm_call is None:
        return
    if len(_in_flight[arm.name]) >= arm.max_in_flight:
        SKIPPED.labels(arm=arm.name).inc()
        _record(user_id, arm, rate, event, read, _failed("skipped_in_flight"), 0)
        return
    task = asyncio.create_task(
        _judge_and_record(user_id, arm, rate, event, read, read.arm_call)
    )
    _in_flight[arm.name].add(task)
    task.add_done_callback(_in_flight[arm.name].discard)


async def _judge_and_record(
    user_id: str,
    arm: Arm,
    rate: float,
    event: dict[str, Any],
    read: Inputs,
    call: ArmCall,
) -> None:
    started = time.monotonic()
    try:
        verdict = await asyncio.wait_for(arm.judge(call), timeout=arm.deadline_s)
    except TimeoutError:
        verdict = _failed("timeout")
    except Exception:
        logger.warning(
            f"Shadow judge {arm.name} failed on {event['tool_name']}", exc_info=True
        )
        verdict = _failed("judge_failed")
    latency_ms = round((time.monotonic() - started) * 1000)
    try:
        _record(user_id, arm, rate, event, read, verdict, latency_ms)
    except Exception:
        logger.warning("Shadow judge could not record a decision", exc_info=True)


def _failed(reason: FailureReason) -> ArmVerdict:
    return ArmVerdict(verdict="error", reason_code=reason)


def _record(
    user_id: str,
    arm: Arm,
    rate: float,
    event: dict[str, Any],
    read: Inputs | None,
    verdict: ArmVerdict,
    latency_ms: int,
) -> None:
    subject = read.subject if read else None
    effect = subject.effect if subject else effect_for(event["tool_name"])
    files = read.files.shown if read and read.files else {}
    posthog_client.capture(
        user_id,
        PostHogEvent.CHAT_GATE_SHADOW_ARM_DECISION,
        {
            **event,
            "arm": arm.name,
            "arm_version": arm_version(arm.name),
            "arm_sample_rate": rate,
            "effect": effect.value,
            "subject_kind": subject_kind(subject),
            "policy_version": POLICY_VERSION,
            "route_version": ROUTE_VERSION,
            "files_n": len(files),
            "package_shown": any(path.endswith("/package.json") for path in files),
            **verdict.model_dump(),
            "latency_ms": latency_ms,
        },
        source=SOURCE,
    )


@functools.cache
def arm_version(name: str) -> str:
    """Changes with anything that changes what the judge records: what it
    decides, and its cap and deadline, which decide its skips and timeouts."""
    arm = ARMS[name]
    parts = [
        name,
        RUBRIC_SHA256,
        LLM_RUBRIC,
        VOUCHED_QUESTION,
        str(ROUTE_VERSION),
        str(JEV_SURE),
        str(VOUCHED_AT),
        config.gate_tuned_jev_model,
        config.gate_tuned_llm_model,
        LLM_EFFORT,
        str(JEV_CONVERSATION_CHARS),
        str(LLM_CONVERSATION_CHARS),
        str(LLM_PROMPT_CHARS),
        str(LLM_MAX_TOKENS),
        str(config.gate_jev_timeout_s),
        str(LLM_TIMEOUT_S),
        str(arm.max_in_flight),
        str(arm.deadline_s),
    ]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:12]


def _detached(args: dict[str, Any]) -> dict[str, Any]:
    """A copy the call cannot change once it runs: a tool may rewrite its own
    nested arguments in place before the judges read them. Through JSON, as
    the judges' prompt shows the arguments."""
    return json.loads(json.dumps(args, default=str))


def _block_facts(subject: Subject | None) -> BlockFacts | None:
    """What the block the call runs declares it does, as offline read it: the
    block's own declaration, not one derived from the inputs."""
    if subject is None or not subject.key.startswith("block:"):
        return None
    block = get_block_definition(subject.key.removeprefix("block:"))
    if block is None or block.effect is None:
        return None
    return BlockFacts(class_name=type(block).__name__, effect=block.effect)
