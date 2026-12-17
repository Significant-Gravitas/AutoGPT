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
import logging
import time
from typing import Any, Awaitable, Callable, Literal

from prometheus_client import Counter
from pydantic import BaseModel, ConfigDict

from backend.blocks import get_block
from backend.copilot.config import ChatConfig
from backend.copilot.legacy_first_turn_memory import without_stored_first_turn_memory
from backend.copilot.model import ChatMessage, ChatSession
from backend.copilot.tracking import SOURCE
from backend.util import posthog_client
from backend.util.posthog_events import PostHogEvent

from . import held
from .action_shadow import Inputs, chat_unit, subject_kind
from .arms.prompt import (
    TRANSCRIPT_ROWS,
    ArmCall,
    BlockFacts,
    Row,
    assistant_rows,
    user_text,
)
from .arms.rubric import RUBRIC_SHA256
from .arms.stages import JEV_CONVERSATION_CHARS, LLM_CONVERSATION_CHARS, LLM_EFFORT
from .arms.tuned import LLM_PROMPT_CHARS, judge_sonnet, judge_tuned
from .arms.verdict import ArmVerdict
from .policy import POLICY_VERSION, Effect, effect_for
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


def snapshot(session: ChatSession, tool_call_id: str) -> Snapshot | None:
    """A copy of the chat rows before the call, for a chat some judge samples;
    None for any other. Taken before the call runs, from memory, and never
    raises: a failed copy is recorded as the judges' failure, not the gate's."""
    if not sampled_arms(session.session_id):
        return None
    try:
        return Snapshot(rows=_rows_before(session.messages, tool_call_id))
    except Exception:
        logger.warning("Shadow judges could not copy the chat", exc_info=True)
        return Snapshot(rows=None)


def arm_call(
    snapshot: Snapshot | None,
    *,
    tool_name: str,
    args: dict[str, Any],
    user_messages: list[str],
    subject: Subject | None,
    effect: Effect,
    files: dict[str, str | None] | None,
) -> tuple[ArmCall | None, bool]:
    """What the judges decide on, and whether their inputs failed. No judge
    gets a call no mode gates; ``args`` are the call's as the gate's own judge
    reads them."""
    if snapshot is None or effect is Effect.UNGATED:
        return None, False
    if snapshot.rows is None:
        return None, True
    call = ArmCall(
        tool_name=tool_name,
        args=args,
        user_messages=tuple(user_messages),
        rows=snapshot.rows,
        block=_block_facts(subject),
        unreadable=tuple(path for path, text in (files or {}).items() if text is None),
    )
    return call, False


def launch(user_id: str, read: Inputs | None, event: dict[str, Any]) -> None:
    """Start each sampled judge on the call in the background, or record why it
    cannot judge it. ``event`` is the gate's shadow event's own fields."""
    for arm, rate in sampled_arms(event["chat_session_id"]):
        if read is None or read.arms_failed:
            _record(user_id, arm, rate, event, read, _failed("inputs_failed"), 0)
        elif read.arm_call is None:
            continue
        elif len(_in_flight[arm.name]) >= arm.max_in_flight:
            SKIPPED.labels(arm=arm.name).inc()
            _record(user_id, arm, rate, event, read, _failed("skipped_in_flight"), 0)
        else:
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


def _failed(
    reason: Literal["timeout", "skipped_in_flight", "inputs_failed", "judge_failed"],
) -> ArmVerdict:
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
            "files_n": len(read.files or {}) if read else 0,
            **verdict.model_dump(),
            "latency_ms": latency_ms,
        },
        source=SOURCE,
    )


@functools.cache
def arm_version(name: str) -> str:
    """Changes with anything that changes what the judge decides."""
    arm = ARMS[name]
    parts = [
        name,
        RUBRIC_SHA256,
        config.gate_tuned_jev_model,
        config.gate_tuned_llm_model,
        LLM_EFFORT,
        str(JEV_CONVERSATION_CHARS),
        str(LLM_CONVERSATION_CHARS),
        str(LLM_PROMPT_CHARS),
        str(arm.max_in_flight),
        str(arm.deadline_s),
    ]
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()[:12]


def _block_facts(subject: Subject | None) -> BlockFacts | None:
    """What the block the call runs declares it does, as offline read it: the
    block's own declaration, not one derived from the inputs."""
    if subject is None or not subject.key.startswith("block:"):
        return None
    block = get_block(subject.key.removeprefix("block:"))
    if block is None or block.effect is None:
        return None
    return BlockFacts(class_name=type(block).__name__, effect=block.effect)


def _rows_before(messages: list[ChatMessage], tool_call_id: str) -> tuple[Row, ...]:
    """The last ``TRANSCRIPT_ROWS`` messages before the one making the call,
    copied as rows: what the user typed and what the assistant wrote and
    called. Tool results are left out, as the judges never read them."""
    # Deferred: copilot.service imports the tool registry, which imports the gate.
    from backend.copilot.service import strip_injected_context_for_display

    messages = without_stored_first_turn_memory(messages)
    end = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if _makes_call(messages[index], tool_call_id)
        ),
        len(messages),
    )
    rows: list[Row] = []
    for message in messages[max(0, end - TRANSCRIPT_ROWS) : end]:
        if message.role == "assistant":
            rows.extend(assistant_rows(message.content, message.tool_calls))
        elif (
            message.role == "user"
            and message.content
            and not held.is_answer_row(message)
        ):
            typed = strip_injected_context_for_display(message.content)
            if typed.strip():
                rows.append(Row(role="user", text=user_text(typed)))
    return tuple(rows)


def _makes_call(message: ChatMessage, tool_call_id: str) -> bool:
    return bool(tool_call_id) and any(
        call.get("id") == tool_call_id for call in message.tool_calls or []
    )
