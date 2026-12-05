"""What the keeper reads about one task: one packet, the same size for a
3-step task and a 300-step one.

Three parts, each capped (``packet_fit.py``), built from rows the keeper
already read, never from another read of the chat:

1. the record: title, status, the standing line written last turn, and a
   window of steps (the one in progress and the next few; finished steps
   collapse to a count);
2. the latest messages: the customer's last ask and the last few messages,
   each trimmed;
3. this turn's actions, one short line each: what was called, what came back.

Over a cap the oldest and the finished go first; the newest message and the
step in progress are never trimmed away. Tool arguments and outputs, file
contents and anything shaped like a secret never go in. Jev (level 2) and the
small model (level 3) read the same packet, so both judge the same facts.
"""

import re
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from backend.copilot.config import ChatConfig
from backend.copilot.model import ChatMessage
from backend.copilot.tasks.card_number import withhold_card_numbers
from backend.copilot.tasks.packet_fit import (
    PacketMessage,
    PacketRecord,
    PacketStep,
    TurnPart,
    fit_record,
    fit_turn,
    render_record,
    render_turn,
)
from backend.copilot.tasks.secret_shape import (
    holds_private_key,
    looks_secret,
    looks_secret_across,
    splits_a_named_value,
)
from backend.copilot.tasks.signals import (
    APPROVAL_TYPE,
    FILE_WRITTEN_TYPE,
    QUESTION_TYPE,
    SIGN_IN_TYPES,
    TODO_TOOL,
    ToolCall,
    ask_text,
    is_typed_by_customer,
    todo_steps,
    tool_calls,
)
from backend.copilot.tasks.words import trim_words
from backend.data.expert_task_models import ExpertTask
from backend.util.url_redaction import redact_urls_in_text

# The newest rows of a read the packet looks at; a keeper read is at most 300.
SCAN_ROWS = 300
FIELD_CHARS = 200
_NAME_CHARS = 60
_DETAIL_CHARS = 100
WITHHELD = "[withheld]"
_CODE_BLOCK = re.compile(r"```.*?(?:```|$)", re.DOTALL)
# Result keys that carry what a tool read or fetched: never read for a detail.
_CONTENT_KEYS = frozenset(
    {"content", "content_base64", "preview", "data", "text", "body", "output"}
)
_DETAIL_KEYS = ("message", "error", "detail")
_HELD_LINES = {
    "approved": "the customer approved {tool}; it ran",
    "failed": "the customer approved {tool}; it failed",
    "rejected": "the customer declined {tool}",
    "expired": "approval for {tool} expired; nothing ran",
    "closed": "approval for {tool} was closed; nothing ran",
    "unknown": "{tool} may have run; it cannot be confirmed",
}


class PacketLimits(BaseModel):
    """The packet's caps, from the chat config."""

    max_bytes: int
    step_window: int
    message_count: int
    message_max_chars: int
    action_max_chars: int

    @classmethod
    def from_config(cls, config: ChatConfig) -> "PacketLimits":
        return cls(
            max_bytes=config.task_keeper_packet_max_bytes,
            step_window=config.task_keeper_step_window,
            message_count=config.task_keeper_message_count,
            message_max_chars=config.task_keeper_message_max_chars,
            action_max_chars=config.task_keeper_action_max_chars,
        )


class TaskPacket(BaseModel):
    """One task and one turn, as the keeper's levels 2 and 3 read them."""

    record: PacketRecord
    turn: TurnPart

    def render(self) -> str:
        return "\n".join(render_record(self.record) + render_turn(self.turn))


def build_packet(
    task: ExpertTask, rows: Sequence[ChatMessage], limits: PacketLimits
) -> TaskPacket:
    """*task*'s packet from *rows*, the keeper's read; the rows after the
    task's reading point are this turn's."""
    return TaskPacket(
        record=fit_record(_record(task, limits), limits.max_bytes),
        turn=build_turn(rows, after_sequence=task.last_sequence, limits=limits),
    )


def build_turn(
    rows: Sequence[ChatMessage], *, after_sequence: int, limits: PacketLimits
) -> TurnPart:
    """The messages and actions part alone: what Jev reads to tell which open
    task a turn was about."""
    tail = list(rows[-SCAN_ROWS:])
    ask, messages = _messages(tail, limits)
    new = [row for row in tail if (row.sequence or 0) > after_sequence]
    turn = TurnPart(ask=ask, messages=messages, actions=_actions(new, limits))
    return fit_turn(turn, limits.max_bytes)


def clean_text(text: str, max_chars: int) -> str:
    """*text* made safe (``_safe_text``) and trimmed to *max_chars*, as every
    text the keeper sends out is. Only a bounded head of it is read; the word
    the bound cuts through is dropped, so no part of a secret is kept unread.
    Control characters and halves of a broken pair are dropped too
    (``trim_words``), so the packet always encodes."""
    bound = max_chars * 4
    if len(text) > bound:
        head = text[:bound].rsplit(None, 1)
        text = head[0] if len(head) > 1 else WITHHELD
    return trim_words(_safe_text(text), max_chars)


def _safe_text(text: str) -> str:
    """*text* on one line, without code blocks, URL credentials, any line
    shaped like a secret (``secret_shape.py``) or card number, which is
    withheld where it stands (``card_number.py``); all of it withheld when it
    holds a private key, or a secret split across its lines. Each line is
    read with its whitespace collapsed, as it is sent out."""
    if holds_private_key(text):
        return WITHHELD
    text = _CODE_BLOCK.sub("[code]", text)
    lines = [" ".join(redact_urls_in_text(line).split()) for line in text.splitlines()]
    kept = _kept_lines([line for line in lines if line])
    if looks_secret_across(kept):
        return WITHHELD
    return withhold_card_numbers(" ".join(kept), WITHHELD)


def _kept_lines(lines: list[str]) -> list[str]:
    """Each line with its card numbers withheld, or WITHHELD for one shaped
    like a secret or one that gives the value for a secret's name the line
    before ends with."""
    return [
        (
            WITHHELD
            if looks_secret(line)
            or (place > 0 and splits_a_named_value(lines[place - 1], line))
            else withhold_card_numbers(line, WITHHELD)
        )
        for place, line in enumerate(lines)
    ]


def _record(task: ExpertTask, limits: PacketLimits) -> PacketRecord:
    numbered = list(enumerate(task.steps, start=1))
    open_steps = [(n, step) for n, step in numbered if step.state != "done"]
    doing = [(n, step) for n, step in open_steps if step.state == "doing"]
    current = (doing or open_steps or [None])[0]
    window = []
    if current is not None:
        after = [(n, step) for n, step in open_steps if n > current[0]]
        window = [current, *after[: limits.step_window]]
    first, last = (window[0][0], window[-1][0]) if window else (0, 0)
    return PacketRecord(
        title=clean_text(task.title, FIELD_CHARS),
        status=task.status,
        standing=_field(task.standing),
        waiting_on=_field(task.waiting_on),
        done=len(numbered) - len(open_steps),
        total=len(numbered),
        window=[
            PacketStep(number=n, name=clean_text(s.name, FIELD_CHARS), state=s.state)
            for n, s in window
        ],
        earlier=sum(n < first for n, _ in open_steps),
        later=sum(n > last for n, _ in open_steps),
    )


def _field(text: str | None) -> str | None:
    return clean_text(text, FIELD_CHARS) if text else None


def _messages(
    rows: Sequence[ChatMessage], limits: PacketLimits
) -> tuple[str | None, list[PacketMessage]]:
    """The last few messages, oldest first, and the customer's last ask when
    it is not one of them. Reads from the newest row back, and stops there."""
    latest: list[PacketMessage] = []
    rest = len(rows)
    while rest and len(latest) < limits.message_count:
        rest -= 1
        if (message := _message(rows[rest], limits)) is not None:
            latest.append(message)
    latest.reverse()
    if any(message.who == "customer" for message in latest):
        return None, latest
    asked = next(
        (row for row in reversed(rows[:rest]) if is_typed_by_customer(row)), None
    )
    ask = _message(asked, limits) if asked is not None else None
    return (ask.text if ask else None), latest


def _message(row: ChatMessage, limits: PacketLimits) -> PacketMessage | None:
    if is_typed_by_customer(row):
        who, text = "customer", ask_text(row)
    elif row.role == "assistant":
        who, text = "expert", row.content or ""
    else:
        return None
    text = clean_text(text, limits.message_max_chars)
    return PacketMessage(who=who, text=text) if text else None


def _actions(rows: Sequence[ChatMessage], limits: PacketLimits) -> list[str]:
    lines = [(call.sequence, _call_line(call)) for call in tool_calls(rows)]
    lines += [
        (row.sequence or 0, line)
        for row in rows
        if (line := _held_line(row)) is not None
    ]
    lines.sort(key=lambda pair: pair[0])
    return [trim_words(line, limits.action_max_chars) for _, line in lines]


def _call_line(call: ToolCall) -> str:
    name = clean_text(call.name, _NAME_CHARS) or "a tool"
    if call.name == TODO_TOOL:
        planned = todo_steps(call.args)
        done = sum(step.state == "done" for step in planned)
        return f"updated the to-do list ({done} of {len(planned)} done)"
    if call.answer is None:
        return f"called {name} -> no answer yet"
    if not call.went_through:
        return f"called {name} -> error{_detail(call.result)}"
    return f"called {name} -> {_came_back(call)}"


def _came_back(call: ToolCall) -> str:
    kind = call.result_type
    result = call.result or {}
    if kind == FILE_WRITTEN_TYPE:
        return f"saved a file: {_file_name(result)}"
    if kind == APPROVAL_TYPE:
        return "waiting for the customer's approval"
    if kind in SIGN_IN_TYPES:
        return "needs the customer to connect an account"
    if kind == QUESTION_TYPE:
        return "asked the customer a question"
    return f"ok{_detail(call.result)}"


def _detail(result: dict[str, Any] | None) -> str:
    """A short message from a JSON result that holds no read contents."""
    if not result or _CONTENT_KEYS & result.keys():
        return ""
    for key in _DETAIL_KEYS:
        value = result.get(key)
        if isinstance(value, str) and (text := clean_text(value, _DETAIL_CHARS)):
            return f": {text}"
    return ""


def _file_name(result: dict[str, Any]) -> str:
    name = result.get("name") or result.get("file_id") or "a file"
    return clean_text(str(name), _NAME_CHARS)


def _held_line(row: ChatMessage) -> str | None:
    """An answered approval's result, from the row the gate writes."""
    held: Any = (row.metadata or {}).get("held_call") if row.role == "user" else None
    if not isinstance(held, dict) or not isinstance(held.get("outcome"), str):
        return None
    outcome = held["outcome"]
    if outcome == "approved" and held.get("succeeded") is False:
        outcome = "failed"
    template = _HELD_LINES.get(outcome)
    tool = clean_text(str(held.get("tool_name") or "an action"), _NAME_CHARS)
    return template.format(tool=tool) if template else None
