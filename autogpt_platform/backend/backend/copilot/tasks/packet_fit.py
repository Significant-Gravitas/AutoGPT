"""The parts of a task's packet (``packet.py``), how each is written out, and
how each is held to its share of the packet's byte cap.

Over a share, a part drops what is oldest or furthest away first: steps at
the end of the window, the oldest messages (the customer's ask, older than
them, is shortened first; a customer's message dropped from the latest is
kept, shortened, as the ask), the oldest actions. Then it shortens what is
left, longest first. The step in progress and the newest
message are shortened, never dropped.
"""

from typing import Literal

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel

from backend.data.expert_task_models import ExpertTaskStepState

# Each part's share of the packet's byte cap; what is left covers the joins.
RECORD_SHARE = 0.30
MESSAGES_SHARE = 0.45
ACTIONS_SHARE = 0.24
# A text is never shortened below this many bytes.
_MIN_TEXT_BYTES = 16
_ELLIPSIS = "…"

S = ExpertTaskStatus
_STATUS_WORDS: dict[ExpertTaskStatus, str] = {
    S.WORKING: "working",
    S.NEEDS_YOU: "needs you",
    S.SCHEDULED: "scheduled",
    S.DONE: "done",
    S.STUCK: "stuck",
    S.CANCELLED: "cancelled",
}
_STEP_WORDS: dict[ExpertTaskStepState, str] = {
    "todo": "to do",
    "doing": "in progress",
    "done": "done",
    "failed": "failed",
}


class PacketStep(BaseModel):
    number: int
    """The step's place in the task's list, from 1."""
    name: str
    state: ExpertTaskStepState


class PacketRecord(BaseModel):
    title: str
    status: ExpertTaskStatus
    standing: str | None
    waiting_on: str | None
    done: int
    total: int
    window: list[PacketStep]
    """The step in progress first, then the next ones not done."""
    earlier: int = 0
    """Steps not done before the one in progress, not shown."""
    later: int
    """Steps not done after the window."""


class PacketMessage(BaseModel):
    who: Literal["customer", "expert"]
    text: str


class TurnPart(BaseModel):
    ask: str | None
    """The customer's last ask, when it is not one of ``messages``."""
    messages: list[PacketMessage]
    """Oldest first; the last one is the newest."""
    actions: list[str]
    earlier: int = 0
    """This turn's actions dropped for the cap, the oldest."""


def render_record(record: PacketRecord) -> list[str]:
    lines = [
        f"Task: {record.title}",
        f"Status: {_STATUS_WORDS[record.status]}",
        f"Where it stood: {record.standing or '(not written yet)'}",
    ]
    if record.waiting_on:
        lines.append(f"Waiting on: {record.waiting_on}")
    if not record.total:
        return [*lines, "Steps: none written"]
    lines.append(f"Steps: {record.done} of {record.total} done")
    if record.earlier:
        n = record.earlier
        lines.append(f"  ({n} earlier step{'s' * (n != 1)} not done)")
    lines += [
        f"  {step.number}. [{_STEP_WORDS[step.state]}] {step.name}"
        for step in record.window
    ]
    if record.later:
        lines.append(f"  and {record.later} more to do after these")
    return lines


def render_turn(turn: TurnPart) -> list[str]:
    return _message_lines(turn) + _action_lines(turn)


def fit_record(record: PacketRecord, max_bytes: int) -> PacketRecord:
    budget = int(max_bytes * RECORD_SHARE)
    record = record.model_copy(deep=True)
    while _size(render_record(record)) > budget and len(record.window) > 1:
        record.window.pop()
        record.later += 1
    while _size(render_record(record)) > budget and _shorten_longest(record):
        pass
    return record


def fit_turn(turn: TurnPart, max_bytes: int) -> TurnPart:
    turn = turn.model_copy(deep=True)
    _fit_messages(turn, int(max_bytes * MESSAGES_SHARE))
    _fit_actions(turn, int(max_bytes * ACTIONS_SHARE))
    return turn


def cut_bytes(text: str, max_bytes: int) -> str:
    """*text* in at most *max_bytes* UTF-8 bytes, marked where it was cut."""
    if len(text.encode()) <= max_bytes:
        return text
    room = max(0, max_bytes - len(_ELLIPSIS.encode()))
    return text.encode()[:room].decode(errors="ignore").rstrip() + _ELLIPSIS


def _message_lines(turn: TurnPart) -> list[str]:
    lines = [f"Customer's last ask: {turn.ask}"] if turn.ask else []
    lines.append("Latest messages:")
    said = [f"  {message.who}: {message.text}" for message in turn.messages]
    return lines + (said or ["  (none)"])


def _action_lines(turn: TurnPart) -> list[str]:
    lines = ["This turn's actions:"]
    if turn.earlier:
        lines.append(f"  ({turn.earlier} earlier ones not shown)")
    return lines + ([f"  - {action}" for action in turn.actions] or ["  (none)"])


def _fit_messages(turn: TurnPart, budget: int) -> None:
    ask_bytes = max(_MIN_TEXT_BYTES, budget // 4)
    if turn.ask and _size(_message_lines(turn)) > budget:
        turn.ask = cut_bytes(turn.ask, ask_bytes)
    while _size(_message_lines(turn)) > budget and len(turn.messages) > 1:
        dropped = turn.messages.pop(0)
        if dropped.who == "customer" and _no_customer(turn.messages):
            turn.ask = cut_bytes(dropped.text, ask_bytes)
    excess = _size(_message_lines(turn)) - budget
    if turn.messages and excess > 0:
        newest = turn.messages[-1]
        room = max(_MIN_TEXT_BYTES, len(newest.text.encode()) - excess)
        newest.text = cut_bytes(newest.text, room)


def _no_customer(messages: list[PacketMessage]) -> bool:
    """The customer's last ask is not among *messages*: it is kept apart."""
    return all(message.who != "customer" for message in messages)


def _fit_actions(turn: TurnPart, budget: int) -> None:
    while _size(_action_lines(turn)) > budget and len(turn.actions) > 1:
        turn.actions.pop(0)
        turn.earlier += 1
    excess = _size(_action_lines(turn)) - budget
    if turn.actions and excess > 0:
        room = max(_MIN_TEXT_BYTES, len(turn.actions[-1].encode()) - excess)
        turn.actions[-1] = cut_bytes(turn.actions[-1], room)


def _shorten_longest(record: PacketRecord) -> bool:
    """Halve the record's longest text; False when all are as short as
    they go."""
    texts = {
        "title": record.title,
        "standing": record.standing or "",
        "waiting_on": record.waiting_on or "",
    }
    if record.window:
        texts["step"] = record.window[0].name
    field, text = max(texts.items(), key=lambda item: len(item[1].encode()))
    size = len(text.encode())
    if size <= _MIN_TEXT_BYTES:
        return False
    shorter = cut_bytes(text, max(_MIN_TEXT_BYTES, size // 2))
    if field == "step":
        record.window[0].name = shorter
    else:
        setattr(record, field, shorter)
    return True


def _size(lines: list[str]) -> int:
    return len("\n".join(lines).encode())
