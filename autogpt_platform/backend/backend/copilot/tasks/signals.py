"""What starts a task, read from the chat's saved rows after a turn.

Pure functions over ``ChatMessage`` rows, with no database and no flag. The
SDK engine's ``TodoWrite`` never runs our tool, so the rows both engines save
are the one place every signal shows up. A signal is a tool call with a saved
answer proving it went through:

1. ``TodoWrite`` (its items become the steps);
2. ``schedule_routine`` switching a routine on, or ``schedule_followup``
   creating a schedule;
3. a wait on the customer: an approval card, an open question, a sign-in;
4. ``handoff_to_expert`` (the work moves to the child chat) or
   ``delegate_to_expert`` (the work stays here, linked to the child chat).

The fifth, a starter task or a tracked chat, is an explicit call
(``starter.py``), not a row.
"""

import json
from collections.abc import Mapping, Sequence
from typing import Any

from prisma.enums import ExpertTaskOrigin
from pydantic import BaseModel, Field

from backend.copilot.expert_kickoff import is_expert_kickoff_message
from backend.copilot.hidden_rows import is_hidden_from_model
from backend.copilot.model import ChatMessage
from backend.copilot.service import strip_injected_context_for_display
from backend.data.expert_task_models import (
    ExpertTaskLinkDraft,
    ExpertTaskStep,
    ExpertTaskStepState,
)

TODO_TOOL = "TodoWrite"
HANDOFF_TOOL = "handoff_to_expert"
DELEGATE_TOOL = "delegate_to_expert"
APPROVAL_TYPE = "approval_required"
QUESTION_TYPE = "agent_builder_clarification_needed"
# Every result whose tool leaves a question open on the chat (pending_question).
QUESTION_TYPES = frozenset({QUESTION_TYPE, "credential_grant_requested"})
SIGN_IN_TYPES = frozenset({"need_login", "setup_requirements"})
FILE_WRITTEN_TYPE = "workspace_file_written"

_TODO_STATES: dict[str, ExpertTaskStepState] = {
    "pending": "todo",
    "in_progress": "doing",
    "completed": "done",
}
# How far along each state is; a tick never moves a step back.
_PROGRESS: dict[ExpertTaskStepState, int] = {
    "todo": 0,
    "doing": 1,
    "failed": 1,
    "done": 2,
}
# User rows the platform writes (gate/held.py ``is_answer_row``): an answered
# approval's wake and its results, and a background task's follow-up.
_ANSWER_KEYS = ("held_calls_answered", "held_call")
# A delegation whose child chat holds no work now did not hand anything over.
_DELEGATION_DROPPED = frozenset({"error", "cancelled"})


class ToolCall(BaseModel):
    """One tool call from an assistant row, with its saved answer."""

    call_id: str
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    sequence: int
    answer: str | None = None
    """The tool row's text; None when no answer was saved."""
    result: dict[str, Any] | None = None
    """The answer parsed as a JSON object, when it is one."""

    @property
    def result_type(self) -> str:
        kind = (self.result or {}).get("type")
        return kind if isinstance(kind, str) else ""

    @property
    def went_through(self) -> bool:
        """An answer was saved and it is not an error."""
        if self.answer is None:
            return False
        if self.result is None:
            return "<tool_use_error>" not in self.answer
        kind = self.result_type
        return kind != "error" and not kind.endswith("_error")


class TaskSignal(BaseModel):
    """One recorded thing that starts a task, or updates the open one."""

    origin: ExpertTaskOrigin
    origin_ref: str
    sequence: int
    steps: list[ExpertTaskStep] = Field(default_factory=list)
    link: ExpertTaskLinkDraft | None = None
    child_session_id: str | None = None
    """Set for a handoff: the chat the work now lives in."""
    prompt: str = ""
    """The work as it was handed over, for the new task's title."""


def detect_signals(
    rows: Sequence[ChatMessage], *, question_open: bool
) -> list[TaskSignal]:
    """Every signal in *rows*, in the order the calls were made."""
    return [
        signal
        for call in tool_calls(rows)
        if call.went_through and (signal := _signal_of(call, question_open)) is not None
    ]


def tool_calls(rows: Sequence[ChatMessage]) -> list[ToolCall]:
    """The tool calls made in *rows*, each with its answer when it was saved."""
    answers = {
        row.tool_call_id: row.content or ""
        for row in rows
        if row.role == "tool" and row.tool_call_id
    }
    return [
        _tool_call(raw, row.sequence or 0, answers)
        for row in rows
        if row.role == "assistant" and row.tool_calls
        for raw in row.tool_calls
        if raw.get("id")
    ]


def latest_todo(calls: Sequence[ToolCall]) -> list[ExpertTaskStep] | None:
    """The steps of the newest to-do list that went through, if any."""
    for call in reversed(calls):
        if call.name == TODO_TOOL and call.went_through:
            return todo_steps(call.args)
    return None


def todo_steps(args: Mapping[str, Any]) -> list[ExpertTaskStep]:
    items = args.get("todos")
    if not isinstance(items, list):
        return []
    return [
        ExpertTaskStep(
            name=item["content"].strip(),
            state=_TODO_STATES.get(str(item.get("status")), "todo"),
        )
        for item in items
        if isinstance(item, Mapping)
        and isinstance(item.get("content"), str)
        and item["content"].strip()
    ]


def merge_steps(
    current: Sequence[ExpertTaskStep], latest: Sequence[ExpertTaskStep]
) -> list[ExpertTaskStep]:
    """*latest*'s names in its order, each keeping the tick of the step of the
    same name in *current* when that one is further along."""
    unmatched = list(current)
    merged = []
    for step in latest:
        before = next((s for s in unmatched if s.name == step.name), None)
        if before is not None:
            unmatched.remove(before)
        merged.append(ExpertTaskStep(name=step.name, state=_ahead(before, step)))
    return merged


def start_message(rows: Sequence[ChatMessage], at_sequence: int) -> ChatMessage | None:
    """The newest row the customer typed at or before *at_sequence*."""
    for row in reversed(rows):
        if (row.sequence or 0) <= at_sequence and is_typed_by_customer(row):
            return row
    return None


def is_typed_by_customer(row: ChatMessage) -> bool:
    """A user row the customer wrote, not one the platform wrote for them."""
    if row.role != "user" or not (row.content or "").strip():
        return False
    metadata = row.metadata or {}
    return not (
        any(key in metadata for key in _ANSWER_KEYS)
        or metadata.get("background_task_stage") == "followup"
        or is_hidden_from_model(metadata)
        or is_expert_kickoff_message(row)
    )


def ask_text(row: ChatMessage) -> str:
    """What the customer asked in *row*, without the context the server put
    in front of it."""
    return strip_injected_context_for_display(row.content or "").strip()


def handoff_ref(from_session_id: str) -> str:
    """The key of the task a handoff from *from_session_id* starts in the
    child chat; both chats can work it out, so either side creates it once."""
    return f"handoff:{from_session_id}"


def _signal_of(call: ToolCall, question_open: bool) -> TaskSignal | None:
    if call.name == TODO_TOOL:
        return TaskSignal(
            origin=ExpertTaskOrigin.TODO_LIST,
            origin_ref=call.call_id,
            sequence=call.sequence,
            steps=todo_steps(call.args),
        )
    if call.name in (HANDOFF_TOOL, DELEGATE_TOOL):
        return _handoff_signal(call)
    kind = call.result_type
    result = call.result or {}
    scheduled = _schedule_link(kind, result)
    if scheduled is not None:
        return _signal(ExpertTaskOrigin.SCHEDULE, call, scheduled)
    approval = _approval_link(call, kind, result)
    if approval is not None:
        return _signal(ExpertTaskOrigin.WAITING, call, approval)
    if kind in SIGN_IN_TYPES or (kind == QUESTION_TYPE and question_open):
        return _signal(ExpertTaskOrigin.WAITING, call, None)
    return None


def _signal(
    origin: ExpertTaskOrigin, call: ToolCall, link: ExpertTaskLinkDraft | None
) -> TaskSignal:
    return TaskSignal(
        origin=origin, origin_ref=call.call_id, sequence=call.sequence, link=link
    )


def _handoff_signal(call: ToolCall) -> TaskSignal | None:
    result = call.result or {}
    child = result.get("sub_session_id")
    status = result.get("status")
    if not isinstance(child, str) or not child:
        return None
    prompt = call.args.get("prompt")
    base = {
        "origin": ExpertTaskOrigin.HANDOFF,
        "origin_ref": call.call_id,
        "sequence": call.sequence,
        "prompt": prompt.strip() if isinstance(prompt, str) else "",
    }
    if call.name == HANDOFF_TOOL:
        if status != "transferred":
            return None
        return TaskSignal(**base, child_session_id=child)
    if status in _DELEGATION_DROPPED:
        return None
    return TaskSignal(**base, link=ExpertTaskLinkDraft(kind="child_chat", ref_id=child))


def _schedule_link(kind: str, result: Mapping[str, Any]) -> ExpertTaskLinkDraft | None:
    if kind == "routine":
        routine = result.get("routine")
        if isinstance(routine, Mapping) and routine.get("enabled") is True:
            routine_id = routine.get("id")
            if isinstance(routine_id, str) and routine_id:
                return ExpertTaskLinkDraft(kind="routine", ref_id=routine_id)
    if kind == "schedule_created":
        schedule_id = result.get("schedule_id")
        if isinstance(schedule_id, str) and schedule_id:
            return ExpertTaskLinkDraft(kind="followup", ref_id=schedule_id)
    return None


def _approval_link(
    call: ToolCall, kind: str, result: Mapping[str, Any]
) -> ExpertTaskLinkDraft | None:
    review_id = result.get("review_id")
    if kind != APPROVAL_TYPE or not isinstance(review_id, str) or not review_id:
        return None
    tool = result.get("tool_name") or call.name
    headline = " ".join(
        str(part).strip()
        for part in (result.get("ask"), result.get("object"))
        if isinstance(part, str) and part.strip()
    )
    return ExpertTaskLinkDraft(
        kind="approval",
        ref_id=review_id,
        tool_call_id=call.call_id,
        state="waiting",
        data={"tool": tool, "headline": headline},
    )


def _tool_call(
    raw: Mapping[str, Any], sequence: int, answers: Mapping[str, str]
) -> ToolCall:
    call_id = str(raw["id"])
    function = raw.get("function")
    source = function if isinstance(function, Mapping) else raw
    answer = answers.get(call_id)
    return ToolCall(
        call_id=call_id,
        name=str(source.get("name") or "").strip(),
        args=_json_object(source.get("arguments", source.get("input"))) or {},
        sequence=sequence,
        answer=answer,
        result=_json_object(answer),
    )


def _json_object(value: Any) -> dict[str, Any] | None:
    if isinstance(value, Mapping):
        return dict(value)
    if not isinstance(value, str) or not value.lstrip().startswith("{"):
        return None
    try:
        parsed = json.loads(value)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _ahead(
    before: ExpertTaskStep | None, latest: ExpertTaskStep
) -> ExpertTaskStepState:
    if before is None:
        return latest.state
    if _PROGRESS[latest.state] > _PROGRESS[before.state]:
        return latest.state
    if _PROGRESS[latest.state] == _PROGRESS[before.state] and latest.state != "todo":
        return latest.state
    return before.state
