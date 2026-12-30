"""What starts a task: a tool call and its answer, read from the chat's saved
rows after a turn (``detect_signals``) or as the turn streams them
(``early.py``, through ``signal_of``).

Pure functions, with no database and no flag. The SDK engine's ``TodoWrite``
never runs our tool, so the rows both engines save, and the stream the
processor relays, are the places every signal shows up. A signal is a tool
call with an answer proving it went through:

1. ``TodoWrite`` (its items become the steps);
2. ``schedule_routine`` switching a routine on (never a team expert's: that
   routine is the team's), or ``schedule_followup`` creating a schedule;
3. a wait on the customer: an approval card, an open question, a sign-in,
   a new hire's opening question card (``expert_onboarding``);
4. ``handoff_to_expert`` (the work moves to the child chat for good) or
   ``delegate_to_expert`` (the work is the teammate's task in their thread,
   with a pointer here), whether or not the teammate answered within the
   wait. Work sent to a thread this chat opened before is left to that
   thread to key.

The fifth, a starter task or a tracked chat, is an explicit call
(``starter.py``), not a row.
"""

from collections.abc import Mapping, Sequence
from typing import Any

from prisma.enums import ExpertTaskOrigin
from pydantic import BaseModel, Field

from backend.copilot.expert_kickoff import is_expert_kickoff_message
from backend.copilot.hidden_rows import is_hidden_from_model
from backend.copilot.model import ChatMessage
from backend.copilot.service import strip_injected_context_for_display
from backend.copilot.tasks.rows import SIGN_IN_TYPES, ToolCall, tool_calls
from backend.copilot.tasks.words import GETTING_STARTED
from backend.data.expert_task_models import (
    ExpertTaskLinkDraft,
    ExpertTaskStep,
    ExpertTaskStepState,
)

TODO_TOOL = "TodoWrite"
HANDOFF_TOOL = "handoff_to_expert"
DELEGATE_TOOL = "delegate_to_expert"
ROUTINE_TOOL = "schedule_routine"
FOLLOWUP_TOOL = "schedule_followup"
FILE_TOOL = "write_workspace_file"
# A new hire's opening question card: its answer is a card of this type.
ONBOARDING_TOOL = "expert_onboarding"
ONBOARDING_TYPE = "expert_onboarding"
APPROVAL_TYPE = "approval_required"
QUESTION_TYPE = "agent_builder_clarification_needed"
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
# The user-row metadata key of an answer picked on Home
# (``api/features/tasks/answer.py``): the person's own answer, sent for them
# to the chat, so the keeper counts where it was given.
HOME_ANSWER_KEY = "home_answer"
# A delegation that reached the teammate: still going, waiting for a slot,
# possibly sent, or already answered within the wait. One that errored or was
# cancelled gave nothing.
_DELEGATION_GIVEN = frozenset({"running", "queued", "unconfirmed", "completed"})


class TaskSignal(BaseModel):
    """One recorded thing that starts a task, or updates the open one."""

    origin: ExpertTaskOrigin
    origin_ref: str
    sequence: int
    steps: list[ExpertTaskStep] = Field(default_factory=list)
    link: ExpertTaskLinkDraft | None = None
    child_session_id: str | None = None
    """Set for work given to another Expert (a handoff or a delegation): the
    chat the work lives in, which holds its task."""
    prompt: str = ""
    """The work as it was handed over, for the new task's title."""
    title: str = ""
    """The new task's title when no typed row came before the signal."""


def detect_signals(
    rows: Sequence[ChatMessage], *, question_open: bool, team_expert: bool = False
) -> list[TaskSignal]:
    """Every signal in *rows*, in the order the calls were made; *team_expert*
    as ``signal_of`` takes it."""
    return [
        signal
        for call in tool_calls(rows)
        if call.went_through
        and (signal := signal_of(call, question_open, team_expert=team_expert))
        is not None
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


def handoff_ref(from_session_id: str, at: int | None = None) -> str:
    """The key of the task work from *from_session_id* starts in the chat it
    was given to. The first work a chat gives is keyed by that chat alone, so
    the giving chat and the receiving one can both work it out and either
    creates it once; later work sent to the same chat is keyed by the
    sequence of the row that brought it (*at*), which only the receiving
    chat knows."""
    if at is None:
        return f"handoff:{from_session_id}"
    return f"handoff:{from_session_id}:{at}"


def turn_ref(turn_id: str) -> str:
    """The key of the task a turn starts in its own chat. The start during the
    reply and the keeper after it both key it so, so whichever writes second
    finds the first's task, whatever order the calls streamed or saved in."""
    return f"turn:{turn_id}"


def signal_of(
    call: ToolCall, question_open: bool, *, team_expert: bool = False
) -> TaskSignal | None:
    """What *call*, which went through, starts or ties, if anything. In a chat
    with a team's expert (*team_expert*) a routine switched on is the team's,
    run in a new chat each time on whoever is responsible, so it is no repeat
    of the person's."""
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
    scheduled = _schedule_link(call, team_expert=team_expert)
    if scheduled is not None:
        return _signal(ExpertTaskOrigin.SCHEDULE, call, scheduled)
    approval = _approval_link(call, kind, result)
    if approval is not None:
        return _signal(ExpertTaskOrigin.WAITING, call, approval)
    if kind in SIGN_IN_TYPES or (kind == QUESTION_TYPE and question_open):
        return _signal(ExpertTaskOrigin.WAITING, call, None)
    if call.answered(ONBOARDING_TOOL, ONBOARDING_TYPE):
        # The card leaves no open question on the chat; it waits all the same.
        signal = _signal(ExpertTaskOrigin.WAITING, call, None)
        return signal.model_copy(update={"title": GETTING_STARTED})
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
    if status not in _DELEGATION_GIVEN or _continues_a_thread(call):
        return None
    return TaskSignal(**base, child_session_id=child)


def _continues_a_thread(call: ToolCall) -> bool:
    """A delegation sent to a thread this chat opened before: only that
    thread knows which of its rows the new work is, so it keys the task."""
    resumed = call.args.get("delegated_session_id")
    return isinstance(resumed, str) and bool(resumed.strip())


def _schedule_link(call: ToolCall, *, team_expert: bool) -> ExpertTaskLinkDraft | None:
    result = call.result or {}
    if not team_expert and call.answered(ROUTINE_TOOL, "routine"):
        routine = result.get("routine")
        if isinstance(routine, Mapping) and routine.get("enabled") is True:
            routine_id = routine.get("id")
            expert_id = result.get("expert_id")
            if isinstance(routine_id, str) and routine_id:
                return ExpertTaskLinkDraft(
                    kind="routine",
                    ref_id=routine_id,
                    # Whose routine: the keeper reads it back through its owner.
                    data={
                        "expert_id": expert_id if isinstance(expert_id, str) else None
                    },
                )
    if call.answered(FOLLOWUP_TOOL, "schedule_created"):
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
        data={"tool": tool, "headline": headline, "sequence": call.sequence},
    )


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
