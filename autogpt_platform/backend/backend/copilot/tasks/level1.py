"""Level 1 of the keeper: a task's status from saved facts, no model.

Rules, first match wins (DESIGN section 4):

1. the chat was archived (expert reset) -> CANCELLED;
2. a question is open, an approval of the task waits, or a sign-in is asked
   for -> NEEDS_YOU. The question comes first: answered approvals wait behind
   it, so it is the one thing the customer is asked;
3. an approved action "may have run" and the customer has not written in
   the chat since (``result.to_check``, kept across runs) -> NEEDS_YOU,
   never DONE by a guess;
4. the turn failed (not a Stop), or an approved action failed -> STUCK (never
   DONE, whatever the to-do list says), and the step in progress is marked
   failed;
5. the turn paused for budget -> NEEDS_YOU, naming the pause;
6. a linked routine or follow-up is still set to run -> SCHEDULED (when
   that check fails, a SCHEDULED task stays so and no other task finishes);
7. every step done and nothing open or scheduled -> DONE;
8. otherwise WORKING ("is it finished?" is level 2's to answer).

With nothing new in the chat, nothing changes: a second run of the same turn
writes nothing. Steps take the Expert's to-do ticks forward only. An open
task's standing line is always the plain one for its record as decided
(``words.fallback_standing``), from its first turn on, so a card never shows
a line from before a change; a closed task has none.

Entering a status logs ``status_changed``; a task that needs the person and
is asked something new logs ``needs_you`` again, so the new ask has a date
too: an approval parked this run (saved with its review ids), a question
asked in a run the person wrote in, or another kind of ask. Fewer approvals
left to answer asks nothing new and logs nothing.
"""

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel, Field

from backend.copilot.tasks.facts import HeldAnswer, RowFacts, TaskFacts
from backend.copilot.tasks.signals import merge_steps
from backend.copilot.tasks.words import fallback_standing
from backend.data.expert_task_models import (
    OPEN_STATUSES,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskEventKind,
    ExpertTaskResult,
    ExpertTaskStep,
)

S = ExpertTaskStatus
PAUSED = "Paused. Pick it up in chat."
QUESTION = "Your answer"
SIGN_IN = "You to connect an account"
# The event a status writes besides ``status_changed``.
_ENTERED: dict[ExpertTaskStatus, ExpertTaskEventKind] = {
    S.NEEDS_YOU: "needs_you",
    S.DONE: "finished",
    S.STUCK: "stuck",
    S.CANCELLED: "cancelled",
}
_CLOSED = frozenset({S.DONE, S.CANCELLED})


class Level1Decision(BaseModel):
    """What the facts make of the task."""

    status: ExpertTaskStatus
    reason: str
    waiting_on: str | None = None
    steps: list[ExpertTaskStep]
    result: ExpertTaskResult | None = None
    answered: list[HeldAnswer] = Field(default_factory=list)


class LinkState(BaseModel):
    """An approval link's new state, from an answer that reached the chat."""

    review_id: str
    tool_call_id: str
    state: str


def derive(facts: TaskFacts) -> Level1Decision | None:
    """The task as the facts have it; None when nothing new happened."""
    if facts.archived:
        return Level1Decision(
            status=S.CANCELLED,
            reason="archived",
            steps=facts.steps,
            result=facts.result,
        )
    rows = facts.rows
    if not rows.fresh:
        return None
    steps = (
        merge_steps(facts.steps, rows.latest_todo)
        if rows.latest_todo is not None
        else list(facts.steps)
    )
    result = _result(facts.result, rows)
    status, reason, waiting_on = _status(facts, steps, result)
    if status == S.STUCK:
        steps = [
            (
                step.model_copy(update={"state": "failed"})
                if step.state == "doing"
                else step
            )
            for step in steps
        ]
    return Level1Decision(
        status=status,
        reason=reason,
        waiting_on=waiting_on,
        steps=steps,
        result=result,
        answered=rows.held,
    )


def task_changes(
    facts: TaskFacts,
    decision: Level1Decision,
    *,
    turn_id: str | None,
    last_sequence: int,
    now: datetime,
) -> tuple[ExpertTaskChanges, list[ExpertTaskEventDraft]]:
    """The one write *decision* makes on the task, and its events."""
    fields: dict[str, Any] = {"last_sequence": last_sequence, "last_turn_at": now}
    clear: set[str] = set()
    events = _status_events(facts, decision, fields, turn_id, now)
    _set_lines(facts, decision, fields, clear)
    if decision.steps != facts.steps:
        fields["steps"] = decision.steps
        done = sum(step.state == "done" for step in decision.steps)
        events.append(
            _event("step_changed", turn_id, done=done, total=len(decision.steps))
        )
    if decision.result != facts.result:
        fields["result"] = decision.result
    events += [
        _event("answered", turn_id, outcome=a.outcome, tool=a.tool_name)
        for a in decision.answered
    ]
    if events:
        events.append(
            ExpertTaskEventDraft(
                kind="keeper_decision",
                level=1,
                turn_id=turn_id,
                data={"status": decision.status.value, "reason": decision.reason},
            )
        )
    return ExpertTaskChanges.model_validate(fields | {"clear": clear}), events


def link_states(decision: Level1Decision) -> list[LinkState]:
    return [
        LinkState(
            review_id=a.review_id, tool_call_id=a.tool_call_id, state=_link_state(a)
        )
        for a in decision.answered
        if a.review_id
    ]


def _status(
    facts: TaskFacts, steps: Sequence[ExpertTaskStep], result: ExpertTaskResult | None
) -> tuple[ExpertTaskStatus, str, str | None]:
    to_check = result.to_check if result is not None else 0
    failed = any(_link_state(a) == "failed" for a in facts.rows.held)
    if facts.question_open:
        return S.NEEDS_YOU, "question", QUESTION
    if facts.waiting_approvals:
        n = facts.waiting_approvals
        return S.NEEDS_YOU, "approval", f"Your OK on {n} action{'s' * (n != 1)}"
    if facts.rows.sign_in_needed:
        return S.NEEDS_YOU, "sign_in", SIGN_IN
    if to_check:
        return S.NEEDS_YOU, "unconfirmed", f"Can't confirm {to_check}. Please check."
    if facts.outcome == "failed":
        return S.STUCK, "failed", None
    if failed:
        return S.STUCK, "action_failed", None
    if facts.paused:
        return S.NEEDS_YOU, "paused", facts.rows.pause or PAUSED
    if facts.scheduled or (facts.scheduled is None and facts.status == S.SCHEDULED):
        return S.SCHEDULED, "scheduled", None
    if facts.scheduled is None:
        return S.WORKING, "schedule_unknown", None
    if steps and all(step.state == "done" for step in steps):
        return S.DONE, "all_steps_done", None
    return S.WORKING, "working", None


def _set_lines(
    facts: TaskFacts,
    decision: Level1Decision,
    fields: dict[str, Any],
    clear: set[str],
) -> None:
    """What the task waits on, and the plain standing line for the task as
    decided: an open task's always matches its record, from its first turn
    on, and a closed task has none. No other level writes one."""
    standing = None
    if decision.status in OPEN_STATUSES:
        standing = fallback_standing(
            decision.steps, decision.status, decision.waiting_on
        )
    _set_line("waiting_on", decision.waiting_on, facts.waiting_on, fields, clear)
    _set_line("standing", standing, facts.standing, fields, clear)


def _set_line(
    name: str,
    line: str | None,
    stored: str | None,
    fields: dict[str, Any],
    clear: set[str],
) -> None:
    if (line or None) == stored:
        return
    if line:
        fields[name] = line
    else:
        clear.add(name)


def _status_events(
    facts: TaskFacts,
    decision: Level1Decision,
    fields: dict[str, Any],
    turn_id: str | None,
    now: datetime,
) -> list[ExpertTaskEventDraft]:
    if decision.status == facts.status:
        return _new_ask_events(facts, decision, turn_id)
    fields["status"] = decision.status
    if decision.status in _CLOSED:
        fields["finished_at"] = now
    events = [
        _event(
            "status_changed",
            turn_id,
            **{
                "from": facts.status.value,
                "to": decision.status.value,
                "reason": decision.reason,
            },
        )
    ]
    entered = _ENTERED.get(decision.status)
    if entered is not None:
        events.append(
            _event(
                entered,
                turn_id,
                waiting_on=decision.waiting_on,
                review_ids=_cards(facts, decision),
            )
        )
    return events


def _new_ask_events(
    facts: TaskFacts, decision: Level1Decision, turn_id: str | None
) -> list[ExpertTaskEventDraft]:
    """A task that still needs the person and is asked something new is
    logged as needing them again: the event dates the new ask, as entering
    the status dates the first one."""
    if decision.status != S.NEEDS_YOU or not _asked_anew(facts, decision):
        return []
    return [
        _event(
            "needs_you",
            turn_id,
            waiting_on=decision.waiting_on,
            review_ids=_cards(facts, decision),
        )
    ]


def _asked_anew(facts: TaskFacts, decision: Level1Decision) -> bool:
    """Whether the ask holds something the one before did not. Approvals
    come first, so one waiting now that was not parked this run was waiting
    before: fewer left is not new. A question is new when asked in a run the
    person wrote in, or when the ask before was not a question (an approval
    hid it until now). Any other ask, when its words change."""
    if decision.reason == "approval":
        return facts.new_approvals > 0
    if decision.reason == "question":
        return facts.rows.question_asked or facts.waiting_on != QUESTION
    return decision.waiting_on != facts.waiting_on


def _cards(facts: TaskFacts, decision: Level1Decision) -> list[str] | None:
    """The approval cards an ask is opened for, saved on its ``needs_you``:
    once none of them waits and the task is back where its last email left
    it, Otto's email does not tell the ask."""
    if decision.reason != "approval" or not facts.new_review_ids:
        return None
    return facts.new_review_ids


def _result(before: ExpertTaskResult | None, rows: RowFacts) -> ExpertTaskResult | None:
    wrote = rows.customer_wrote_at
    checked = wrote is not None and before is not None and before.to_check > 0
    if not rows.held and not rows.files and not checked:
        return before
    result = (before or ExpertTaskResult()).model_copy(deep=True)
    if wrote is not None:
        # They wrote after it: they know, and the task no longer waits on it.
        result.to_check = 0
    for answer in rows.held:
        state = _link_state(answer)
        if state == "approved":
            result.sent += 1
        elif state == "failed":
            result.failed += 1
        elif state == "rejected":
            result.not_sent += 1
        elif state == "unknown":
            result.unconfirmed += 1
            result.to_check += wrote is None or answer.sequence > wrote
    known = {file.id for file in result.files}
    result.files += [file for file in rows.files if file.id not in known]
    return result


def _link_state(answer: HeldAnswer) -> str:
    if answer.outcome == "approved" and answer.succeeded is False:
        return "failed"
    return answer.outcome


def _event(
    kind: ExpertTaskEventKind, turn_id: str | None, **data: Any
) -> ExpertTaskEventDraft:
    return ExpertTaskEventDraft(
        kind=kind,
        turn_id=turn_id,
        data={key: value for key, value in data.items() if value is not None},
    )
