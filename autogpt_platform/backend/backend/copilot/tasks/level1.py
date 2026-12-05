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
a line from before a change; a closed task has none. Entering a status logs
``status_changed``; the customer writing back to the question a task waited
on logs ``answered`` (kind "question"); a task that needs the person logs
``needs_you`` when it
starts to, when its words change, and when a question or an ask in words is
a new item in the same words (``expert_task_asks``), naming the kind of ask
and the item, which Otto's task email tells once. An entry made while the
task already waited says whether it asks something new (``new_ask``): one of
two cards answered changes the words but asks nothing, so no wait starts.
"""

from collections.abc import Callable, Sequence
from datetime import datetime
from typing import Any

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel, Field

from backend.copilot.tasks.facts import HeldAnswer, TaskFacts
from backend.copilot.tasks.outcomes import link_state, result_after
from backend.copilot.tasks.signals import merge_steps
from backend.copilot.tasks.words import (
    PAUSED,
    QUESTION,
    SIGN_IN,
    approvals_line,
    count_in,
    fallback_standing,
    unconfirmed_line,
)
from backend.data.expert_task_asks import wait_item
from backend.data.expert_task_models import (
    APPROVAL_ASK,
    OPEN_STATUSES,
    QUESTION_ASK,
    WORDS_ASKS,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskEventKind,
    ExpertTaskResult,
    ExpertTaskStep,
)

S = ExpertTaskStatus
# The event a status writes besides ``status_changed``.
_ENTERED: dict[ExpertTaskStatus, ExpertTaskEventKind] = {
    S.NEEDS_YOU: "needs_you",
    S.DONE: "finished",
    S.STUCK: "stuck",
    S.CANCELLED: "cancelled",
}
_CLOSED = frozenset({S.DONE, S.CANCELLED})
# The asks whose words count what waits, so fewer of them is no new ask.
_COUNTED: dict[str, Callable[[int], str]] = {
    APPROVAL_ASK: approvals_line,
    "unconfirmed": unconfirmed_line,
}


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
    result = result_after(facts.result, rows)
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
    if facts.question_answered:
        answered = {"kind": QUESTION_ASK}
        events.append(
            ExpertTaskEventDraft(kind="answered", turn_id=turn_id, data=answered)
        )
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
            review_id=a.review_id, tool_call_id=a.tool_call_id, state=link_state(a)
        )
        for a in decision.answered
        if a.review_id
    ]


def _status(
    facts: TaskFacts, steps: Sequence[ExpertTaskStep], result: ExpertTaskResult | None
) -> tuple[ExpertTaskStatus, str, str | None]:
    to_check = result.to_check if result is not None else 0
    failed = any(link_state(a) == "failed" for a in facts.rows.held)
    if facts.question_open:
        return S.NEEDS_YOU, QUESTION_ASK, QUESTION
    if facts.waiting_approvals:
        return S.NEEDS_YOU, APPROVAL_ASK, approvals_line(facts.waiting_approvals)
    if facts.rows.sign_in_needed:
        return S.NEEDS_YOU, "sign_in", SIGN_IN
    if to_check:
        return S.NEEDS_YOU, "unconfirmed", unconfirmed_line(to_check)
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
    item = _item(facts, decision)
    if decision.status == facts.status:
        if decision.status != S.NEEDS_YOU:
            return []
        logged = facts.asks.logged if facts.asks else None
        if decision.waiting_on == facts.waiting_on and item in (None, logged):
            return []
        new_ask = _new_ask(facts, decision)
        return [_asked_event("needs_you", decision, turn_id, item, new_ask=new_ask)]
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
        events.append(_asked_event(entered, decision, turn_id, item))
    return events


def _new_ask(facts: TaskFacts, decision: Level1Decision) -> bool:
    """Whether the task, already waiting, asks something new: another kind
    of ask, a new item, or more cards or results to check. Fewer of the
    same is an answer, not an ask, unless the person wrote since it was
    asked: what waits then was asked again, however many."""
    write = _COUNTED.get(decision.reason)
    if write is None or _wrote_since_logged(facts, decision):
        return True
    before = count_in(facts.waiting_on, write)
    now = count_in(decision.waiting_on, write)
    return before is None or now is None or now > before


def _wrote_since_logged(facts: TaskFacts, decision: Level1Decision) -> bool:
    """Whether an ask in words waits on a new item because the person wrote
    since the latest entry named one: that item was the words before with
    an earlier message. New words alone make a new item but ask nothing."""
    asks = facts.asks
    if asks is None or asks.logged is None or decision.reason not in WORDS_ASKS:
        return False
    return asks.logged != wait_item(facts.waiting_on, asks.wrote_at)


def _item(facts: TaskFacts, decision: Level1Decision) -> str | None:
    """The item a question or an ask in words is; None for any other ask,
    or when what the chat asks could not be read."""
    if facts.asks is None or decision.status != S.NEEDS_YOU:
        return None
    if decision.reason == QUESTION_ASK:
        return facts.asks.question
    if decision.reason in WORDS_ASKS:
        return wait_item(decision.waiting_on, facts.asks.wrote_at)
    return None


def _asked_event(
    kind: ExpertTaskEventKind,
    decision: Level1Decision,
    turn_id: str | None,
    item: str | None,
    *,
    new_ask: bool | None = None,
) -> ExpertTaskEventDraft:
    asked = (
        {"ask": decision.reason, "item": item, "new_ask": new_ask}
        if kind == "needs_you"
        else {}
    )
    return _event(kind, turn_id, waiting_on=decision.waiting_on, **asked)


def _event(
    kind: ExpertTaskEventKind, turn_id: str | None, **data: Any
) -> ExpertTaskEventDraft:
    return ExpertTaskEventDraft(
        kind=kind,
        turn_id=turn_id,
        data={key: value for key, value in data.items() if value is not None},
    )
