"""Level 1 of the keeper: a task's status from saved facts, no model.

Rules, first match wins (``docs/engineering/tasks-and-home.md``, "The keeper"):

1. the chat was archived (expert reset) -> CANCELLED;
2. a question is open (the chat's, or an Expert's opening question card),
   an approval of the task waits, or a sign-in is asked for -> NEEDS_YOU.
   The question comes first: answered approvals wait behind it, so it is
   the one thing the customer is asked. A sign-in names its app; one the
   work finished without (every step ticked, or no steps and a file saved
   after it in a completed turn) is closed, and the rules below decide;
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
7b. the turn completed after taking at least one of the task's own answers,
   no step failed, and its open steps are no more than its declined answers
   (``result.not_sent``, kept across runs) -> DONE: a declined part is
   closed, and the open steps are kept as to do, never in progress;
7c. a task with no steps whose completed turn took at least one of its own
   answers -> DONE; the person's reply to the question the task waited on
   is one of its answers, also when a sign-in asked during the reply took
   the task off that question (``TaskFacts.reopened_from_question``). An
   Expert's opening question with nothing to show (skipped, or answered by
   a reply that starts nothing) closes quietly instead: CANCELLED, reason
   ``setup_closed``;
7d. work another chat delegated to a teammate's thread whose turn completed
   with no step open -> DONE: the thread reports in its final message;
7e. a task a reply that saved a file started, whose turn completed with no
   step open -> DONE, with its files;
8. otherwise WORKING ("is it finished?" is level 2's to answer).

An answer in 7b and 7c is one the person gave, approved or declined; a card
that expired or closed ran nothing and decided nothing, so it settles no
task. A task that closes as DONE with nothing to show (no file, no count,
no step done, no next step) is marked seen in the same write, so no result
card or email says only that it finished. A finished task with no
conclusion of its own (``result.found``, the Expert's or level 3's) leads
with the sentence in its finishing reply that states the result
(``RowFacts.conclusion``), and the decision's event names which wrote it.
The title an opening question gives its task (``words.GETTING_STARTED``)
gives way to the first item of the task's first to-do list.

With nothing new in the chat, nothing changes: a second run of the same turn
writes nothing. Steps take the Expert's to-do ticks forward only. An open
task's standing line is always the plain one for its record as decided
(``words.fallback_standing``), from its first turn on, so a card never shows
a line from before a change; a closed task has none. Entering a status logs
``status_changed``; an answer logs ``answered`` (``level1_answers``); a task
that needs the person logs ``needs_you`` when it starts to, when its words
change, and when a question or an ask in words is a new item in the same
words, naming the kind of ask, the item and, while it already waited,
whether it asks something new (``level1_asks``). The events are written in
``level1_events``.
"""

from collections.abc import Sequence
from datetime import datetime
from typing import Any

from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.facts import TaskFacts
from backend.copilot.tasks.level1_answers import answered_events, question_answered
from backend.copilot.tasks.level1_asks import UNCONFIRMED_ASK
from backend.copilot.tasks.level1_events import status_events, task_event
from backend.copilot.tasks.level1_models import Level1Decision, LinkState
from backend.copilot.tasks.outcomes import finished_result, link_state, result_after
from backend.copilot.tasks.sign_ins import finished_without_it, sign_in_line
from backend.copilot.tasks.signals import merge_steps
from backend.copilot.tasks.words import (
    PAUSED,
    QUESTION,
    approvals_line,
    fallback_standing,
    fallback_title,
    unconfirmed_line,
)
from backend.data.expert_task_models import (
    APPROVAL_ASK,
    OPEN_STATUSES,
    QUESTION_ASK,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskResult,
    ExpertTaskStep,
    ExpertTaskStepState,
)

S = ExpertTaskStatus
DECLINED_PARTS_CLOSED = "declined_parts_closed"
ANSWERS_SETTLED = "answers_settled"
DELEGATION_ANSWERED = "delegation_answered"
SETUP_CLOSED = "setup_closed"
FILE_SAVED = "file_saved"
# The outcomes of an answer the person gave (``HeldAnswer.outcome``).
_GIVEN = frozenset({"approved", "rejected", "unknown"})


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
        steps = _doing_becomes(steps, "failed")
    elif reason == DECLINED_PARTS_CLOSED:
        steps = _doing_becomes(steps, "todo")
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
    events = status_events(facts, decision, fields, turn_id, now)
    _set_lines(facts, decision, fields, clear)
    if decision.steps != facts.steps:
        fields["steps"] = decision.steps
        done = sum(step.state == "done" for step in decision.steps)
        events.append(
            task_event("step_changed", turn_id, done=done, total=len(decision.steps))
        )
    result = finished_result(decision.status, decision.result, facts.rows.conclusion)
    if result != facts.result:
        fields["result"] = result
    if facts.placeholder_title and decision.steps:
        fields["title"] = fallback_title(decision.steps, "")
    if fields.get("status") == S.DONE and not _shows(facts, decision.steps, result):
        fields["seen_at"] = now
    events += answered_events(facts, decision.answered, turn_id)
    if events:
        data = {"status": decision.status.value, "reason": decision.reason}
        source = _found_by(facts, decision, result)
        events.append(
            ExpertTaskEventDraft(
                kind="keeper_decision",
                level=1,
                turn_id=turn_id,
                data=data | ({"found": source} if source else {}),
            )
        )
    return ExpertTaskChanges.model_validate(fields | {"clear": clear}), events


def link_states(decision: Level1Decision) -> list[LinkState]:
    return [
        LinkState(
            review_id=a.review_id,
            tool_call_id=a.tool_call_id,
            state=link_state(a),
            sequence=a.sequence,
        )
        for a in decision.answered
        if a.review_id
    ]


def _status(
    facts: TaskFacts, steps: Sequence[ExpertTaskStep], result: ExpertTaskResult | None
) -> tuple[ExpertTaskStatus, str, str | None]:
    to_check = result.to_check if result is not None else 0
    failed = any(link_state(a) == "failed" for a in facts.rows.held)
    if facts.question_open or facts.rows.card_open:
        return S.NEEDS_YOU, QUESTION_ASK, QUESTION
    if facts.waiting_approvals:
        return S.NEEDS_YOU, APPROVAL_ASK, approvals_line(facts.waiting_approvals)
    rows = facts.rows
    completed = facts.outcome == "completed"
    filed = rows.filed_after_sign_in
    if rows.sign_in_needed and not finished_without_it(
        steps, completed=completed, filed_after=filed
    ):
        return S.NEEDS_YOU, "sign_in", sign_in_line(rows.sign_in_app)
    if to_check:
        return S.NEEDS_YOU, UNCONFIRMED_ASK, unconfirmed_line(to_check)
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
    if _answers_settle(facts, steps, result):
        if not steps and facts.placeholder_title and not _shows(facts, steps, result):
            return S.CANCELLED, SETUP_CLOSED, None
        return S.DONE, DECLINED_PARTS_CLOSED if steps else ANSWERS_SETTLED, None
    if facts.given_work and facts.outcome == "completed" and not steps:
        return S.DONE, DELEGATION_ANSWERED, None
    if facts.file_reply and facts.outcome == "completed" and not steps:
        return S.DONE, FILE_SAVED, None
    return S.WORKING, "working", None


def _answers_settle(
    facts: TaskFacts,
    steps: Sequence[ExpertTaskStep],
    result: ExpertTaskResult | None,
) -> bool:
    """Rules 7b and 7c: the turn completed after taking at least one answer
    the person gave on the task's own cards, and what is left open is no
    more than what they declined (nothing open, for a task with no steps),
    with no step failed, as rule 7 and level 2 keep such a task open.
    A to-do list has no "not done" state, so a declined part stays open on
    it, often renamed; the count of declines is the saved fact that holds."""
    if facts.outcome != "completed":
        return False
    if not steps and (question_answered(facts) or facts.reopened_from_question):
        return True
    if not any(answer.outcome in _GIVEN for answer in facts.rows.held):
        return False
    if not steps:
        return True
    if any(step.state == "failed" for step in steps):
        return False
    still_open = sum(step.state in ("todo", "doing") for step in steps)
    declined = result.not_sent if result is not None else 0
    return 1 <= still_open <= declined


def _found_by(
    facts: TaskFacts,
    decision: Level1Decision,
    result: ExpertTaskResult | None,
) -> str | None:
    """Who wrote the conclusion this write gives the task, for the log:
    "model" (level 3) or "reply" (the finishing reply's own sentence); None
    when it gives none, or keeps the Expert's."""
    found = result.found if result is not None else ""
    if not found or (facts.result is not None and facts.result.found == found):
        return None
    if decision.result is not None and decision.result.found == found:
        return "model"
    return "reply"


def _shows(
    facts: TaskFacts,
    steps: Sequence[ExpertTaskStep],
    result: ExpertTaskResult | None,
) -> bool:
    """Whether a closed task has anything to show besides having finished:
    a file, a count of what its answered actions did, a step done or a next
    step it offers."""
    counted = result is not None and bool(
        result.files
        or result.sent
        or result.not_sent
        or result.failed
        or result.unconfirmed
    )
    done = any(step.state == "done" for step in steps)
    return counted or done or facts.next_step_offered


def _doing_becomes(
    steps: Sequence[ExpertTaskStep], state: ExpertTaskStepState
) -> list[ExpertTaskStep]:
    return [
        step.model_copy(update={"state": state}) if step.state == "doing" else step
        for step in steps
    ]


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
