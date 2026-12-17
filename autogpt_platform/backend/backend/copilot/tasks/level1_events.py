"""The events a level 1 decision logs (``level1.task_changes``): entering a
status logs ``status_changed`` and the event of that status; a task that
needs the person logs ``needs_you`` when it starts to, when its words
change, and when a question or an ask in words is a new item in the same
words, naming the kind of ask, the item and, while it already waited,
whether it asks something new (``level1_asks``)."""

from datetime import datetime
from typing import Any

from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.facts import TaskFacts
from backend.copilot.tasks.level1_asks import asked_item, new_ask
from backend.copilot.tasks.level1_models import Level1Decision
from backend.data.expert_task_models import ExpertTaskEventDraft, ExpertTaskEventKind

S = ExpertTaskStatus
# The event a status writes besides ``status_changed``.
_ENTERED: dict[ExpertTaskStatus, ExpertTaskEventKind] = {
    S.NEEDS_YOU: "needs_you",
    S.DONE: "finished",
    S.STUCK: "stuck",
    S.CANCELLED: "cancelled",
}
_CLOSED = frozenset({S.DONE, S.CANCELLED})


def status_events(
    facts: TaskFacts,
    decision: Level1Decision,
    fields: dict[str, Any],
    turn_id: str | None,
    now: datetime,
) -> list[ExpertTaskEventDraft]:
    """The events *decision* logs, setting in *fields* the status it enters."""
    item = None
    if decision.status == S.NEEDS_YOU:
        item = asked_item(facts, decision.reason, decision.waiting_on)
    if decision.status == facts.status:
        if decision.status != S.NEEDS_YOU:
            return []
        logged = facts.asks.logged if facts.asks else None
        if decision.waiting_on == facts.waiting_on and item in (None, logged):
            return []
        asks_new = new_ask(facts, decision.reason, decision.waiting_on)
        return [_asked_event("needs_you", decision, turn_id, item, new_ask=asks_new)]
    fields["status"] = decision.status
    if decision.status in _CLOSED:
        fields["finished_at"] = now
    events = [
        task_event(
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


def task_event(
    kind: ExpertTaskEventKind, turn_id: str | None, **data: Any
) -> ExpertTaskEventDraft:
    return ExpertTaskEventDraft(
        kind=kind,
        turn_id=turn_id,
        data={key: value for key, value in data.items() if value is not None},
    )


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
    return task_event(kind, turn_id, waiting_on=decision.waiting_on, **asked)
