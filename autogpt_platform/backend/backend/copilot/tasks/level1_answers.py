"""The ``answered`` entries level 1 logs for a run (pure): one for each
approval answer that reached the chat, naming its outcome and tool, and one
(kind "question") when the customer wrote back to the question the task
waited on, whether or not the Expert asks another. That one says
``surface: "home"`` when the answer was picked on Home (the first row the
customer sent since carries the route's mark), and names no surface for an
answer in the chat; it never holds what was answered."""

from collections.abc import Sequence

from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.facts import HeldAnswer, TaskFacts
from backend.copilot.tasks.words import QUESTION
from backend.data.expert_task_models import QUESTION_ASK, ExpertTaskEventDraft


def answered_events(
    facts: TaskFacts, held: Sequence[HeldAnswer], turn_id: str | None
) -> list[ExpertTaskEventDraft]:
    """The run's ``answered`` entries: *held* are the approval answers the
    decision took for the task."""
    events = [
        ExpertTaskEventDraft(
            kind="answered",
            turn_id=turn_id,
            data={"outcome": answer.outcome, "tool": answer.tool_name},
        )
        for answer in held
    ]
    if question_answered(facts):
        events.append(question_answer(turn_id, on_home=facts.rows.answered_on_home))
    return events


def question_answer(turn_id: str | None, *, on_home: bool) -> ExpertTaskEventDraft:
    """The entry for the customer's answer to the question the task waited
    on: picked on Home, or written in the chat (no surface)."""
    data = {"kind": QUESTION_ASK}
    if on_home:
        data["surface"] = "home"
    return ExpertTaskEventDraft(kind="answered", turn_id=turn_id, data=data)


def question_answered(facts: TaskFacts) -> bool:
    """The task waited on its question and the customer wrote back."""
    return (
        facts.status == ExpertTaskStatus.NEEDS_YOU
        and facts.waiting_on == QUESTION
        and facts.rows.customer_wrote_at is not None
    )
