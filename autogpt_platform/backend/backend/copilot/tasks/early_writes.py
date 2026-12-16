"""What the start during the reply writes on the task the turn works on
(``early.EarlyTaskStart``): a to-do list's ticks, with the plain standing
line that goes with them, and a sign-in the moment "Connect your apps"
shows. Pure: each gives the write, or None when there is nothing to write.
"""

from typing import NamedTuple

from prisma.enums import ExpertTaskStatus

from backend.copilot.tasks.level1_answers import question_answer
from backend.copilot.tasks.level1_events import task_event
from backend.copilot.tasks.sign_ins import all_done
from backend.copilot.tasks.signals import merge_steps
from backend.copilot.tasks.words import QUESTION, fallback_standing
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskChanges,
    ExpertTaskEventDraft,
    ExpertTaskStep,
)

S = ExpertTaskStatus
EarlyWrite = tuple[ExpertTaskChanges, list[ExpertTaskEventDraft]]
# Stored states a turn opened since takes the task out of, as Home reads it
# while the chat runs (``views.live_status``).
_REOPENED = frozenset({S.NEEDS_YOU, S.STUCK})
# Why a sign-in asked during the reply took the task back to Working.
SIGN_IN_ASKED = "sign_in_asked"


class TurnOpening(NamedTuple):
    """What opened the turn, for a task stored as waiting before it."""

    turn_id: str
    kept_to: int
    """The newest row saved before the turn's own (``early._before_turn``)."""
    typed: bool
    """The person typed the turn's message, or picked it on Home."""
    on_home: bool
    """They picked it on Home."""


def tick_write(
    task: ExpertTask, steps: list[ExpertTaskStep], turn_id: str
) -> EarlyWrite | None:
    """An open *task*'s steps ticked with a to-do list, a step only moving
    forward, and its ``step_changed`` event; None when nothing moves. A list
    that streamed no input names no steps and clears none."""
    if not steps or not task.is_open:
        return None
    merged = merge_steps(task.steps, steps)
    if merged == task.steps:
        return None
    done = sum(step.state == "done" for step in merged)
    event = task_event("step_changed", turn_id, done=done, total=len(merged))
    return _tick_changes(task, merged), [event]


def sign_in_write(
    task: ExpertTask, words: str, opening: TurnOpening
) -> EarlyWrite | None:
    """*words* (``sign_ins.sign_in_line``) as what *task* waits on, its
    status Working: Home reads it as needing the person while the reply goes
    on (``sign_ins.asked_during_the_reply``), and the keeper decides it after
    the turn as before. Only while a step is still open.

    A task stored Working changes nothing else and logs nothing, as nothing
    was decided yet. One the keeper stored as needing the person, or stuck,
    before the turn (``_reopened``) goes back to Working with the words, its
    standing line the step in progress, as Home already reads it while the
    chat runs; the write logs that change and, for a question, the person's
    answer, which the keeper after the turn no longer sees as waited on."""
    if all_done(task.steps):
        return None
    if task.status == S.WORKING:
        if task.waiting_on == words:
            return None
        return ExpertTaskChanges(waiting_on=words), []
    if not _reopened(task, opening):
        return None
    changed = task_event(
        "status_changed",
        opening.turn_id,
        **{"from": task.status.value, "to": S.WORKING.value, "reason": SIGN_IN_ASKED},
    )
    events = [changed]
    if task.waiting_on == QUESTION:
        events.append(question_answer(opening.turn_id, on_home=opening.on_home))
    standing = fallback_standing(task.steps, S.WORKING, None)
    changes = ExpertTaskChanges(status=S.WORKING, waiting_on=words, standing=standing)
    if standing is None and task.standing is not None:
        changes = ExpertTaskChanges(
            status=S.WORKING, waiting_on=words, clear=frozenset({"standing"})
        )
    return changes, events


def _reopened(task: ExpertTask, opening: TurnOpening) -> bool:
    """Whether the turn took *task* out of what the keeper stored before it
    (the keeper read no row of the turn): it needed the person or was stuck,
    and what opened the turn answers that. A question waits for words the
    person typed; a turn opened otherwise (a background job's result) leaves
    it to the keeper, which asks it first."""
    if task.status not in _REOPENED or task.last_sequence > opening.kept_to:
        return False
    return task.waiting_on != QUESTION or opening.typed


def _tick_changes(task: ExpertTask, steps: list[ExpertTaskStep]) -> ExpertTaskChanges:
    """*steps* written on *task* with the plain standing line that goes with
    them, as level 1 writes it (``level1._set_lines``)."""
    standing = fallback_standing(steps, task.status, task.waiting_on) or None
    if standing == task.standing:
        return ExpertTaskChanges(steps=steps)
    if standing is None:
        return ExpertTaskChanges(steps=steps, clear=frozenset({"standing"}))
    return ExpertTaskChanges(steps=steps, standing=standing)
