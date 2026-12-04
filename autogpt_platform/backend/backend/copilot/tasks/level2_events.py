"""What level 2 (``level2.py``) writes in a task's event log: each of Jev's
answers, applied or not, as a ``keeper_decision`` at level 2 with its
probability, and a ``hint`` when Jev saw new work start."""

from typing import Any

from pydantic import BaseModel

from backend.data.expert_task_models import ExpertTaskEventDraft


class JevPick(BaseModel):
    """One of Jev's answers, and whether it clears the floor."""

    answer: str
    probability: float
    sure: bool


class TaskPick(BaseModel):
    """Jev's answer to which open task a turn was about."""

    task_id: str | None
    """None: none of them."""
    probability: float
    sure: bool


def turn_event(
    turn: JevPick, refused: str | None, turn_id: str | None
) -> ExpertTaskEventDraft:
    applied = turn.sure and turn.answer == "finished" and refused is None
    data: dict[str, Any] = {
        "question": "turn",
        "answer": turn.answer,
        "probability": turn.probability,
        "sure": turn.sure,
        "applied": applied,
    }
    if turn.sure and turn.answer == "finished" and refused is not None:
        data["refused"] = refused
    return _decision(data, turn_id)


def step_event(
    number: int, name: str, pick: JevPick, applied: bool, turn_id: str | None
) -> ExpertTaskEventDraft:
    data = {
        "question": "step",
        "step": number,
        "name": name,
        "answer": pick.answer,
        "probability": pick.probability,
        "sure": pick.sure,
        "applied": applied,
    }
    return _decision(data, turn_id)


def pick_event(
    pick: TaskPick, task_id: str, turn_id: str | None
) -> ExpertTaskEventDraft:
    """Which task Jev said the turn was about, as *task_id*'s log reads it:
    this one, another, or none; applied when level 2 judged this one."""
    if pick.task_id is None:
        answer = "none"
    else:
        answer = "this" if pick.task_id == task_id else "another"
    data = {
        "question": "task",
        "answer": answer,
        "probability": pick.probability,
        "sure": pick.sure,
        "applied": pick.sure and answer == "this",
    }
    return _decision(data, turn_id)


def hint_event(turn: JevPick, turn_id: str | None) -> ExpertTaskEventDraft:
    """Jev saw new work start: noted, never a task of its own."""
    return ExpertTaskEventDraft(
        kind="hint",
        level=2,
        turn_id=turn_id,
        data={"said": turn.answer, "probability": turn.probability},
    )


def _decision(data: dict[str, Any], turn_id: str | None) -> ExpertTaskEventDraft:
    return ExpertTaskEventDraft(
        kind="keeper_decision", level=2, turn_id=turn_id, data=data
    )
