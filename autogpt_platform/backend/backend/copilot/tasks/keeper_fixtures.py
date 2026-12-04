"""Made-up task records for the keeper's tests (no database)."""

from datetime import datetime
from typing import Any

from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus

from backend.copilot.tasks.chat_rows_fixtures import BASE_TIME
from backend.copilot.tasks.facts import RowFacts, TaskFacts
from backend.copilot.tasks.level1 import Level1Decision
from backend.data.expert_task_models import ExpertTask, ExpertTaskStep


def steps(*pairs: tuple[str, str]) -> list[ExpertTaskStep]:
    """``(name, state)`` pairs as task steps."""
    return [ExpertTaskStep.model_validate({"name": n, "state": s}) for n, s in pairs]


def many_steps(total: int, *, done: int) -> list[ExpertTaskStep]:
    """*total* numbered steps: the first *done* done, the next one in
    progress, the rest to do."""
    return [
        ExpertTaskStep(
            name=f"Step number {n}",
            state="done" if n <= done else "doing" if n == done + 1 else "todo",
        )
        for n in range(1, total + 1)
    ]


def make_task(**changes: Any) -> ExpertTask:
    """A stored task, open and working, with nothing kept yet."""
    created: datetime = BASE_TIME
    base: dict[str, Any] = {
        "id": "task-1",
        "user_id": "user-1",
        "expert_id": None,
        "session_id": "chat-1",
        "from_session_id": None,
        "start_message_id": None,
        "start_sequence": None,
        "origin_ref": "todo-1",
        "title": "Email the venues",
        "status": ExpertTaskStatus.WORKING,
        "origin": ExpertTaskOrigin.TODO_LIST,
        "steps": [],
        "standing": None,
        "waiting_on": None,
        "result": None,
        "next_step": None,
        "last_sequence": 0,
        "skipped_at": None,
        "seen_at": None,
        "finished_at": None,
        "last_turn_at": None,
        "version": 1,
        "created_at": created,
        "updated_at": created,
    }
    return ExpertTask.model_validate(base | changes)


def make_facts(**changes: Any) -> TaskFacts:
    """Facts for a working task whose turn completed with something new."""
    rows = changes.pop("rows", {})
    base: dict[str, Any] = {
        "outcome": "completed",
        "paused": False,
        "archived": False,
        "question_open": False,
        "waiting_approvals": 0,
        "scheduled": False,
        "status": ExpertTaskStatus.WORKING,
        "steps": steps(("Find the venues", "doing"), ("Email them", "todo")),
        "result": None,
        "waiting_on": None,
        "rows": RowFacts.model_validate({"fresh": True} | rows),
    }
    return TaskFacts.model_validate(base | changes)


def make_decision(**changes: Any) -> Level1Decision:
    """Level 1's answer for a working task with two steps."""
    base: dict[str, Any] = {
        "status": ExpertTaskStatus.WORKING,
        "reason": "working",
        "steps": steps(("Find the venues", "doing"), ("Email them", "todo")),
    }
    return Level1Decision.model_validate(base | changes)
