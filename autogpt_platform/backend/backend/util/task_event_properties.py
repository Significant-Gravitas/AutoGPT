"""What the task events carry about the task, its owner and the account's
tasks group: shared by the task events (``task_analytics``) and the task
email's (``task_email_analytics``). Ids and known words only."""

from typing import Any

from backend.copilot.tasks.gating import TasksGroup
from backend.data.experiments import EXPERT_TASKS_ON_ARM, Experiment
from backend.data.expert_task_models import ExpertTask

TEST_ARM_PROPERTY = f"$feature/{Experiment.EXPERT_TASKS.value}"


def task_properties(task: ExpertTask, group: TasksGroup) -> dict[str, Any]:
    """What every event about one task carries."""
    return {
        "task_id": task.id,
        **owner_properties(task.expert_id),
        "origin": task.origin.value.lower(),
        "status": task.status.value.lower(),
        "chat_session_id": task.session_id,
        **group_properties(group),
    }


def group_properties(group: TasksGroup) -> dict[str, Any]:
    """The group, and the test arm PostHog experiments read for the "on" arm."""
    properties: dict[str, Any] = {"tasks_group": group}
    if group == "on":
        properties[TEST_ARM_PROPERTY] = EXPERT_TASKS_ON_ARM
    return properties


def owner_properties(expert_id: str | None) -> dict[str, Any]:
    return {"expert_id": expert_id, "owner": "expert" if expert_id else "otto"}
