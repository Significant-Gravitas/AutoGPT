"""What level 1 of the keeper decides about a task (``level1.derive``), and
the new state of an approval link an answer reached."""

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel, Field

from backend.copilot.tasks.facts import HeldAnswer
from backend.data.expert_task_models import ExpertTaskResult, ExpertTaskStep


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
    sequence: int = 0
    """The answer's place in the chat."""
