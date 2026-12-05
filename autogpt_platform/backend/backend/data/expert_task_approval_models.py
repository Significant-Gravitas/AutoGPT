"""The approval cards an answer reached, and the tasks they are tied to, as
the task events read them (``expert_task_approvals``). Both cross the
DatabaseManager RPC as JSON."""

from datetime import datetime

from pydantic import BaseModel

from backend.data.expert_task_models import ExpertTask


class AnsweredCard(BaseModel):
    """An approval card answered: its review id, the call it names ("" for
    an MCP tool's card, which names none) and when it was parked."""

    review_id: str
    tool_call_id: str = ""
    parked_at: datetime | None = None


class ExpertTaskApproval(BaseModel):
    """An approval card, and the task it is tied to by the link ``link_id``:
    one per park, as a card's review id repeats across parks."""

    review_id: str
    tool_call_id: str
    link_id: str
    task: ExpertTask
