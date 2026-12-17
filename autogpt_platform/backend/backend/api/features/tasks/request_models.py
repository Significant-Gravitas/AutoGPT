"""What a person sends to the tasks API's acts: track a chat, answer a
question, give a task to someone else, answer a next step, and the app opened
from Otto's task email."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, Field

from backend.copilot.tasks.card_link import TaskEmailLink
from backend.data.expert_task_models import AnswerSurface


class TrackChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)
    from_session_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=64,
        description="The chat that handed the work out, where the task shows "
        "as a pointer: another of the user's chats.",
    )


class TaskAnswerRequest(BaseModel):
    option: str = Field(
        min_length=1, max_length=2000, description="The choice picked, as offered."
    )
    asked_at: datetime = Field(
        description="When the question was asked: the question card's created_at."
    )


class ReassignTaskRequest(BaseModel):
    expert_id: str = Field(min_length=1, max_length=64)


class NextStepAnswer(BaseModel):
    accept: bool
    surface: AnswerSurface | None = Field(
        default=None, description="Where the answer was given, for analytics only."
    )


class TaskEmailOpened(BaseModel):
    """The app opened from a link in Otto's task email, for analytics only."""

    email_id: UUID = Field(description="The email's own id, from its link.")
    task_id: str | None = Field(
        default=None,
        max_length=64,
        description="The task the link opens; none for the button to Home.",
    )
    link: TaskEmailLink = Field(
        description="The email's one button, or a task's own line."
    )
