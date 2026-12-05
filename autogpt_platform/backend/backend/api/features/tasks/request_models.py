"""What a person sends to the tasks API's acts: track a chat, answer a
question, give a task to someone else, answer a next step."""

from datetime import datetime

from pydantic import BaseModel, Field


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
