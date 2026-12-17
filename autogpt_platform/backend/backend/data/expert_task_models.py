"""Records for tasks (``data/expert_tasks.py``): what is stored and what a
writer sends. Every model here crosses the DatabaseManager RPC as JSON."""

from datetime import datetime
from typing import Any, Literal

import prisma.models
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from pydantic import BaseModel, Field, TypeAdapter, model_validator

OPEN_STATUSES: frozenset[ExpertTaskStatus] = frozenset(
    {
        ExpertTaskStatus.WORKING,
        ExpertTaskStatus.NEEDS_YOU,
        ExpertTaskStatus.SCHEDULED,
        ExpertTaskStatus.STUCK,
    }
)

ExpertTaskStepState = Literal["todo", "doing", "done", "failed"]
ExpertTaskLinkKind = Literal[
    "approval", "routine", "followup", "background_chat", "child_chat"
]
ExpertTaskEventKind = Literal[
    "created",
    "status_changed",
    "step_changed",
    "needs_you",
    "answered",
    "finished",
    "stuck",
    "cancelled",
    "keeper_decision",
    "hint",
    "skipped",
    "seen",
    "next_step_offered",
    "next_step_accepted",
    "next_step_declined",
    "reassigned",
    "email_sent",
    "delivered",
]
# What a task that needs the person waits on, as level 1 names it in each
# ``needs_you`` entry ("ask"): an approval card, the chat's open question, or
# an ask in words (a sign-in, a pause, a result it cannot confirm). A question
# and an ask in words are each one item (``expert_task_asks``), which the
# entry names ("item").
APPROVAL_ASK = "approval"
QUESTION_ASK = "question"
WORDS_ASKS = ("sign_in", "paused", "unconfirmed")
# The ``origin_ref`` of a task that a finished task's next step started, when
# the person said yes to it (``api/features/tasks/next_step.py``).
NEXT_STEP_REF_PREFIX = "next:"
# Where the person answered a task's ask or took up its next step, as the app
# says (Home, the chat, the chat opened from the task email); a caller that
# names none (the API, a chat bot) reads "other" in the events.
AnswerSurface = Literal["home", "chat", "email"]
# The nullable columns a change can empty, which a None field cannot say.
ExpertTaskClearable = Literal[
    "standing",
    "waiting_on",
    "result",
    "next_step",
    "skipped_at",
    "seen_at",
    "finished_at",
]


class ExpertTaskStep(BaseModel):
    name: str
    state: ExpertTaskStepState = "todo"


class ExpertTaskFile(BaseModel):
    id: str
    name: str


class ExpertTaskResult(BaseModel):
    summary: str = ""
    files: list[ExpertTaskFile] = Field(default_factory=list)
    verb: str = Field(
        default="",
        description="The past form of what the answered actions did ('sent', "
        "'created'); 'done' when they did different things or nothing names "
        "it. Empty on results kept before it was recorded, which read as sent.",
    )
    sent: int = 0
    not_sent: int = 0
    failed: int = 0
    unconfirmed: int = 0
    to_check: int = 0
    """Of ``unconfirmed``, those since the customer last wrote in the chat:
    the task waits on them to check until they do."""
    found: str = Field(
        default="",
        description="What the Expert found, in one sentence of its own, given "
        "with the next step; empty when it gave none.",
    )
    points: list[str] = Field(
        default_factory=list,
        description="Up to three short points on what was found, given with it.",
    )


class ExpertTaskNextStep(BaseModel):
    ask: str
    button: str
    title: str
    prompt: str
    cron: str | None = None
    state: Literal["offered", "accepted", "declined"] = "offered"


class ExpertTask(BaseModel):
    """One task as stored."""

    id: str
    user_id: str
    expert_id: str | None
    session_id: str
    from_session_id: str | None
    start_message_id: str | None
    start_sequence: int | None
    origin_ref: str
    title: str
    status: ExpertTaskStatus
    origin: ExpertTaskOrigin
    steps: list[ExpertTaskStep]
    standing: str | None
    waiting_on: str | None
    result: ExpertTaskResult | None
    next_step: ExpertTaskNextStep | None
    last_sequence: int
    skipped_at: datetime | None
    seen_at: datetime | None
    finished_at: datetime | None
    last_turn_at: datetime | None
    version: int
    created_at: datetime
    updated_at: datetime

    @property
    def is_open(self) -> bool:
        return self.status in OPEN_STATUSES

    @classmethod
    def from_db(cls, row: prisma.models.ExpertTask) -> "ExpertTask":
        # The enums come back as plain strings over the RPC; pydantic parses them.
        return cls(
            id=row.id,
            user_id=row.userId,
            expert_id=row.expertId,
            session_id=row.sessionId,
            from_session_id=row.fromSessionId,
            start_message_id=row.startMessageId,
            start_sequence=row.startSequence,
            origin_ref=row.originRef,
            title=row.title,
            status=ExpertTaskStatus(row.status),
            origin=ExpertTaskOrigin(row.origin),
            steps=_STEPS.validate_python(row.steps),
            standing=row.standing,
            waiting_on=row.waitingOn,
            result=(
                None
                if row.result is None
                else ExpertTaskResult.model_validate(row.result)
            ),
            next_step=(
                None
                if row.nextStep is None
                else ExpertTaskNextStep.model_validate(row.nextStep)
            ),
            last_sequence=row.lastSequence,
            skipped_at=row.skippedAt,
            seen_at=row.seenAt,
            finished_at=row.finishedAt,
            last_turn_at=row.lastTurnAt,
            version=row.version,
            created_at=row.createdAt,
            updated_at=row.updatedAt,
        )


class ExpertTaskDraft(BaseModel):
    """What a new task starts with. Its ``created`` event is written with it."""

    user_id: str
    session_id: str
    origin: ExpertTaskOrigin
    origin_ref: str
    title: str
    expert_id: str | None = None
    from_session_id: str | None = None
    start_message_id: str | None = None
    start_sequence: int | None = None
    status: ExpertTaskStatus = ExpertTaskStatus.WORKING
    steps: list[ExpertTaskStep] = Field(default_factory=list)
    standing: str | None = None
    waiting_on: str | None = None
    last_sequence: int = 0
    turn_id: str | None = None


class ExpertTaskChanges(BaseModel):
    """What one write changes. A ``None`` field leaves its column as it is;
    ``clear`` names the nullable columns it empties. A column is given a value
    or cleared, not both."""

    title: str | None = None
    status: ExpertTaskStatus | None = None
    steps: list[ExpertTaskStep] | None = None
    standing: str | None = None
    waiting_on: str | None = None
    result: ExpertTaskResult | None = None
    next_step: ExpertTaskNextStep | None = None
    last_sequence: int | None = None
    skipped_at: datetime | None = None
    seen_at: datetime | None = None
    finished_at: datetime | None = None
    last_turn_at: datetime | None = None
    start_message_id: str | None = None
    """For a task recorded before the message that started it was saved."""
    start_sequence: int | None = None
    from_session_id: str | None = None
    """For a task tracked from the chat that handed its work out after it
    started on its own."""
    clear: frozenset[ExpertTaskClearable] = frozenset()

    @model_validator(mode="after")
    def _set_or_cleared(self) -> "ExpertTaskChanges":
        given = self.model_dump(include=set(self.clear), exclude_none=True)
        if given:
            raise ValueError(f"Set and cleared at once: {', '.join(sorted(given))}")
        return self


class ExpertTaskEventDraft(BaseModel):
    kind: ExpertTaskEventKind
    level: int | None = None
    turn_id: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class ExpertTaskEvent(BaseModel):
    id: str
    task_id: str
    user_id: str
    kind: ExpertTaskEventKind
    level: int | None
    turn_id: str | None
    data: dict[str, Any]
    created_at: datetime

    @classmethod
    def from_db(cls, row: prisma.models.ExpertTaskEvent) -> "ExpertTaskEvent":
        return cls.model_validate(
            {
                "id": row.id,
                "task_id": row.taskId,
                "user_id": row.userId,
                "kind": row.kind,
                "level": row.level,
                "turn_id": row.turnId,
                "data": row.data,
                "created_at": row.createdAt,
            }
        )


class ExpertTaskLinkDraft(BaseModel):
    kind: ExpertTaskLinkKind
    ref_id: str
    tool_call_id: str = ""
    state: str | None = None
    data: dict[str, Any] = Field(default_factory=dict)


class ExpertTaskLink(BaseModel):
    id: str
    task_id: str
    kind: ExpertTaskLinkKind
    ref_id: str
    tool_call_id: str
    state: str | None
    data: dict[str, Any]
    created_at: datetime
    updated_at: datetime

    @classmethod
    def from_db(cls, row: prisma.models.ExpertTaskLink) -> "ExpertTaskLink":
        return cls.model_validate(
            {
                "id": row.id,
                "task_id": row.taskId,
                "kind": row.kind,
                "ref_id": row.refId,
                "tool_call_id": row.toolCallId,
                "state": row.state,
                "data": row.data,
                "created_at": row.createdAt,
                "updated_at": row.updatedAt,
            }
        )


_STEPS = TypeAdapter(list[ExpertTaskStep])
