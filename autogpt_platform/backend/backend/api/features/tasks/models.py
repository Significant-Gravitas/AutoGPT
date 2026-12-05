"""What the tasks API and the new Home send. Names start with ``Task``,
``Home`` or ``ExpertTask`` (never a bare ``Task``): see DESIGN section 7."""

from datetime import datetime
from typing import Any, Literal

from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from pydantic import BaseModel, Field

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.api.features.home.models import HomeAttentionItem
from backend.data.expert_task_models import (
    ExpertTaskNextStep,
    ExpertTaskResult,
    ExpertTaskStep,
)

HomeCardKind = Literal["approvals", "question", "stuck", "result", "setup"]
TeamMemberStateName = Literal[
    "needs_you", "working", "new_result", "scheduled", "ready"
]
TaskCancelReason = Literal["untracked", "reassigned", "expert_reset", "archived"]


class TaskExpert(BaseModel):
    id: str
    name: str
    role: str
    avatar_url: str | None = None


class ApprovalLinkView(BaseModel):
    """One approval the task asked for."""

    review_id: str
    tool_call_id: str
    tool: str = ""
    headline: str = ""
    state: str | None = Field(
        default=None,
        description='"waiting", "approved", "rejected", "expired", "closed", "unknown" or "failed".',
    )
    waiting: bool = Field(description="Its card still waits for an answer now.")


class TaskMovedTo(BaseModel):
    """Where a task given to someone else went."""

    task_id: str = Field(description="The new task.")
    session_id: str = Field(description="The chat it runs in now.")
    expert_id: str | None = Field(description="Who has it now; null is Otto.")
    expert_name: str = Field(description="Their name; empty when it did not load.")


class TaskView(BaseModel):
    id: str
    title: str
    status: ExpertTaskStatus
    live_status: ExpertTaskStatus = Field(
        description="The status with WORKING shown while the task's chat runs a turn."
    )
    origin: ExpertTaskOrigin
    expert: TaskExpert | None = Field(description="Who does it; null is Otto.")
    session_id: str
    from_session_id: str | None = None
    start_message_id: str | None = None
    start_sequence: int | None = None
    steps: list[ExpertTaskStep] = Field(default_factory=list)
    steps_done: int = 0
    steps_total: int = 0
    standing: str | None = None
    waiting_on: str | None = None
    result: ExpertTaskResult | None = None
    next_step: ExpertTaskNextStep | None = None
    approvals: list[ApprovalLinkView] = Field(default_factory=list)
    skipped: bool = Field(default=False, description="Skipped on Home, still waiting.")
    seen: bool = False
    next_run_at: datetime | None = Field(
        default=None, description="A scheduled task's next run, when known."
    )
    cancel_reason: TaskCancelReason | None = Field(
        default=None,
        description="Why a cancelled task closed: tracking stopped, given to "
        "someone else, its Expert reset, or its chat archived; null otherwise, "
        "or when its log does not say.",
    )
    moved_to: TaskMovedTo | None = Field(
        default=None, description="Where a task given to someone else went."
    )
    start_text: str | None = Field(
        default=None,
        description="The message the task started from, shortened, for its "
        "quote; null when it did not start from one.",
    )
    created_at: datetime
    updated_at: datetime
    finished_at: datetime | None = None


class TaskEventView(BaseModel):
    id: str
    kind: str
    level: int | None = None
    data: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class TaskDetail(TaskView):
    events: list[TaskEventView] = Field(default_factory=list)


class ChatTasksResponse(BaseModel):
    tasks: list[TaskView] = Field(description="The tasks living in this chat.")
    pointers: list[TaskView] = Field(
        description="Tasks this chat handed to another chat."
    )


class ApprovalPart(BaseModel):
    """One approval inside a grouped approvals card."""

    review_id: str
    tool_call_id: str
    tool: str = ""
    headline: str = ""
    review: PendingHumanReviewModel | None = Field(
        default=None, description="The card as the approval queue renders it."
    )
    created_at: datetime


class HomeTaskCard(BaseModel):
    id: str = Field(description="Stable while the ask stands.")
    kind: HomeCardKind
    task: TaskView
    expert: TaskExpert | None = Field(description="Who asks; null is Otto.")
    ask: str
    why_now: str = ""
    created_at: datetime
    skipped: bool = False
    holds: int = Field(
        default=0, description="How many other waiting items this one holds up."
    )
    approvals: list[ApprovalPart] = Field(default_factory=list)
    options: list[str] = Field(
        default_factory=list,
        description="A question card's choices, as the chat asked it; empty "
        "when it is answered in words.",
    )
    allow_multiple: bool = Field(
        default=False, description="Several of `options` may be picked."
    )
    context: str | None = Field(
        default=None,
        description="For a question with `options`: what the Expert wrote in "
        "the turn that asked it (the draft a pick decides on), in full; null "
        "when it wrote nothing.",
    )


class TeamMemberState(BaseModel):
    expert: TaskExpert | None = Field(description="null is Otto.")
    state: TeamMemberStateName
    needs_you: int = Field(default=0, description="Cards from this member.")
    new_results: int = 0
    working: int = 0
    scheduled: int = 0
    next_run_at: datetime | None = None
    line: str | None = Field(
        default=None,
        description="What a working member is doing: the standing line of "
        "their most recently updated working task; null when none.",
    )


class HomeFeedSummary(BaseModel):
    needs_you: int = Field(description="Cards that need the customer.")
    new_results: int = Field(description="Result cards.")
    working: int = Field(description="Tasks working now.")


class HomeIdea(BaseModel):
    """One suggested task to start on a quiet day."""

    suggested_task_id: str
    title: str
    prompt: str
    ask: str
    why: str | None = None
    icon: str = "sparkle"
    expert: TaskExpert | None = Field(description="Who would do it; null is Otto.")
    expert_template_id: str | None = None


class TrialReceipt(BaseModel):
    """The trial-end receipt; stays null until SECRT-3923."""

    ends_at: datetime
    finished: int = 0
    scheduled: int = 0


class HomeFeed(BaseModel):
    cards: list[HomeTaskCard] = Field(default_factory=list)
    attention: list[HomeAttentionItem] = Field(
        default_factory=list,
        description="What else needs the customer, as the old Home's rows: "
        "approvals and questions no card shows, paused Experts, credits.",
    )
    team: list[TeamMemberState] = Field(default_factory=list)
    summary: HomeFeedSummary
    idea: HomeIdea | None = None
    other_ideas: list[HomeIdea] = Field(
        default_factory=list, description='More ideas behind "Another idea".'
    )
    finished_this_week: int = 0
    finished: list[TaskView] = Field(default_factory=list)
    scheduled: list[TaskView] = Field(default_factory=list)
    receipt: TrialReceipt | None = None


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


class NextStepAnswerResponse(BaseModel):
    task: TaskView = Field(description="The task that offered the step.")
    next_task: TaskView | None = Field(
        default=None, description="The task a yes started."
    )
    routine_id: str | None = None
    turn_started: bool = False
