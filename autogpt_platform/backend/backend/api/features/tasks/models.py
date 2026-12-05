"""What the tasks API and the new Home send. Names start with ``Task``,
``Home`` or ``ExpertTask`` (never a bare ``Task``): see DESIGN section 7."""

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from pydantic import BaseModel, Field

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.api.features.home.models import HomeAttentionItem
from backend.copilot.tasks.card_link import TaskEmailLink
from backend.copilot.tasks.gating import TasksGroup
from backend.data.expert_task_models import (
    AnswerSurface,
    ExpertTaskNextStep,
    ExpertTaskResult,
    ExpertTaskStep,
)

HomeCardKind = Literal["approvals", "question", "stuck", "result", "setup"]
TeamMemberStateName = Literal[
    "needs_you", "working", "new_result", "scheduled", "ready"
]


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


class TeamMemberState(BaseModel):
    expert: TaskExpert | None = Field(description="null is Otto.")
    state: TeamMemberStateName
    needs_you: int = Field(default=0, description="Cards from this member.")
    new_results: int = 0
    working: int = 0
    scheduled: int = 0
    next_run_at: datetime | None = None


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
    tasks_group: TasksGroup | None = Field(
        default=None,
        description="How tasks are on for the account, which Home's card events "
        'carry: "on" is the expert-tasks-test arm, "flag" the expert-tasks flag.',
    )


class TrackChatRequest(BaseModel):
    session_id: str = Field(min_length=1, max_length=64)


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


class NextStepAnswerResponse(BaseModel):
    task: TaskView = Field(description="The task that offered the step.")
    next_task: TaskView | None = Field(
        default=None, description="The task a yes started."
    )
    routine_id: str | None = None
    turn_started: bool = False
