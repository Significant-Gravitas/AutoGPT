"""What the tasks API and the new Home send (``docs/engineering/tasks-and-home.md``,
"The tasks API"). Names start with ``Task``, ``Home`` or ``ExpertTask``, never
a bare ``Task``."""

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


class TrialReceiptPlan(BaseModel):
    """The plan that starts when the trial ends, as the trial's accepted offer
    has it: what billing will charge, never a price written here."""

    tier: Literal["BASIC", "PRO", "MAX", "BUSINESS"]
    billing_cycle: Literal["monthly", "yearly"]
    unit_amount: int = Field(description="In the currency's minor unit.")
    currency: str


class ReceiptScheduledTask(TaskView):
    """A task on a schedule, with how often it runs as the scheduler has it."""

    crons: list[str] = Field(
        default_factory=list,
        description="Unix cron, read in `timezone`. Empty when the scheduler "
        "has no job for it or could not be read.",
    )
    timezone: str | None = Field(
        default=None, description="The IANA zone the crons run in."
    )


class TrialReceipt(BaseModel):
    """What the trial added up to, shown on Home in its last day only, while
    it is set to turn into a paid plan. Counted from the task records over
    the trial. The lists hold up to 50 of each: the newest finished, and the
    scheduled ones set up first."""

    started_at: datetime
    ends_at: datetime
    duration_days: int
    plan: TrialReceiptPlan
    finished: int = Field(description="Tasks finished during the trial.")
    scheduled: int = Field(description="Tasks that run on a schedule now.")
    started: int = Field(description="Tasks started during the trial.")
    has_had_task: bool = Field(
        default=False,
        description="The team has had a task at some time, before the trial too.",
    )
    finished_tasks: list[TaskView] = Field(
        default_factory=list,
        description="Finished during the trial, newest first.",
    )
    scheduled_tasks: list[ReceiptScheduledTask] = Field(
        default_factory=list, description="On a schedule now, the first set up first."
    )
    starter: HomeIdea | None = Field(
        default=None,
        description="One task to start, when nothing finished and nothing repeats.",
    )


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
