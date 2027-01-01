from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.copilot.briefing.models import RunHealth
from backend.copilot.constants import AUTOPILOT_NAME, AUTOPILOT_ROLE


class HomeExpert(BaseModel):
    id: str
    name: str
    role: str
    avatar_url: str | None


class HomeAction(BaseModel):
    label: str
    href: str


class HomeHeadline(BaseModel):
    ask: str
    object: str | None = None


class HomeHandOver(BaseModel):
    """What the page needs to say who asks, and when the routine runs, in the reader's
    own way of writing times."""

    # Sent along when taking it over, and when saying no.
    id: str
    asked_by: str
    crons: list[str]
    timezone: str | None
    run_at: datetime | None


class HomeTeamExpertAction(BaseModel):
    """What someone who manages a team's experts can do about the item right there."""

    action: Literal["resume", "approve_more", "take_over"]
    organization_id: str
    team_id: str
    expert_id: str
    # The routine to take over.
    routine_id: str | None = None
    # It was to run a single time, which has passed: taking it over takes a new one.
    needs_a_new_time: bool = False
    # Somebody wanted it paused, so resuming asks first.
    paused_by_a_person: bool = False
    # A colleague asks the reader to take the routine over.
    hand_over: HomeHandOver | None = None


class HomeAttentionItem(BaseModel):
    id: str
    kind: Literal["approval", "setup", "paused", "credits", "question"]
    priority: Literal["high", "normal"]
    title: str
    # A held call's action and its object, which the row sets like the card does.
    headline: HomeHeadline | None = None
    description: str
    why_it_matters: str
    expert: HomeExpert | None = None
    agent_name: str | None = None
    created_at: datetime | None = None
    preview: str | None = None
    review: PendingHumanReviewModel | None = None
    # Taken instead of following `primary_action`, where the page can.
    team_expert: HomeTeamExpertAction | None = None
    primary_action: HomeAction
    secondary_action: HomeAction | None = None


class HomeBriefingOutcome(BaseModel):
    id: str
    # "completed_with_errors": the run completed although some of its steps
    # failed, which a failed step doesn't stop (the Library's rule).
    status: RunHealth
    # The run's own count of steps that failed.
    failed_step_count: int = 0
    title: str
    summary: str
    expert: HomeExpert | None = None
    agent_name: str
    occurred_at: datetime | None = None
    duration_seconds: float = 0
    cost_cents: int = 0
    link: str | None = None
    # How the run started: a scheduler job fired it, a webhook fired it, or
    # someone started it by hand (library, chat, API).
    trigger: Literal["schedule", "webhook", "manual"] = "manual"


class HomeBriefingAuthor(BaseModel):
    """Who wrote the brief. Always Otto, the account's built-in helper:
    the brief reports the team's work, so no member of the team authors it.
    `kind` is the seam a future personal-assistant author would widen."""

    model_config = ConfigDict(frozen=True)

    kind: Literal["autopilot"]
    name: str
    role: str


AUTOPILOT_BRIEFING_AUTHOR = HomeBriefingAuthor(
    kind="autopilot", name=AUTOPILOT_NAME, role=AUTOPILOT_ROLE
)


class HomeBriefing(BaseModel):
    generated_at: datetime
    window_started_at: datetime
    # Plain completions only: a run whose step failed counts in
    # `completed_with_errors_count` instead.
    completed_count: int
    completed_with_errors_count: int = 0
    failed_count: int
    routine_count: int
    outcomes: list[HomeBriefingOutcome]
    author: HomeBriefingAuthor
    # The AI-voice opening the copilot thread was posted with, read off the
    # stored briefing. None on the live path (nothing was generated) and
    # whenever the AI-summary flag is off.
    narrative: str | None = None
    # "persisted": anchored on the morning `UserBriefing` the copilot thread was
    # posted from, plus any run that finished after it. "live": no usable row
    # for today, so the rolling 24h window was recomputed instead.
    source: Literal["persisted", "live"] = "live"


class HomeActiveTask(BaseModel):
    id: str
    title: str
    status: Literal["running", "queued"]
    expert: HomeExpert | None = None
    # The workflow's own picture, shown when no expert owns the run.
    image_url: str | None = None
    started_at: datetime | None = None
    link: str | None = None


class HomeUpcomingTask(BaseModel):
    id: str
    title: str
    kind: Literal["agent", "followup"]
    expert: HomeExpert | None = None
    # The workflow's own picture, shown when no expert owns the schedule.
    image_url: str | None = None
    next_run_time: datetime


class HomeAgentStatus(BaseModel):
    expert: HomeExpert
    status: Literal["ready", "working", "needs_setup", "paused", "failed"]
    detail: str
    next_run_time: datetime | None = None
    # Expert-attributed spend over the same 7-day window as `HomeWeekSummary`.
    spend_cents: int = 0


class HomeTeamSummary(BaseModel):
    total: int
    ready: int
    working: int
    needs_attention: int
    # Sum of `spend_cents` across the listed agents, so the header total and
    # the rows under it always reconcile. Spend stamped to an archived expert
    # is therefore excluded, as is unattributed spend.
    spend_cents: int = 0


class HomeDailyActivity(BaseModel):
    date: date
    completed_count: int
    review_count: int
    failed_count: int


class HomeWeekSummary(BaseModel):
    run_count: int
    completed_count: int
    review_count: int
    failed_count: int
    total_runtime_seconds: float
    # Runs that actually contributed to `total_runtime_seconds`; dividing by
    # `run_count` would bias an average down with in-flight/stats-less runs.
    timed_run_count: int
    total_cost_cents: int
    credits_balance: int | None
    daily: list[HomeDailyActivity]


class HomeWorkActor(BaseModel):
    # "expert" = a hired expert did it, "workflow" = a library workflow ran on
    # its own, "autopilot" = the default copilot assistant.
    kind: Literal["expert", "workflow", "autopilot"]
    name: str
    expert: HomeExpert | None = None
    # A workflow has no avatar of its own, so its library picture stands in.
    image_url: str | None = None
    link: str | None = None


class HomeRecentWorkItem(BaseModel):
    id: str
    category: Literal["file", "integration", "schedule"]
    event_type: str
    title: str
    occurred_at: datetime
    provider: str | None = None
    file_id: str | None = None
    mime_type: str | None = None
    # The copilot thread the item came out of, when there was one.
    session_title: str | None = None
    link: str | None = None


class HomeRecentWorkGroup(BaseModel):
    """Everything one actor did this week: the runs it finished and the
    durable things it produced."""

    actor: HomeWorkActor
    latest_at: datetime
    runs: list[HomeBriefingOutcome] = Field(default_factory=list)
    items: list[HomeRecentWorkItem] = Field(default_factory=list)
    # Week totals per kind, uncapped, so the header can state how much the
    # actor did even when the rows below are a slice of it.
    run_count: int = 0
    file_count: int = 0
    integration_count: int = 0
    schedule_count: int = 0


class HomeRecentWork(BaseModel):
    window_started_at: datetime | None = None
    # Counted apart, like the briefing's: a run whose step failed is not a
    # plain completion.
    completed_count: int = 0
    completed_with_errors_count: int = 0
    failed_count: int = 0
    groups: list[HomeRecentWorkGroup] = Field(default_factory=list)
    total_count: int = 0


class HomeDashboardResponse(BaseModel):
    generated_at: datetime
    timezone: str
    attention: list[HomeAttentionItem]
    briefing: HomeBriefing
    active_tasks: list[HomeActiveTask]
    upcoming_tasks: list[HomeUpcomingTask]
    team: HomeTeamSummary
    agents: list[HomeAgentStatus]
    week: HomeWeekSummary
    # Optional with a default so pre-existing clients (and their fixtures)
    # keep validating; the backend always populates it.
    recent_work: HomeRecentWork = Field(default_factory=HomeRecentWork)
    schedules_unavailable: bool = Field(
        default=False,
        description=(
            "The scheduler didn't answer, so upcoming_tasks is unknown rather "
            "than empty"
        ),
    )
