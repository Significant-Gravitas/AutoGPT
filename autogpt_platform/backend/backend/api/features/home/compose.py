from datetime import datetime

from backend.api.features.experts.models import Expert
from backend.api.features.experts.team_expert_attention import TeamExpertNeed
from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.api.features.library.model import LibraryAgentRef
from backend.copilot.briefing.models import BriefingContent
from backend.copilot.model import ChatSessionInfo
from backend.copilot.scheduled_chats.service import PausedScheduledChat
from backend.data.activity_event import ActivityEvent
from backend.data.execution import ExecutionStatus, GraphExecutionMeta
from backend.data.execution_cost_summary import UserExecutionCostSummary
from backend.executor.scheduler import CopilotTurnJobInfo, GraphExecutionJobInfo

from .activity import compose_active_tasks, compose_upcoming_tasks, compose_week_summary
from .agents import compose_agent_statuses, compose_team_summary
from .attention import compose_attention_items
from .briefing import compose_briefing
from .helpers import (
    agent_refs_by_graph,
    experts_by_graph,
    experts_by_schedule,
    next_runs_by_expert,
)
from .models import HomeDashboardResponse
from .recent_work import compose_recent_work


def compose_home_dashboard(
    *,
    now: datetime,
    experts: list[Expert],
    executions: list[GraphExecutionMeta],
    reviews: list[PendingHumanReviewModel],
    schedules: list[GraphExecutionJobInfo | CopilotTurnJobInfo],
    library_refs: list[LibraryAgentRef],
    cost_summary: UserExecutionCostSummary,
    credits_balance: int | None,
    timezone_name: str,
    questions: list[ChatSessionInfo] | None = None,
    persisted_briefing: BriefingContent | None = None,
    work_events: list[ActivityEvent] | None = None,
    session_titles: dict[str, str | None] | None = None,
    paused_chats: list[PausedScheduledChat] | None = None,
    team_expert_needs: list[TeamExpertNeed] | None = None,
    team_experts_asking: list[Expert] | None = None,
    schedules_unavailable: bool = False,
    organization_id: str | None = None,
) -> HomeDashboardResponse:
    hired = [
        expert
        for expert in experts
        if not expert.is_template and not expert.is_archived
    ]
    expert_by_id = {expert.id: expert for expert in hired}
    graph_schedules = [
        schedule
        for schedule in schedules
        if isinstance(schedule, GraphExecutionJobInfo)
    ]
    agent_by_graph = agent_refs_by_graph(hired, library_refs, graph_schedules)
    expert_by_schedule = experts_by_schedule(hired, graph_schedules)
    running_expert_ids = {
        execution.expert_id
        for execution in executions
        if execution.expert_id
        and execution.status in {ExecutionStatus.RUNNING, ExecutionStatus.QUEUED}
    }
    agents = compose_agent_statuses(
        experts=hired,
        running_expert_ids=running_expert_ids,
        next_run_by_expert=next_runs_by_expert(graph_schedules, expert_by_schedule),
        spend_by_expert={
            rollup.expert_id: rollup.cost_cents for rollup in cost_summary.by_expert
        },
    )

    return HomeDashboardResponse(
        generated_at=now,
        timezone=timezone_name,
        attention=compose_attention_items(
            now=now,
            experts=hired,
            reviews=reviews,
            schedules=schedules,
            credits_balance=credits_balance,
            questions=questions,
            paused_chats=paused_chats,
            team_expert_needs=team_expert_needs,
            team_experts_asking=team_experts_asking,
        ),
        briefing=compose_briefing(
            now=now,
            executions=executions,
            expert_by_id=expert_by_id,
            agent_by_graph=agent_by_graph,
            persisted=persisted_briefing,
        ),
        active_tasks=compose_active_tasks(
            executions, expert_by_id, agent_by_graph, experts_by_graph(hired)
        ),
        upcoming_tasks=compose_upcoming_tasks(
            schedules, expert_by_schedule, agent_by_graph
        ),
        team=compose_team_summary(agents),
        agents=agents,
        week=compose_week_summary(cost_summary, credits_balance),
        recent_work=compose_recent_work(
            now=now,
            executions=executions,
            events=work_events or [],
            expert_by_id=expert_by_id,
            agent_by_graph=agent_by_graph,
            session_titles=session_titles or {},
            organization_id=organization_id,
        ),
        schedules_unavailable=schedules_unavailable,
    )
