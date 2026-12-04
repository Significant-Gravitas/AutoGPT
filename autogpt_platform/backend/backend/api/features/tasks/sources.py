"""Reads behind the tasks API, in bulk: a fixed number of queries whatever the
number of tasks. The task reads themselves must succeed; the rest (approval
cards, schedules, ideas, names) cost their part of a card when they fail,
never the page."""

import asyncio
import logging
from collections.abc import Sequence
from datetime import datetime, timedelta

from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel

from backend.api.features.experts import experts_db
from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.api.features.home.helpers import parse_datetime
from backend.api.features.onboarding_dump import suggested_tasks
from backend.data import expert_task_reads, expert_tasks
from backend.data import human_review as review_db
from backend.data.expert_task_models import (
    OPEN_STATUSES,
    ExpertTask,
    ExpertTaskEvent,
    ExpertTaskLink,
)
from backend.executor.scheduler import CopilotTurnJobInfo, GraphExecutionJobInfo
from backend.util.clients import get_scheduler_client
from backend.util.settings import Settings

from .feed import compose_home_feed, to_ideas
from .models import HomeFeed, HomeIdea, TaskDetail, TaskExpert, TaskView
from .views import ViewInputs, task_detail, task_view

logger = logging.getLogger(__name__)
settings = Settings()

OPEN_LIMIT = 100
FINISHED_LIMIT = 50
_WEEK = timedelta(days=7)
_LOG_ID_CHARS = 12


class _People(BaseModel):
    experts: dict[str, TaskExpert]
    """Everyone the user has hired, archived included, by id."""
    roster: list[TaskExpert]
    """Those still on the team, in the order they joined."""


async def load_home_feed(user_id: str, now: datetime) -> HomeFeed:
    """The Home feed: open tasks, the newest finished, and who is on the team.
    Ideas are read only on a quiet day, when the feed has no card."""
    open_tasks, finished, week, people = await asyncio.gather(
        expert_tasks.list_expert_tasks(
            user_id, statuses=sorted(OPEN_STATUSES), limit=OPEN_LIMIT
        ),
        expert_task_reads.list_finished_tasks(user_id, limit=FINISHED_LIMIT),
        expert_task_reads.count_finished_tasks(user_id, now - _WEEK),
        _people(user_id),
    )
    inputs = await load_inputs(user_id, [*open_tasks, *finished], people.experts)

    def compose(ideas: list[HomeIdea]) -> HomeFeed:
        return compose_home_feed(
            open_tasks=open_tasks,
            finished_tasks=finished,
            finished_this_week=week,
            inputs=inputs,
            roster=people.roster,
            ideas=ideas,
        )

    feed = compose([])
    if feed.cards:
        return feed
    return compose(await _ideas(user_id, people.experts))


async def load_views(user_id: str, tasks: Sequence[ExpertTask]) -> list[TaskView]:
    """*tasks* as the chat card shows them, in the order given."""
    people = await _people(user_id)
    inputs = await load_inputs(user_id, tasks, people.experts)
    return [task_view(task, inputs) for task in tasks]


async def load_detail(
    user_id: str, task: ExpertTask, events: Sequence[ExpertTaskEvent]
) -> TaskDetail:
    people = await _people(user_id)
    inputs = await load_inputs(user_id, [task], people.experts)
    return task_detail(task, inputs, list(events))


async def load_inputs(
    user_id: str, tasks: Sequence[ExpertTask], experts: dict[str, TaskExpert]
) -> ViewInputs:
    """Links, chats, waiting approval cards and next runs for *tasks*."""
    links, chats = await asyncio.gather(
        expert_task_reads.list_links_for_tasks([task.id for task in tasks], user_id),
        expert_task_reads.get_task_chats(user_id, [task.session_id for task in tasks]),
    )
    open_ids = {task.id for task in tasks if task.is_open}
    review_ids = sorted(
        {
            link.ref_id
            for task_id, task_links in links.items()
            if task_id in open_ids
            for link in task_links
            if link.kind == "approval" and link.state in (None, "waiting")
        }
    )
    scheduled = [task for task in tasks if task.status == ExpertTaskStatus.SCHEDULED]
    reviews, next_runs = await asyncio.gather(
        _waiting_reviews(user_id, review_ids), _next_runs(user_id, scheduled, links)
    )
    return ViewInputs(
        links=links,
        chats=chats,
        reviews=reviews,
        experts=experts,
        next_runs=next_runs,
    )


async def _people(user_id: str) -> _People:
    try:
        identities = await experts_db.list_expert_identities(user_id)
    except Exception:
        logger.warning(f"Tasks could not load the team of {user_id[:_LOG_ID_CHARS]}")
        return _People(experts={}, roster=[])
    experts = {
        identity.id: TaskExpert(
            id=identity.id,
            name=identity.name,
            role=identity.role,
            avatar_url=identity.avatar_url,
        )
        for identity in identities
    }
    joined = sorted(
        (identity for identity in identities if not identity.is_archived),
        key=lambda identity: (identity.created_at is None, identity.created_at),
    )
    return _People(experts=experts, roster=[experts[i.id] for i in joined])


async def _waiting_reviews(
    user_id: str, review_ids: list[str]
) -> dict[str, PendingHumanReviewModel]:
    if not review_ids:
        return {}
    try:
        reviews = await review_db.get_reviews_by_node_exec_ids(review_ids, user_id)
    except Exception:
        logger.warning(
            f"Tasks could not load approval cards for {user_id[:_LOG_ID_CHARS]}"
        )
        return {}
    return {
        review_id: review
        for review_id, review in reviews.items()
        if str(review.status) == "WAITING"
    }


async def _next_runs(
    user_id: str,
    scheduled: Sequence[ExpertTask],
    links: dict[str, list[ExpertTaskLink]],
) -> dict[str, datetime]:
    """Each scheduled task's next run, from the jobs of its routine or
    follow-up. Asks the scheduler only when a task is scheduled."""
    if not scheduled:
        return {}
    try:
        jobs = await asyncio.wait_for(
            get_scheduler_client().get_execution_schedules(user_id=user_id),
            timeout=settings.config.schedule_read_timeout_seconds,
        )
    except Exception:
        logger.warning(f"Tasks could not load schedules for {user_id[:_LOG_ID_CHARS]}")
        return {}
    runs = {task.id: _next_run(links.get(task.id, []), jobs) for task in scheduled}
    return {task_id: run for task_id, run in runs.items() if run is not None}


def _next_run(
    links: Sequence[ExpertTaskLink],
    jobs: Sequence[GraphExecutionJobInfo | CopilotTurnJobInfo],
) -> datetime | None:
    refs = {link.ref_id for link in links if link.kind in ("routine", "followup")}
    runs = [
        run
        for job in jobs
        if job.kind == "copilot_turn"
        and refs & {job.id, job.schedule_id, job.routine_id}
        and (run := parse_datetime(job.next_run_time)) is not None
    ]
    return min(runs, default=None)


async def _ideas(user_id: str, experts: dict[str, TaskExpert]) -> list[HomeIdea]:
    try:
        suggested = await suggested_tasks.get_suggested_tasks(user_id)
    except Exception:
        logger.warning(f"Tasks could not load ideas for {user_id[:_LOG_ID_CHARS]}")
        return []
    return to_ideas(suggested.tasks, experts)
