"""Reads behind the tasks API, in bulk: a fixed number of queries whatever the
number of tasks. The task reads themselves must succeed; the rest (approval
cards, schedules, ideas, names, the old Home's rows) cost their part of the
page when they fail, never the page."""

import asyncio
import logging
from collections.abc import Sequence
from datetime import datetime, timedelta

from autogpt_libs.auth.models import RequestContext
from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel

from backend.api.features.experts import experts_db
from backend.api.features.graph_executions.review.model import PendingHumanReviewModel
from backend.api.features.home.helpers import parse_datetime
from backend.api.features.home.models import HomeAttentionItem
from backend.api.features.home.service import build_attention_items
from backend.api.features.onboarding_dump import suggested_tasks
from backend.data import expert_task_reads, expert_tasks
from backend.data import human_review as review_db
from backend.data.expert_task_models import (
    ExpertTask,
    ExpertTaskEvent,
    ExpertTaskLink,
)
from backend.executor.scheduler import CopilotTurnJobInfo, GraphExecutionJobInfo
from backend.util.clients import get_scheduler_client
from backend.util.settings import Settings

from .feed import compose_home_feed, to_ideas
from .models import HomeFeed, HomeIdea, TaskDetail, TaskExpert, TaskView
from .receipt import ReceiptReads, compose_receipt, read_receipt
from .views import TaskCadence, ViewInputs, task_detail, task_view

logger = logging.getLogger(__name__)
settings = Settings()

OPEN_LIMIT = 100
"""Working and scheduled tasks, newest first; asks are read apart."""
WAITING_LIMIT = 500
FINISHED_LIMIT = 50
_UNASKING = [ExpertTaskStatus.WORKING, ExpertTaskStatus.SCHEDULED]
_WEEK = timedelta(days=7)
_LOG_ID_CHARS = 12


class _People(BaseModel):
    experts: dict[str, TaskExpert]
    """Everyone the user has hired, archived included, by id."""
    roster: list[TaskExpert]
    """Those still on the team, in the order they joined."""


class _FeedReads(BaseModel):
    open_tasks: list[ExpertTask]
    finished: list[ExpertTask]
    finished_this_week: int
    people: _People
    attention: list[HomeAttentionItem]
    receipt: ReceiptReads | None = None


async def load_home_feed(
    user_id: str, now: datetime, ctx: RequestContext | None = None
) -> HomeFeed:
    """The Home feed: open tasks, the newest finished, who is on the team and
    what else needs the customer, and in a trial's last day its receipt.
    Ideas are read only on a quiet day, or for a receipt with nothing done."""
    reads = await _read_feed(user_id, now, ctx)
    receipt = reads.receipt
    tasks = [*reads.open_tasks, *reads.finished, *(receipt.tasks if receipt else [])]
    inputs = await load_inputs(user_id, tasks, reads.people.experts)

    def compose(ideas: list[HomeIdea]) -> HomeFeed:
        return compose_home_feed(
            open_tasks=reads.open_tasks,
            finished_tasks=reads.finished,
            finished_this_week=reads.finished_this_week,
            inputs=inputs,
            roster=reads.people.roster,
            ideas=ideas,
            attention=reads.attention,
        )

    feed = compose([])
    quiet = not feed.cards and not feed.attention
    ideas = (
        await _ideas(user_id, reads.people.experts)
        if quiet or (receipt is not None and receipt.is_empty)
        else []
    )
    if quiet:
        feed = compose(ideas)
    if receipt is not None:
        feed.receipt = compose_receipt(receipt, inputs, next(iter(ideas), None))
    return feed


async def _read_feed(
    user_id: str, now: datetime, ctx: RequestContext | None
) -> _FeedReads:
    reads, receipt = await asyncio.gather(
        _read_tasks(user_id, now, ctx), read_receipt(user_id, now)
    )
    return reads.model_copy(update={"receipt": receipt})


async def _read_tasks(
    user_id: str, now: datetime, ctx: RequestContext | None
) -> _FeedReads:
    """Asks are read apart from working and scheduled tasks, so however many
    repeats pile up, no ask drops off Home."""
    waiting, unasking, finished, week, people, attention = await asyncio.gather(
        expert_task_reads.list_waiting_tasks(user_id, limit=WAITING_LIMIT),
        expert_tasks.list_expert_tasks(user_id, statuses=_UNASKING, limit=OPEN_LIMIT),
        expert_task_reads.list_finished_tasks(user_id, limit=FINISHED_LIMIT),
        expert_task_reads.count_finished_tasks(user_id, now - _WEEK),
        _people(user_id),
        build_attention_items(user_id=user_id, ctx=ctx, now=now),
    )
    return _FeedReads(
        open_tasks=[*waiting, *unasking],
        finished=finished,
        finished_this_week=week,
        people=people,
        attention=attention,
    )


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
    reviews, jobs = await asyncio.gather(
        _waiting_reviews(user_id, review_ids), _turn_jobs(user_id, scheduled, links)
    )
    return ViewInputs(
        links=links,
        chats=chats,
        reviews=reviews,
        experts=experts,
        next_runs={
            task_id: run
            for task_id, task_jobs in jobs.items()
            if (run := _next_run(task_jobs)) is not None
        },
        cadences={
            task_id: cadence
            for task_id, task_jobs in jobs.items()
            if (cadence := _cadence(task_jobs)) is not None
        },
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


async def _turn_jobs(
    user_id: str,
    scheduled: Sequence[ExpertTask],
    links: dict[str, list[ExpertTaskLink]],
) -> dict[str, list[CopilotTurnJobInfo]]:
    """Each scheduled task's jobs: those of its routine or follow-up. Asks
    the scheduler only when a task is scheduled."""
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
    return {task.id: _jobs_of(links.get(task.id, []), jobs) for task in scheduled}


def _jobs_of(
    links: Sequence[ExpertTaskLink],
    jobs: Sequence[GraphExecutionJobInfo | CopilotTurnJobInfo],
) -> list[CopilotTurnJobInfo]:
    refs = {link.ref_id for link in links if link.kind in ("routine", "followup")}
    return [
        job
        for job in jobs
        if isinstance(job, CopilotTurnJobInfo)
        and refs & {job.id, job.schedule_id, job.routine_id}
    ]


def _next_run(jobs: Sequence[CopilotTurnJobInfo]) -> datetime | None:
    runs = [
        run for job in jobs if (run := parse_datetime(job.next_run_time)) is not None
    ]
    return min(runs, default=None)


def _cadence(jobs: Sequence[CopilotTurnJobInfo]) -> TaskCadence | None:
    """The crons a task runs on, in the zone of its jobs. A one-off has none."""
    repeating = [job for job in jobs if job.cron]
    if not repeating:
        return None
    return TaskCadence(
        crons=sorted({job.cron for job in repeating if job.cron}),
        timezone=repeating[0].timezone,
    )


async def _ideas(user_id: str, experts: dict[str, TaskExpert]) -> list[HomeIdea]:
    try:
        suggested = await suggested_tasks.get_suggested_tasks(user_id)
    except Exception:
        logger.warning(f"Tasks could not load ideas for {user_id[:_LOG_ID_CHARS]}")
        return []
    return to_ideas(suggested.tasks, experts)
