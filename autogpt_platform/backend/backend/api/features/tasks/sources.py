"""Reads behind the tasks API, in bulk: a fixed number of queries whatever the
number of tasks. The task reads themselves must succeed; the rest (what the
views need besides the tasks, read by ``view_reads``, ideas, names, the old
Home's rows) cost their part of the page when they fail, never the page."""

import asyncio
import logging
from collections.abc import Sequence
from datetime import datetime, timedelta

from autogpt_libs.auth.models import RequestContext
from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel

from backend.api.features.experts import experts_db
from backend.api.features.home.models import HomeAttentionItem
from backend.api.features.home.service import build_attention_items
from backend.api.features.onboarding_dump import suggested_tasks
from backend.data import expert_task_reads, expert_tasks
from backend.data.expert_task_models import ExpertTask, ExpertTaskEvent

from .feed import compose_home_feed, is_quiet, to_ideas
from .models import HomeFeed, HomeIdea, TaskDetail, TaskExpert, TaskView
from .receipt import ReceiptReads, compose_receipt, read_receipt
from .view_reads import load_inputs
from .views import task_detail, task_view

logger = logging.getLogger(__name__)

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
    inputs = await load_inputs(user_id, tasks, reads.people.experts, home=True)

    def compose(ideas: list[HomeIdea]) -> HomeFeed:
        return compose_home_feed(
            open_tasks=reads.open_tasks,
            finished_tasks=reads.finished,
            finished_this_week=reads.finished_this_week,
            inputs=inputs,
            roster=reads.people.roster,
            ideas=ideas,
            now=now,
            attention=reads.attention,
        )

    feed = compose([])
    quiet = is_quiet(feed.cards, feed.attention)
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
        build_attention_items(
            user_id=user_id,
            ctx=ctx,
            now=now,
            organization_id=ctx.org_id if ctx else None,
            team_id=ctx.team_id if ctx else None,
        ),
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
            job_title=identity.job_title,
            avatar_url=identity.avatar_url,
        )
        for identity in identities
    }
    joined = sorted(
        (identity for identity in identities if not identity.is_archived),
        key=lambda identity: (identity.created_at is None, identity.created_at),
    )
    return _People(experts=experts, roster=[experts[i.id] for i in joined])


async def _ideas(user_id: str, experts: dict[str, TaskExpert]) -> list[HomeIdea]:
    try:
        suggested = await suggested_tasks.get_suggested_tasks(user_id)
    except Exception:
        logger.warning(f"Tasks could not load ideas for {user_id[:_LOG_ID_CHARS]}")
        return []
    return to_ideas(suggested.tasks, experts)
