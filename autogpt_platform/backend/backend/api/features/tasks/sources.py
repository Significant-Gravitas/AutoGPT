"""Reads behind the tasks API, in bulk: a fixed number of queries whatever the
number of tasks. The task reads themselves must succeed; the rest (what the
views need besides the tasks, read by ``view_reads``, ideas, names, the old
Home's rows) cost their part of the page when they fail, never the page.

Home is the workspace in view: the tasks whose chat is in its organization
and teams, by the rule dev's Home reads with (``home_team_ids``), and the
Experts of that organization. Ideas and the trial receipt come from the
person's own onboarding and trial, so only their personal Home shows them."""

import asyncio
import logging
from collections.abc import Sequence
from datetime import datetime, timedelta

from autogpt_libs.auth.models import RequestContext
from prisma.enums import ExpertTaskStatus
from pydantic import BaseModel

from backend.api.features.experts import experts_db
from backend.api.features.home.models import HomeAttentionItem
from backend.api.features.home.service import (
    build_attention_items,
    home_team_ids,
    is_personal_workspace,
)
from backend.api.features.onboarding_dump import suggested_tasks
from backend.api.features.orgs.db import get_user_default_team
from backend.data import expert_task_reads, expert_tasks
from backend.data.expert_task_models import ExpertTask, ExpertTaskEvent
from backend.data.expert_task_scope import TaskScope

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


class _Workspace(BaseModel):
    """The Home in view: the tasks it keeps, and whether it is the person's
    own."""

    scope: TaskScope
    team_id: str | None
    personal: bool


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
    Ideas are read only on a quiet day, or for a receipt with nothing done,
    and only on the person's own Home. Without *ctx* it is their personal
    Home."""
    workspace = await _workspace(user_id, ctx)
    reads = await _read_feed(user_id, now, ctx, workspace)
    receipt = reads.receipt
    tasks = [*reads.open_tasks, *reads.finished, *(receipt.tasks if receipt else [])]
    inputs = await load_inputs(
        user_id, tasks, reads.people.experts, home=True, scope=workspace.scope
    )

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
        await _ideas(user_id, reads.people.experts, workspace.scope.organization_id)
        if workspace.personal and (quiet or (receipt is not None and receipt.is_empty))
        else []
    )
    if quiet:
        feed = compose(ideas)
    if receipt is not None:
        feed.receipt = compose_receipt(receipt, inputs, next(iter(ideas), None))
    return feed


async def _workspace(user_id: str, ctx: RequestContext | None) -> _Workspace:
    """The workspace *ctx* names, else the person's personal organization."""
    organization_id = ctx.org_id if ctx else None
    team_id = ctx.team_id if ctx else None
    if organization_id is None:
        organization_id, _ = await get_user_default_team(user_id)
    if organization_id is None:
        raise RuntimeError(f"No organization for {user_id[:_LOG_ID_CHARS]}")
    personal, team_ids = await asyncio.gather(
        is_personal_workspace(user_id, organization_id),
        home_team_ids(user_id, organization_id, team_id),
    )
    return _Workspace(
        scope=TaskScope(
            organization_id=organization_id,
            team_ids=team_ids,
            org_space=team_id is None,
        ),
        team_id=team_id,
        personal=personal,
    )


async def _read_feed(
    user_id: str, now: datetime, ctx: RequestContext | None, workspace: _Workspace
) -> _FeedReads:
    reads, receipt = await asyncio.gather(
        _read_tasks(user_id, now, ctx, workspace),
        _receipt(user_id, now, workspace),
    )
    return reads.model_copy(update={"receipt": receipt})


async def _receipt(
    user_id: str, now: datetime, workspace: _Workspace
) -> ReceiptReads | None:
    """The trial's receipt, on the person's own Home only."""
    if not workspace.personal:
        return None
    return await read_receipt(user_id, now, workspace.scope)


async def _read_tasks(
    user_id: str, now: datetime, ctx: RequestContext | None, workspace: _Workspace
) -> _FeedReads:
    """Asks are read apart from working and scheduled tasks, so however many
    repeats pile up, no ask drops off Home."""
    scope = workspace.scope
    waiting, unasking, finished, week, people, attention = await asyncio.gather(
        expert_task_reads.list_waiting_tasks(user_id, scope=scope, limit=WAITING_LIMIT),
        expert_tasks.list_expert_tasks(
            user_id, statuses=_UNASKING, limit=OPEN_LIMIT, scope=scope
        ),
        expert_task_reads.list_finished_tasks(
            user_id, scope=scope, limit=FINISHED_LIMIT
        ),
        expert_task_reads.count_finished_tasks(user_id, now - _WEEK, scope=scope),
        _people(user_id, scope.organization_id),
        build_attention_items(
            user_id=user_id,
            ctx=ctx,
            now=now,
            organization_id=scope.organization_id,
            team_id=workspace.team_id,
            team_ids=scope.team_ids,
            personal_workspace=workspace.personal,
        ),
    )
    return _FeedReads(
        open_tasks=[*waiting, *unasking],
        finished=finished,
        finished_this_week=week,
        people=people,
        attention=attention,
    )


async def load_views(
    user_id: str, tasks: Sequence[ExpertTask], organization_id: str | None = None
) -> list[TaskView]:
    """*tasks* as the chat card shows them, in the order given, their Experts
    named from the roster of *organization_id* (else the personal one)."""
    people = await _people(user_id, organization_id)
    inputs = await load_inputs(user_id, tasks, people.experts)
    return [task_view(task, inputs) for task in tasks]


async def load_detail(
    user_id: str,
    task: ExpertTask,
    events: Sequence[ExpertTaskEvent],
    organization_id: str | None = None,
) -> TaskDetail:
    people = await _people(user_id, organization_id)
    inputs = await load_inputs(user_id, [task], people.experts)
    return task_detail(task, inputs, list(events))


async def _people(user_id: str, organization_id: str | None) -> _People:
    """The Experts of *organization_id*'s roster, else the personal one's."""
    try:
        identities = await experts_db.list_expert_identities(
            user_id, organization_id=organization_id
        )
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


async def _ideas(
    user_id: str, experts: dict[str, TaskExpert], organization_id: str
) -> list[HomeIdea]:
    try:
        suggested = await suggested_tasks.get_suggested_tasks(
            user_id, organization_id=organization_id
        )
    except Exception:
        logger.warning(f"Tasks could not load ideas for {user_id[:_LOG_ID_CHARS]}")
        return []
    return to_ideas(suggested.tasks, experts)
