"""What the team is doing, from the task records (never the Experts' chats).

Otto's answer to "what is everyone working on": each open task, and those
finished in the last week, with whose it is and where it stands, of the
organization and team the chat is in, as Home shows them there. A chat that
others read (`expert_reach.own_team_only`) gets its own team's only, as dev's
roster does. Only while tasks are on for the user, and only in Otto's own
chats; the engines declare this tool only then.
"""

import logging
from datetime import UTC, datetime, timedelta
from typing import Any

from prisma.enums import ExpertTaskStatus

from backend.copilot.expert_reach import own_team_only
from backend.copilot.model import ChatSession
from backend.copilot.tasks.gating import tasks_enabled
from backend.data.db_accessors import expert_tasks_db, experts_db
from backend.data.expert_task_models import OPEN_STATUSES, ExpertTask
from backend.data.expert_task_scope import TaskScope

from .base import BaseTool
from .models import ErrorResponse, TeamTaskInfo, TeamTasksResponse, ToolResponseBase

logger = logging.getLogger(__name__)

_OPEN_LIMIT = 50
_FINISHED_LIMIT = 20
_FINISHED_WITHIN = timedelta(days=7)
_STATUS_WORDS = {
    ExpertTaskStatus.WORKING: "Working",
    ExpertTaskStatus.NEEDS_YOU: "Needs you",
    ExpertTaskStatus.SCHEDULED: "Scheduled",
    ExpertTaskStatus.STUCK: "Stuck",
    ExpertTaskStatus.DONE: "Done",
    ExpertTaskStatus.CANCELLED: "Cancelled",
}


class ListTeamTasksTool(BaseTool):
    """List the team's tasks from their records."""

    @property
    def name(self) -> str:
        return "list_team_tasks"

    @property
    def requires_auth(self) -> bool:
        return True

    @property
    def description(self) -> str:
        return (
            "List what the team is doing: every open task and those finished in "
            "the last week, with whose each is, its status and what it waits "
            "on. Call this when asked what the team or an expert is doing, "
            "instead of reading their chats."
        )

    @property
    def parameters(self) -> dict[str, Any]:
        return {"type": "object", "properties": {}}

    async def _execute(
        self, user_id: str | None, session: ChatSession, **kwargs: Any
    ) -> ToolResponseBase:
        session_id = session.session_id
        if not user_id or not await tasks_enabled(user_id):
            return ErrorResponse(message="Tasks are off.", session_id=session_id)
        try:
            tasks = await _team_tasks(user_id, session)
            names = await _expert_names(user_id, session)
        except Exception:
            logger.warning("Could not read the team's tasks", exc_info=True)
            return ErrorResponse(
                message="Could not load the team's tasks right now. Try again.",
                session_id=session_id,
            )
        rows = [_row(task, names) for task in tasks]
        return TeamTasksResponse(
            message=_summary(rows), tasks=rows, session_id=session_id
        )


async def _scope(user_id: str, session: ChatSession) -> TaskScope | None:
    """Home's scope for the chat's place; in a chat others read, its own team
    only (or the organization's own space, for a chat in it)."""
    if session.organization_id is None or not own_team_only(session):
        return await expert_tasks_db().chat_task_scope(
            user_id, session.organization_id, session.team_id
        )
    return TaskScope(
        organization_id=session.organization_id,
        team_ids=[session.team_id] if session.team_id else [],
        org_space=session.team_id is None,
    )


async def _expert_names(user_id: str, session: ChatSession) -> dict[str, str]:
    """The names of the Experts of the chat's organization, those let go too."""
    experts = await experts_db().list_expert_identities(
        user_id, organization_id=session.organization_id
    )
    return {expert.id: expert.name for expert in experts}


async def _team_tasks(user_id: str, session: ChatSession) -> list[ExpertTask]:
    db = expert_tasks_db()
    scope = await _scope(user_id, session)
    open_tasks = await db.list_expert_tasks(
        user_id, statuses=sorted(OPEN_STATUSES), limit=_OPEN_LIMIT, scope=scope
    )
    finished = await db.list_expert_tasks(
        user_id,
        statuses=[ExpertTaskStatus.DONE],
        since=datetime.now(UTC) - _FINISHED_WITHIN,
        limit=_FINISHED_LIMIT,
        scope=scope,
    )
    return sorted(
        [*open_tasks, *finished], key=lambda task: task.updated_at, reverse=True
    )


def _row(task: ExpertTask, names: dict[str, str]) -> TeamTaskInfo:
    return TeamTaskInfo(
        task_id=task.id,
        title=task.title,
        status=task.status.value,
        expert_id=task.expert_id,
        expert_name=names.get(task.expert_id or "", "Otto"),
        waiting_on=task.waiting_on,
        standing=task.standing,
        steps_done=sum(step.state == "done" for step in task.steps),
        steps_total=len(task.steps),
        updated_at=task.updated_at,
        finished_at=task.finished_at,
    )


def _summary(rows: list[TeamTaskInfo]) -> str:
    if not rows:
        return "No tasks yet: nobody on the team has open or recently finished work."
    lines = [
        f'"{row.title}" ({row.expert_name}): '
        f"{_STATUS_WORDS[ExpertTaskStatus(row.status)]}"
        + (f", waiting on {row.waiting_on}" if row.waiting_on else "")
        for row in rows
    ]
    return f"{len(rows)} task(s): " + "; ".join(lines)
