"""Rows for tests of tasks against the real database: a user, a chat, a task.

Connects this process's Prisma client when it is not connected yet, so a test
needs no ``server`` fixture. Deleting the user removes everything it owns.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from uuid import uuid4

from autogpt_libs.auth.models import RequestContext
from prisma.enums import ExpertTaskOrigin, ExpertTaskStatus
from prisma.models import ChatSession, Expert, ExpertTask, Team, User

from backend.api.features.orgs.db import create_org
from backend.data import db, expert_tasks
from backend.data.expert_access import owner_access_where
from backend.data.expert_task_models import ExpertTaskDraft, ExpertTaskStep
from backend.data.tenancy import tenancy_for_new_row


@asynccontextmanager
async def task_user() -> AsyncIterator[str]:
    """A fresh user, deleted with everything it owns afterwards."""
    if not db.is_connected():
        await db.connect()
    user_id = str(uuid4())
    await User.prisma().create(
        data={"id": user_id, "email": f"{user_id}@example.invalid"}
    )
    try:
        yield user_id
    finally:
        await User.prisma().delete_many(where={"id": user_id})


async def personal_ctx(user_id: str) -> RequestContext:
    """A request in the user's personal organization, as its owner."""
    organization_id, _ = await tenancy_for_new_row(user_id, None)
    return RequestContext(
        user_id=user_id,
        org_id=organization_id,
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=False,
        is_team_admin=True,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


async def new_team_org(user_id: str) -> tuple[str, str]:
    """A team organization the user owns, and its default team."""
    org = await create_org("Acme", f"acme-{uuid4().hex[:12]}", user_id)
    team = await Team.prisma().find_first(where={"orgId": org.id, "isDefault": True})
    assert team is not None
    return org.id, team.id


async def new_chat(
    user_id: str,
    expert_id: str | None = None,
    *,
    title: str | None = None,
    organization_id: str | None = None,
    team_id: str | None = None,
) -> str:
    """A chat of the user's, in *organization_id* and *team_id*, else their
    personal organization and its default team; *title* is the one its
    first message gave it."""
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )
    row = await ChatSession.prisma().create(
        data={
            "userId": user_id,
            "organizationId": organization_id,
            "teamId": team_id,
            **({"expertId": expert_id} if expert_id else {}),
            **({"title": title} if title else {}),
        }
    )
    return row.id


async def new_expert(
    user_id: str, organization_id: str | None = None, team_id: str | None = None
) -> str:
    """A private Expert of the user's, hired into *organization_id* and
    *team_id*, else their personal organization and its default team: one
    the access rule finds as theirs."""
    organization_id, team_id = await tenancy_for_new_row(
        user_id, organization_id, team_id
    )
    row = await Expert.prisma().create(
        data={
            **owner_access_where(user_id),
            "organizationId": organization_id,
            "teamId": team_id,
            "name": "Scout",
            "role": "Research",
            "identity": "Finds things out.",
        }
    )
    return row.id


async def new_task(
    draft: ExpertTaskDraft, status: ExpertTaskStatus = ExpertTaskStatus.WORKING
) -> str:
    """The draft saved as a task in *status*."""
    task = await expert_tasks.create_expert_task(draft)
    await ExpertTask.prisma().update(where={"id": task.id}, data={"status": status})
    return task.id


def task_draft(
    user_id: str,
    session_id: str,
    *,
    origin_ref: str = "call-1",
    origin: ExpertTaskOrigin = ExpertTaskOrigin.TODO_LIST,
    steps: tuple[str, ...] = ("Find flights", "Book the hotel"),
    **fields: object,
) -> ExpertTaskDraft:
    return ExpertTaskDraft.model_validate(
        {
            "user_id": user_id,
            "session_id": session_id,
            "origin": origin,
            "origin_ref": origin_ref,
            "title": "Plan the trip",
            "steps": [ExpertTaskStep(name=name) for name in steps],
            **fields,
        }
    )
