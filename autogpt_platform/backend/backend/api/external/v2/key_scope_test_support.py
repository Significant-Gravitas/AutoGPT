"""What the v2 key-scope tests against Postgres share (`pinned_key_db_test.py`,
`personal_key_db_test.py`): one row of each kind a team owns in one place, API
keys, the scheduler's own methods run in process over jobs held in memory, and
the clean-up."""

import uuid
from collections.abc import Iterable
from datetime import datetime, timezone
from unittest.mock import MagicMock

import httpx
from prisma.enums import APIKeyPermission, OwnerType
from pydantic import BaseModel

from backend.api.features.library._add_to_library import library_scope_key
from backend.data import execution as execution_db
from backend.data import graph as graph_db
from backend.data.auth import api_key
from backend.data.db import prisma
from backend.executor.scheduler import (
    GraphExecutionJobArgs,
    GraphExecutionJobInfo,
    Scheduler,
    _visible_to,
)


def secret(place: str) -> str:
    """The input of the run in *place*, which only that place may read."""
    return f"notes only {place} should read"


class Rows(BaseModel):
    """One of each row a team owns, in one place: a team of an organization,
    its home (no team), or none (made before organizations existed)."""

    user: str
    org: str | None
    team: str | None
    graph: str
    graph_version: int
    entry: str
    run: str
    preset: str
    folder: str
    schedule: str


async def make_rows(
    user: str, org: str | None, team: str | None, place: str, *, company: bool
) -> Rows:
    """*user*'s rows in *place*. New work in a company organization belongs to
    its team or the organization; anywhere else, to the user. Without *org*,
    rows as they were written before organizations, with no org or team:
    every save tags its rows now, so those are written as they were then."""
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(name=f"Workflow {place}", description=""), user
        ),
        user,
        organization_id=org,
        team_id=team,
    )
    if org is None:
        await prisma.agentgraph.update_many(
            where={"id": graph.id}, data={"organizationId": None, "teamId": None}
        )
    owner = (
        {"ownerType": OwnerType.TEAM if team else OwnerType.ORG}
        if company
        else {"ownerType": OwnerType.USER, "userId": user}
    )
    entry = await prisma.libraryagent.create(
        data={
            **owner,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "isCreatedByUser": True,
            "organizationId": org,
            "teamId": team,
            "scopeKey": library_scope_key(org, team),
        }
    )
    run = await execution_db.create_graph_execution(
        graph_id=graph.id,
        graph_version=graph.version,
        starting_nodes_input=[],
        inputs={"brief": secret(place)},
        user_id=user,
        organization_id=org,
        team_id=team,
    )
    if org is None:
        await prisma.agentgraphexecution.update(
            where={"id": run.id}, data={"organizationId": None, "teamId": None}
        )
    preset = await prisma.agentpreset.create(
        data={
            "userId": user,
            "name": f"Preset {place}",
            "description": "",
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": org,
            "teamId": team,
        }
    )
    folder = await prisma.libraryfolder.create(
        data={
            "userId": user,
            "name": f"Folder {place}",
            "organizationId": org,
            "teamId": team,
        }
    )
    return Rows(
        user=user,
        org=org,
        team=team,
        graph=graph.id,
        graph_version=graph.version,
        entry=entry.id,
        run=run.id,
        preset=preset.id,
        folder=folder.id,
        schedule=str(uuid.uuid4()),
    )


async def make_key(
    user_id: str, organization_id: str, team_id: str | None = None
) -> str:
    _, plaintext = await api_key.create_api_key(
        name="key scope",
        user_id=user_id,
        permissions=list(APIKeyPermission),
        organization_id=organization_id,
        team_id_restriction=team_id,
    )
    return plaintext


async def clean_up(users: list[str], orgs: list[str]) -> None:
    mine = {"OR": [{"userId": {"in": users}}, {"organizationId": {"in": orgs}}]}
    await prisma.agentpreset.delete_many(where=mine)
    await prisma.libraryfolder.delete_many(where=mine)
    await prisma.agentgraphexecution.delete_many(where=mine)
    await prisma.libraryagent.delete_many(where=mine)
    await prisma.agentgraph.delete_many(where=mine)
    await prisma.user.delete_many(where={"id": {"in": users}})
    await prisma.organization.delete_many(where={"id": {"in": orgs}})


def ids(response: httpx.Response) -> set[str]:
    return {item["id"] for item in response.json()["items"]}


class InProcessScheduler:
    """The scheduler service's own listing, lookup and delete, run in this
    process over ``jobs``, which stand for its jobstore: a weekly schedule for
    each of the rows given. A schedule asked for is only recorded in
    ``added``, and one paused or resumed in ``toggled``."""

    def __init__(self, rows: Iterable[Rows]) -> None:
        self.jobs: dict[str, MagicMock] = {r.schedule: self._job(r) for r in rows}
        self.added: list[dict] = []
        self.toggled: list[str] = []
        self.service = Scheduler(register_system_tasks=False)
        self.service.scheduler = MagicMock(
            get_jobs=lambda jobstore: list(self.jobs.values()),
            get_job=lambda job_id, jobstore: self.jobs.get(job_id),
        )

    async def get_graph_execution_schedules(self, **kwargs):
        return self.service.get_graph_execution_schedules(**kwargs)

    async def get_graph_execution_schedule(self, **kwargs):
        return self.service.get_graph_execution_schedule(**kwargs)

    async def delete_schedule(self, schedule_id: str, user_id: str, **kwargs):
        return self.service.delete_graph_execution_schedule(
            schedule_id, user_id, **kwargs
        )

    async def get_execution_schedules(
        self,
        graph_id: str | None = None,
        user_id: str | None = None,
        organization_id: str | None = None,
        team_ids: list[str] | None = None,
        **_: object,
    ) -> list[GraphExecutionJobInfo]:
        """The listing the Copilot schedule tools read, through the service's
        own visibility rule; the service reads its jobstore's rows directly."""
        infos = [
            GraphExecutionJobInfo.from_db(
                GraphExecutionJobArgs.model_validate(job.kwargs), job
            )
            for job in self.jobs.values()
        ]
        return [
            info
            for info in infos
            if _visible_to(info, user_id, organization_id, team_ids)
            and graph_id in (None, info.graph_id)
        ]

    async def pause_schedule(self, schedule_id: str, user_id: str) -> bool:
        self.toggled.append(schedule_id)
        return True

    async def resume_schedule(self, schedule_id: str, user_id: str) -> bool:
        self.toggled.append(schedule_id)
        return True

    async def add_execution_schedule(self, **kwargs) -> GraphExecutionJobInfo:
        self.added.append(kwargs)
        return GraphExecutionJobInfo(
            id=str(uuid.uuid4()),
            name=kwargs["name"],
            next_run_time="",
            user_id=kwargs["user_id"],
            graph_id=kwargs["graph_id"],
            graph_version=kwargs["graph_version"],
            cron=kwargs["cron"],
            input_data=kwargs["input_data"],
            organization_id=kwargs["organization_id"],
            team_id=kwargs["team_id"],
        )

    def hold(self, rows: Rows) -> None:
        """A weekly schedule for *rows*, made by their user, beside the rest."""
        self.jobs[rows.schedule] = self._job(rows)

    def _job(self, rows: Rows) -> MagicMock:
        job = MagicMock()
        job.id = rows.schedule
        job.name = "Weekly"
        job.kwargs = GraphExecutionJobArgs(
            schedule_id=rows.schedule,
            user_id=rows.user,
            graph_id=rows.graph,
            graph_version=rows.graph_version,
            cron="0 9 * * 1",
            input_data={},
            organization_id=rows.org or "",
            team_id=rows.team,
        ).model_dump()
        job.next_run_time = datetime(2027, 1, 4, 9, tzinfo=timezone.utc)
        job.trigger.timezone = "UTC"
        job.remove = lambda: self.jobs.pop(rows.schedule)
        return job
