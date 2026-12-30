"""The request-path tests drive the real app against Postgres and Redis: the
request context, the organizations rollout check, the live-tenancy barrier and
the handler, with accounts and organizations made in the database.

Only the token and the scheduler's answer are stubbed: the token names the
user in ``X-Test-User``, so a test can act as several people, and the
scheduler is an RPC, not a database round trip. These tests need no service,
so they connect Prisma themselves, as ``workflow_org_scope_db_test.py`` does.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import LiteralString
from unittest.mock import AsyncMock, MagicMock

import fastapi
import httpx
import pytest
import pytest_asyncio
import uvicorn
from autogpt_libs.auth import get_optional_user_id, get_user_id
from autogpt_libs.auth.dependencies import get_unbanned_jwt_payload
from pydantic import BaseModel

from backend.api.features.library import _schedule_info
from backend.api.features.orgs.db import convert_personal_org, create_org
from backend.api.org_rollout import install_org_rollout_boundary
from backend.api.rest_api import app
from backend.data import graph as graph_db
from backend.data.block import initialize_blocks
from backend.data.db import prisma
from backend.data.db_manager import DatabaseManager
from backend.data.org_migration import create_personal_org

USER_HEADER = "X-Test-User"
# Bounds far above anything a test here waits for, so a wrong answer fails
# rather than hangs; nothing is asserted against them.
LOCK_WAIT = 30
LOCK_HOLD = timedelta(seconds=120)


async def waiting_on(keys: list[str]) -> str:
    """The one of *keys* a session is waiting to lock, once one is: an
    advisory lock asked for and not yet granted, read from `pg_locks`."""
    values = ", ".join(f"(${n}::text)" for n in range(1, len(keys) + 1))
    async with asyncio.timeout(LOCK_WAIT):
        while True:
            rows = await prisma.query_raw(
                f"""
                SELECT k.key
                FROM (VALUES {values}) AS k(key)
                JOIN pg_locks l
                  ON l.locktype = 'advisory'
                 AND NOT l.granted
                 AND l.objsubid = 1
                 AND l.classid::bigint
                     = (hashtextextended(k.key, 0) >> 32) & 4294967295
                 AND l.objid::bigint = hashtextextended(k.key, 0) & 4294967295
                """,
                *keys,
            )
            if rows:
                assert len(rows) == 1, rows
                return rows[0]["key"]
            await asyncio.sleep(0.05)


@asynccontextmanager
async def held_exclusively(
    key: str,
) -> AsyncIterator[Callable[[], Awaitable[None]]]:
    """Hold the exclusive side of *key* in a transaction of its own, as a
    membership change, or a workflow's run being deleted, does, until the
    yielded call commits it."""
    async with _held(
        key, "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))"
    ) as commit:
        yield commit


@asynccontextmanager
async def held_shared(key: str) -> AsyncIterator[Callable[[], Awaitable[None]]]:
    """Hold the shared side of *key* in a transaction of its own, as an open
    live check does, until the yielded call commits it."""
    async with _held(
        key, "SELECT pg_advisory_xact_lock_shared(hashtextextended($1, 0))"
    ) as commit:
        yield commit


@asynccontextmanager
async def _held(
    key: str, take: LiteralString
) -> AsyncIterator[Callable[[], Awaitable[None]]]:
    held, release = asyncio.Event(), asyncio.Event()

    async def hold() -> None:
        async with prisma.tx(timeout=LOCK_HOLD) as tx:
            await tx.execute_raw(take, key)
            held.set()
            await release.wait()

    holding = asyncio.create_task(hold())

    async def commit() -> None:
        release.set()
        await holding

    try:
        async with asyncio.timeout(LOCK_WAIT):
            await held.wait()
        yield commit
    finally:
        await commit()


class Account(BaseModel):
    """A person with their personal org and its default team."""

    user_id: str
    org_id: str
    team_id: str

    def headers(
        self, org_id: str | None = None, team_id: str | None = None
    ) -> dict[str, str]:
        """What the web app sends on a scoped call: by default, the personal
        org and its default team, as it does with organizations off."""
        return {
            **self.signed_in(),
            "X-Org-Id": org_id or self.org_id,
            "X-Team-Id": team_id or self.team_id,
        }

    def signed_in(self) -> dict[str, str]:
        """An unscoped call's headers."""
        return {USER_HEADER: self.user_id}


class Workflow(BaseModel):
    graph_id: str
    library_agent_id: str


class Accounts:
    """Makes accounts, organizations and workflows, and removes them all
    when the test ends."""

    def __init__(self) -> None:
        self._user_ids: list[str] = []
        self._org_ids: list[str] = []

    async def personal(self) -> Account:
        user_id = f"request-path-{uuid.uuid4().hex[:8]}"
        await prisma.user.create(
            data={"id": user_id, "email": f"{user_id}@example.com"}
        )
        self._user_ids.append(user_id)
        org = await create_personal_org(user_id, user_id, user_id)
        self._org_ids.append(org.id)
        team = await prisma.team.find_first_or_raise(
            where={"orgId": org.id, "isDefault": True}
        )
        return Account(user_id=user_id, org_id=org.id, team_id=team.id)

    async def prove_email(self, account: Account) -> None:
        """Give *account* the auth identity Better Auth marks verified once its
        emailed link opens, as accepting an invitation that makes someone an
        admin or a billing manager needs."""
        await prisma.authuser.create(
            data={
                "id": account.user_id,
                "name": account.user_id,
                "email": f"{account.user_id}@example.com",
                "emailVerified": True,
            }
        )

    async def team_org(self, owner: Account) -> tuple[str, str]:
        """A team organization *owner* made, and its default team."""
        slug = f"request-path-{uuid.uuid4().hex[:8]}"
        org = await create_org("Request path", slug, owner.user_id)
        self._org_ids.append(org.id)
        team = await prisma.team.find_first_or_raise(
            where={"orgId": org.id, "isDefault": True}
        )
        return org.id, team.id

    async def team(self, org_id: str, member: Account) -> str:
        """Another team in *org_id*, *member* an active member of it."""
        team = await prisma.team.create(
            data={"name": f"Team {uuid.uuid4().hex[:8]}", "orgId": org_id}
        )
        await prisma.teammember.create(
            data={"teamId": team.id, "userId": member.user_id, "status": "ACTIVE"}
        )
        return team.id

    async def convert(self, owner: Account) -> None:
        """Turn *owner*'s personal org into a team org, as the org settings
        page does; the account gets a new personal org."""
        await convert_personal_org(owner.org_id, owner.user_id)
        replacement = await prisma.organization.find_first_or_raise(
            where={
                "bootstrapUserId": owner.user_id,
                "isPersonal": True,
                "deletedAt": None,
            }
        )
        self._org_ids.append(replacement.id)

    async def join(self, member: Account, org_id: str, team_id: str) -> None:
        """Make *member* an active member of *org_id* and its team *team_id*."""
        await prisma.orgmember.create(
            data={"orgId": org_id, "userId": member.user_id, "status": "ACTIVE"}
        )
        await prisma.teammember.create(
            data={"teamId": team_id, "userId": member.user_id, "status": "ACTIVE"}
        )

    async def workflow(
        self,
        account: Account,
        org_id: str | None = None,
        team_id: str | None = None,
    ) -> Workflow:
        """A workflow *account* made, by default in its personal org's default
        team, a favorite in its library."""
        org_id, team_id = org_id or account.org_id, team_id or account.team_id
        graph = await graph_db.create_graph(
            graph_db.make_graph_model(
                graph_db.Graph(name="Request path", description=""), account.user_id
            ),
            account.user_id,
            organization_id=org_id,
            team_id=team_id,
        )
        library_agent = await prisma.libraryagent.create(
            data={
                "userId": account.user_id,
                "agentGraphId": graph.id,
                "agentGraphVersion": graph.version,
                "organizationId": org_id,
                "teamId": team_id,
                "isFavorite": True,
            }
        )
        return Workflow(graph_id=graph.id, library_agent_id=library_agent.id)

    async def own_workflow(self, account: Account, org_id: str, team_id: str) -> str:
        """A workflow of *account*'s own in *team_id*, as saved before a team
        owned new work there, with their library entry for it."""
        graph = await prisma.agentgraph.create(
            data={
                "userId": account.user_id,
                "createdByUserId": account.user_id,
                "name": "My brief",
                "description": "",
                "organizationId": org_id,
                "teamId": team_id,
            }
        )
        await prisma.libraryagent.create(
            data={
                "userId": account.user_id,
                "agentGraphId": graph.id,
                "agentGraphVersion": graph.version,
                "isCreatedByUser": True,
                "organizationId": org_id,
                "teamId": team_id,
            }
        )
        return graph.id

    async def clean_up(self) -> None:
        # A team's experts, workflows and library entries belong to the team,
        # not to whoever made them.
        await prisma.expert.delete_many(
            where={"organizationId": {"in": self._org_ids}, "ownerType": "TEAM"}
        )
        await prisma.libraryagent.delete_many(
            where={
                "OR": [
                    {"userId": {"in": self._user_ids}},
                    {"organizationId": {"in": self._org_ids}},
                ]
            }
        )
        await prisma.agentgraph.delete_many(
            where={"organizationId": {"in": self._org_ids}}
        )
        await prisma.authuser.delete_many(where={"id": {"in": self._user_ids}})
        await prisma.user.delete_many(where={"id": {"in": self._user_ids}})
        await prisma.organization.delete_many(where={"id": {"in": self._org_ids}})


@pytest.fixture(autouse=True)
def deployed_settings(monkeypatch: pytest.MonkeyPatch, mocker):
    """Organizations off, and a scheduler with no schedules. A test that
    needs another setting sets it itself."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    scheduler = MagicMock()
    scheduler.get_graph_execution_schedules = AsyncMock(return_value=[])
    mocker.patch.object(_schedule_info, "get_scheduler_client", return_value=scheduler)


@pytest.fixture
def no_schedules(mocker) -> None:
    """A removal lists the member's schedules on the scheduler, a service
    these tests don't start."""
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[])
    for where in (
        "backend.api.features.account_deletion.scheduled_work.get_scheduler_client",
        "backend.util.clients.get_scheduler_client",
    ):
        mocker.patch(where, return_value=scheduler)


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def registered_blocks() -> None:
    """Every block's row, which a workflow's nodes reference. The server
    fixture writes them as it starts; these tests start no services, so on a
    database no server fixture has used yet they write them themselves."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    try:
        await initialize_blocks()
    finally:
        if connected_here and prisma.is_connected():
            await prisma.disconnect()


@pytest_asyncio.fixture(loop_scope="session")
async def database_service(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[None]:
    """The database service's own app on a port of its own, in this process."""
    server = uvicorn.Server(
        uvicorn.Config(
            DatabaseManager().build_fastapi_app(),
            host="127.0.0.1",
            port=0,
            lifespan="off",
            log_config=None,
        )
    )
    serving = asyncio.create_task(server.serve())
    try:
        async with asyncio.timeout(30):
            while not server.started:
                await asyncio.sleep(0.01)
        port = server.servers[0].sockets[0].getsockname()[1]
        monkeypatch.setattr(DatabaseManager, "get_host", lambda: "127.0.0.1")
        monkeypatch.setattr(DatabaseManager, "get_port", lambda: port)
        yield
    finally:
        server.should_exit = True
        # Past the limit it is cancelled, and the test fails.
        await asyncio.wait_for(serving, timeout=30)


@pytest_asyncio.fixture(loop_scope="session")
async def accounts(registered_blocks: None) -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            if prisma.is_connected():
                await made.clean_up()
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest_asyncio.fixture(loop_scope="session")
async def api(accounts: Accounts) -> AsyncIterator[httpx.AsyncClient]:
    """The real app, signed in as the user ``X-Test-User`` names."""

    def payload(request: fastapi.Request) -> dict:
        user_id = request.headers[USER_HEADER]
        return {
            "sub": user_id,
            "role": "authenticated",
            "email": f"{user_id}@example.com",
        }

    def user_id(request: fastapi.Request) -> str:
        return request.headers[USER_HEADER]

    # Restored, not cleared: a session's SpinTestServer keeps its own
    # get_user_id override on this app.
    previous = dict(app.dependency_overrides)
    # The rollout check is itself an override of get_request_context, which
    # route tests that set their own context can leave popped.
    install_org_rollout_boundary(app)
    app.dependency_overrides[get_unbanned_jwt_payload] = payload
    app.dependency_overrides[get_user_id] = user_id
    app.dependency_overrides[get_optional_user_id] = user_id
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(previous)
