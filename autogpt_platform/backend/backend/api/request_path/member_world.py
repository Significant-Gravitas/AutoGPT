"""A member's world in a team organization, for the sweeps that call every
route as someone in it: who is there, where they act, and enough of what a
member keeps there for each route's ids to name real rows.

A world is a team organization with an owner, the person the sweep calls as,
and a teammate, all three in its General team and in Squad, an open team. In
Squad there is a workflow the owner made, with its library entry, and the
person's own workflow, chat, run, schedule, preset and library folder, and
they have hired an expert; the teammate has run the owner's workflow there, at
a cost to the organization. Design, another open team, has only the owner and
a workflow of theirs. The person made all of theirs as a plain member: a sweep
changes their place there, through the app's own routes, after.
"""

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import fastapi
import pytest
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from prisma.enums import CreditTransactionType, OrgMemberStatus, OwnerType
from pydantic import BaseModel

from backend.api.features.blocks.routes import _get_cached_blocks
from backend.api.features.chat import share as chat_share
from backend.api.features.experts import experts_db
from backend.api.features.library._add_to_library import library_scope_key
from backend.api.features.store.cache import clear_all_caches as clear_store_caches
from backend.api.request_path.conftest import USER_HEADER, Account, Accounts
from backend.api.request_path.route_requests import BODY, QUERY, TEXT
from backend.api.rest_api import app
from backend.blocks.io import AgentInputBlock, AgentOutputBlock
from backend.data import execution as execution_db
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.data.profile import ensure_profile
from backend.util.clients import get_scheduler_client
from backend.util.json import SafeJson


class World(BaseModel):
    """One person's world: who they are, where they act, and what's there."""

    me: Account
    owner: Account
    peer: Account
    org_id: str
    general: str
    squad: str
    design: str
    design_graph_id: str
    text: str
    graph_id: str
    graph_version: int
    library_agent_id: str
    my_graph_id: str
    chat_id: str
    run_id: str
    schedule_id: str
    preset_id: str
    folder_id: str
    expert_id: str
    peer_run_id: str

    def headers(self) -> dict[str, str]:
        """As the web app calls in Squad."""
        return self.me.headers(self.org_id, self.squad)

    def people(self) -> list[Account]:
        return [self.me, self.owner, self.peer]

    def orgs(self) -> list[str]:
        return [self.org_id, *(person.org_id for person in self.people())]

    def values(self) -> dict[str, Any]:
        """A route's parameter or body field name to its value here."""
        return {
            TEXT: self.text,
            "org_id": self.org_id,
            "organization_id": self.org_id,
            "ws_id": self.squad,
            "team_id": self.squad,
            "graph_id": self.graph_id,
            "graph_version": self.graph_version,
            "version": self.graph_version,
            "library_agent_id": self.library_agent_id,
            "graph_exec_id": self.run_id,
            "execution_id": self.run_id,
            "session_id": self.chat_id,
            "chat_session_id": self.chat_id,
            "schedule_id": self.schedule_id,
            "preset_id": self.preset_id,
            "folder_id": self.folder_id,
            "expert_id": self.expert_id,
            "uid": self.peer.user_id,
            "user_id": self.me.user_id,
            "cron": "0 9 1 1 *",
            "categories": ["research"],
            "provider": "openai",
            # What they publish is their own workflow.
            "POST /api/store/submissions:graph_id": self.my_graph_id,
            # The All teams page's list, with each team's workflow count.
            f"GET /api/orgs/{{org_id}}/workspaces{QUERY}": {"detail": "full"},
            f"PUT /api/graphs/{{graph_id}}{BODY}": {
                **_brief_workflow().model_dump(mode="json"),
                "id": self.graph_id,
            },
            f"PATCH /api/library/agents/{{library_agent_id}}{BODY}": {
                "is_favorite": True
            },
        }

    def roles(self) -> dict[str, str]:
        """Each id in the world to its part in it."""
        return {
            self.org_id: "org",
            self.general: "general",
            self.squad: "squad",
            self.design: "design",
            self.design_graph_id: "design's workflow",
            self.me.user_id: "me",
            self.me.org_id: "my personal org",
            self.me.team_id: "my personal team",
            self.owner.user_id: "owner",
            self.peer.user_id: "peer",
            self.text: "text",
            self.graph_id: "workflow",
            self.library_agent_id: "library entry",
            self.my_graph_id: "my workflow",
            self.chat_id: "chat",
            self.run_id: "run",
            self.schedule_id: "schedule",
            self.preset_id: "preset",
            self.folder_id: "folder",
            self.expert_id: "expert",
            self.peer_run_id: "teammate's run",
        }


async def build_world(accounts: Accounts) -> World:
    """A world where the person has done what a member does. Each of its
    people has the marketplace profile account setup gives everyone, which
    a listing handed over to them needs."""
    owner, me, peer = [await accounts.personal() for _ in range(3)]
    for person in (owner, me, peer):
        await ensure_profile(person.user_id, f"{person.user_id}@example.com")
    org_id, general = await accounts.team_org(owner)
    for person in (me, peer):
        await accounts.join(person, org_id, general)
    squad = await accounts.team(org_id, owner)
    for person in (me, peer):
        await prisma.teammember.create(
            data={
                "teamId": squad,
                "userId": person.user_id,
                "status": OrgMemberStatus.ACTIVE,
            }
        )
    graph, entry = await _team_workflow(owner, org_id, squad)
    design = await accounts.team(org_id, owner)
    design_graph, _ = await _team_workflow(owner, org_id, design)
    return World(
        me=me,
        owner=owner,
        peer=peer,
        org_id=org_id,
        general=general,
        squad=squad,
        design=design,
        design_graph_id=design_graph.id,
        text=f"sweep{uuid.uuid4().hex[:8]}",
        graph_id=graph.id,
        graph_version=graph.version,
        library_agent_id=entry,
        # Their own, which a member may publish.
        my_graph_id=await accounts.own_workflow(me, org_id, squad),
        chat_id=(
            await prisma.chatsession.create(
                data={"userId": me.user_id, "organizationId": org_id, "teamId": squad}
            )
        ).id,
        run_id=await _run(me, graph, org_id, squad, "This week"),
        schedule_id=await _schedule(me, graph, org_id, squad),
        preset_id=(
            await prisma.agentpreset.create(
                data={
                    "name": "Yearly brief",
                    "description": "",
                    "userId": me.user_id,
                    "agentGraphId": graph.id,
                    "agentGraphVersion": graph.version,
                    "organizationId": org_id,
                    "teamId": squad,
                }
            )
        ).id,
        folder_id=(
            await prisma.libraryfolder.create(
                data={
                    "userId": me.user_id,
                    "name": "Briefs",
                    "organizationId": org_id,
                    "teamId": squad,
                }
            )
        ).id,
        expert_id=(
            await experts_db.create_raised_expert(
                me.user_id, "Ada", None, None, organization_id=org_id
            )
        ).expert.id,
        peer_run_id=await _charged_run(peer, graph, org_id, squad),
    )


async def remove_what_sweeps_made(worlds: list[World]) -> None:
    """What a sweep made in *worlds* that ``accounts`` won't remove, removed
    before it removes the people and their organizations: their presets and
    marketplace listings, which hold their workflows; the ledger, which keeps
    its organization; organizations a sweep created; and what the routes it
    called kept in this process's caches, which a later test stubbing what
    they read would be answered from."""
    people = [person.user_id for world in worlds for person in world.people()]
    known = {org for world in worlds for org in world.orgs()}
    memberships = await prisma.orgmember.find_many(where={"userId": {"in": people}})
    created = sorted({membership.orgId for membership in memberships} - known)
    await prisma.agentpreset.delete_many(where={"userId": {"in": people}})
    await prisma.storelisting.delete_many(where={"owningUserId": {"in": people}})
    await prisma.orgcredittransaction.delete_many(
        where={"orgId": {"in": sorted(known) + created}}
    )
    await prisma.libraryagent.delete_many(where={"organizationId": {"in": created}})
    await prisma.agentgraph.delete_many(where={"organizationId": {"in": created}})
    await prisma.organization.delete_many(where={"id": {"in": created}})
    clear_store_caches()
    _get_cached_blocks.cache_clear()


def deployed_frontend(monkeypatch: pytest.MonkeyPatch) -> None:
    """The frontend's address, as a deployment sets it: a chat's share link
    is built from it, and sharing is refused without one."""
    monkeypatch.setattr(
        chat_share.settings.config, "frontend_base_url", "https://platform.example"
    )


@contextmanager
def token_read_everywhere() -> Iterator[None]:
    """The test token (``X-Test-User``) also where a route reads the token
    itself rather than through the user dependencies ``api`` stubs: closing an
    account, the time zone."""

    def payload(request: fastapi.Request) -> dict:
        user_id = request.headers[USER_HEADER]
        return {
            "sub": user_id,
            "role": "authenticated",
            "email": f"{user_id}@example.com",
        }

    app.dependency_overrides[get_jwt_payload] = payload
    try:
        yield
    finally:
        app.dependency_overrides.pop(get_jwt_payload, None)


async def _team_workflow(
    maker: Account, org_id: str, team_id: str
) -> tuple[graph_db.GraphModel, str]:
    """A workflow *team_id* owns, with its library entry there, as saving one
    in a team makes."""
    graph = await graph_db.create_graph(
        graph_db.make_graph_model(_brief_workflow(), maker.user_id),
        maker.user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    entry = await prisma.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "isCreatedByUser": True,
            "organizationId": org_id,
            "teamId": team_id,
            "scopeKey": library_scope_key(org_id, team_id),
        }
    )
    return graph, entry.id


async def _run(
    person: Account, graph: graph_db.GraphModel, org_id: str, team_id: str, brief: str
) -> str:
    run = await execution_db.create_graph_execution(
        graph_id=graph.id,
        graph_version=graph.version,
        starting_nodes_input=[],
        inputs={"brief": brief},
        user_id=person.user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    return run.id


async def _schedule(
    person: Account, graph: graph_db.GraphModel, org_id: str, team_id: str
) -> str:
    """A yearly run of *graph*, on the scheduler the ``server`` fixture runs."""
    schedule = await get_scheduler_client().add_execution_schedule(
        user_id=person.user_id,
        graph_id=graph.id,
        graph_version=graph.version,
        cron="0 9 1 1 *",
        input_data={"brief": "This year"},
        input_credentials={},
        name="Yearly brief",
        organization_id=org_id,
        team_id=team_id,
    )
    return schedule.id


async def _charged_run(
    person: Account, graph: graph_db.GraphModel, org_id: str, team_id: str
) -> str:
    """A finished run of *person*'s and what it cost the organization, as the
    executor books it."""
    run_id = await _run(person, graph, org_id, team_id, "Their week")
    await prisma.orgcredittransaction.create(
        data={
            "orgId": org_id,
            "transactionKey": f"sweep-{uuid.uuid4().hex}",
            "amount": -5,
            "type": CreditTransactionType.USAGE,
            "initiatedByUserId": person.user_id,
            "teamId": team_id,
            "metadata": SafeJson({"graph_exec_id": run_id, "graph_id": graph.id}),
        }
    )
    return run_id


def _brief_workflow() -> graph_db.Graph:
    """A brief in, the same brief out."""
    nodes = [
        graph_db.Node(block_id=AgentInputBlock().id, input_default={"name": "brief"}),
        graph_db.Node(block_id=AgentOutputBlock().id, input_default={"name": "notes"}),
    ]
    return graph_db.Graph(
        name="Weekly brief",
        description="",
        nodes=nodes,
        links=[
            graph_db.Link(
                source_id=nodes[0].id,
                sink_id=nodes[1].id,
                source_name="result",
                sink_name="value",
            )
        ],
    )
