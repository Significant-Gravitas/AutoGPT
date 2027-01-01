"""A member runs the workflows of an expert their team owns, through the real
app: whose the run is, what it works with, and what its team's limits stop."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock

import httpx
import prisma.models
import pytest
import pytest_asyncio
from prisma.enums import (
    AgentExecutionStatus,
    OrgMemberStatus,
    OwnerType,
    ResourceVisibility,
    ReviewStatus,
    SubmissionStatus,
)
from pydantic import BaseModel, SecretStr
from pytest_mock import MockerFixture

from backend.api.features.experts import (
    experts_db,
    scheduling,
    spend_approval,
    team_expert_spending,
)
from backend.api.features.experts.team_expert_writes import TeamExpertChange
from backend.api.features.graph_executions.review import service as review_service
from backend.api.features.library import db as library_db
from backend.api.features.library.shared_entries import EXPERT_HAS_IT
from backend.api.request_path.conftest import LOCK_WAIT, Account, Accounts
from backend.blocks._base import BlockEffect
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.github.issues import GithubListIssuesBlock
from backend.blocks.io import AgentInputBlock
from backend.blocks.time_blocks import GetCurrentTimeBlock
from backend.copilot import db as chat_db
from backend.copilot import tools
from backend.copilot.constants import step_card_id
from backend.copilot.expert_context import build_team_workflows_update
from backend.copilot.gate import subject
from backend.copilot.gate.effects import Resolved
from backend.copilot.gate.review import WorkflowStep
from backend.copilot.model import (
    ChatMessage,
    ChatSession,
    append_and_save_message,
    create_chat_session,
)
from backend.copilot.service import inject_user_context
from backend.copilot.tools import (
    continue_run_block,
    helpers,
    run_agent,
    run_block,
)
from backend.copilot.tools.models import ErrorResponse
from backend.data import execution as execution_db
from backend.data import expert_spend
from backend.data import graph as graph_db
from backend.data import workspace as workspace_db
from backend.data.db import prisma as db
from backend.data.execution import ExecutionContext, GraphExecutionEntry
from backend.data.expert_spend import add_weekly_spend, window_end
from backend.data.graph import GraphSettings
from backend.data.human_review import get_or_create_human_review
from backend.data.model import APIKeyCredentials
from backend.data.org_credit import OrgCreditModel
from backend.data.profile import ensure_profile
from backend.executor import utils as execution_utils
from backend.integrations.credential_scope import acting_as, acting_team_expert
from backend.integrations.creds_manager import IntegrationCredentialsManager
from backend.integrations.expert_connections import team_expert_actor
from backend.util.exceptions import (
    ExpertNotFoundError,
    ExpertRunPausedError,
    GraphNotAccessibleError,
    NotAuthorizedError,
)
from backend.util.file import separate_exec_files, store_media_file
from backend.util.json import SafeJson, loads
from backend.util.testing import cancel_left_running, sql_statements
from backend.util.type import MediaFileType
from backend.util.workspace import WorkspaceManager

pytestmark = pytest.mark.asyncio(loop_scope="session")

MIGRATION = (
    Path(__file__).parents[3]
    / "migrations/20261226140000_show_team_experts_workflows/migration.sql"
)

# In the middle of its day, its week and its 5-hour window.
MID_WINDOW = datetime(2026, 12, 23, 12, 30, tzinfo=timezone.utc)


class Scene(BaseModel):
    """Squad, whose admin gave its expert a marketplace workflow; two of its
    members; and the organization's owner, who isn't in it."""

    owner: Account
    admin: Account
    member: Account
    other: Account
    publisher: Account
    org_id: str
    general: str
    squad: str
    expert_id: str
    graph_id: str

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.squad)

    def path(self, rest: str = "") -> str:
        team = f"/api/orgs/{self.org_id}/workspaces/{self.squad}"
        return f"{team}/experts/{self.expert_id}{rest}"


class Queue(BaseModel):
    """The runs handed to the executor, with who was acting."""

    entries: list[GraphExecutionEntry] = []
    actors: list[str | None] = []


@pytest.fixture(autouse=True)
def chats_on(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture, no_schedules: None
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")
    # The balance isn't what this is about, nor is a chat's public link.
    mocker.patch.object(OrgCreditModel, "get_credits", AsyncMock(return_value=1000))
    mocker.patch.object(run_agent, "_safe_link_to_chat_share", AsyncMock())


@pytest.fixture(autouse=True)
def clock_mid_window(monkeypatch: pytest.MonkeyPatch) -> None:
    for module in (expert_spend, experts_db, scheduling):
        monkeypatch.setattr(module, "spend_now", lambda: MID_WINDOW)


@pytest.fixture(autouse=True)
def queue(mocker: MockerFixture) -> Queue:
    handed = Queue()

    async def publish(*, message: str, **_: Any) -> None:
        handed.entries.append(GraphExecutionEntry.model_validate_json(message))
        actor = acting_team_expert()
        handed.actors.append(actor.expert_id if actor else None)

    mocker.patch.object(
        execution_utils,
        "get_async_execution_queue",
        AsyncMock(return_value=MagicMock(publish_message=publish)),
    )
    return handed


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts, api: httpx.AsyncClient) -> AsyncIterator[Scene]:
    owner, admin, member, other, publisher = [
        await accounts.personal() for _ in range(5)
    ]
    org_id, general = await accounts.team_org(owner)
    for person in (admin, member, other):
        await accounts.join(person, org_id, general)
    squad = await accounts.team(org_id, admin)
    await db.teammember.update_many(where={"teamId": squad}, data={"isAdmin": True})
    for person in (member, other):
        await db.teammember.create(data={"teamId": squad, "userId": person.user_id})
    expert = await db.expert.create(
        data={
            "name": "Ada",
            "role": "Analyst",
            "identity": "You are Ada.",
            # Its managers let it act without asking, where a test isn't about that.
            "autopilotMode": "unsupervised",
            "ownerType": OwnerType.TEAM,
            "visibility": ResourceVisibility.TEAM,
            "organizationId": org_id,
            "teamId": squad,
        }
    )
    await ensure_profile(publisher.user_id, f"{publisher.user_id}@example.com")
    graph_id, listing = await _published(publisher)
    scene = Scene(
        owner=owner,
        admin=admin,
        member=member,
        other=other,
        publisher=publisher,
        org_id=org_id,
        general=general,
        squad=squad,
        expert_id=expert.id,
        graph_id=graph_id,
    )
    added = await api.post(
        scene.path("/workflows"),
        json={"store_listing_version_id": listing},
        headers=scene.headers(admin),
    )
    assert added.status_code == 200, added.text
    try:
        yield scene
    finally:
        await db.agentgraphexecution.delete_many(where={"organizationId": org_id})
        await db.chatsession.delete_many(where={"organizationId": org_id})
        await db.expert.delete_many(where={"organizationId": org_id})
        await db.libraryagent.delete_many(where={"organizationId": org_id})
        await db.storelisting.delete_many(where={"owningUserId": publisher.user_id})


async def test_a_run_from_the_chat_is_the_members_with_the_expert_on_it(
    api: httpx.AsyncClient, scene: Scene, queue: Queue
) -> None:
    chat = await _chat(scene, scene.member)

    answer = await _run(scene, chat)

    assert answer["type"] == "execution_started", answer
    run = await _only_run(scene)
    assert (run.userId, run.organizationId, run.teamId, run.expertId) == (
        scene.member.user_id,
        scene.org_id,
        scene.squad,
        scene.expert_id,
    )
    assert run.visibility == ResourceVisibility.PRIVATE
    assert queue.actors == [scene.expert_id]
    context = queue.entries[0].execution_context
    assert (context.expert_id, context.files_session_id) == (
        scene.expert_id,
        chat.session_id,
    )
    # The company pays, not the member.
    assert context.bills_own_wallet is False
    # Only the team keeps the workflow.
    entries = await db.libraryagent.find_many(where={"agentGraphId": scene.graph_id})
    assert [(e.userId, e.teamId) for e in entries] == [(None, scene.squad)]

    path = f"/api/graphs/{scene.graph_id}/executions/{run.id}"
    for person, status in ((scene.member, 200), (scene.other, 404), (scene.admin, 404)):
        seen = await api.get(path, headers=scene.headers(person))
        assert seen.status_code == status, seen.text


async def test_the_teams_library_shows_the_workflow_to_its_members(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    listed = await api.get(
        "/api/library/agents",
        headers=scene.headers(scene.member),
        params={"is_hidden": False},
    )
    assert scene.graph_id in {a["graph_id"] for a in listed.json()["agents"]}

    opened = f"/api/graphs/{scene.graph_id}"
    for person, status in ((scene.member, 200), (scene.publisher, 200)):
        headers = (
            person.headers() if person == scene.publisher else scene.headers(person)
        )
        assert (await api.get(opened, headers=headers)).status_code == status
    # As themselves, with their own accounts, outside any chat.
    run = await api.post(
        f"/api/graphs/{scene.graph_id}/execute/1",
        json={"inputs": {}, "credentials_inputs": {}},
        headers=scene.headers(scene.member),
    )
    assert run.status_code == 200, run.text
    assert (await _only_run(scene)).expertId is None

    outside = scene.owner.headers(scene.org_id, scene.general)
    assert (await api.get(opened, headers=outside)).status_code == 404


async def test_a_member_has_otto_run_it_from_the_teams_entry(
    scene: Scene, queue: Queue
) -> None:
    """By its listing, in a chat with no expert. Nothing is added beside the entry."""
    slug = await _slug(scene)
    otto = await create_chat_session(
        scene.member.user_id,
        dry_run=False,
        organization_id=scene.org_id,
        team_id=scene.squad,
    )

    answer = await _tool(otto, "run_agent", username_agent_slug=slug, use_defaults=True)

    assert answer["type"] == "execution_started", answer
    assert (await _only_run(scene)).expertId is None
    assert queue.actors == [None]
    entries = await db.libraryagent.find_many(where={"agentGraphId": scene.graph_id})
    assert [(e.userId, e.teamId) for e in entries] == [(None, scene.squad)]


@pytest.mark.parametrize(
    "how",
    [
        "removed from the team",
        "suspended in the team",
        "suspended in the organization",
        "team archived",
        "organization deleted",
    ],
)
async def test_someone_out_of_the_team_neither_opens_nor_runs_it(
    api: httpx.AsyncClient, scene: Scene, how: str
) -> None:
    chat = await _chat(scene, scene.member)
    assert await _readable(scene, scene.member)
    in_team, at_home, own = await _library_answers(api, scene, scene.member)
    assert in_team == at_home == ("listed", 200, 200)
    assert own == ("not listed", 404, 404)
    person = {"userId": scene.member.user_id}
    suspended = {"status": OrgMemberStatus.SUSPENDED}
    if how == "removed from the team":
        await db.teammember.delete_many(where={"teamId": scene.squad, **person})
    elif how == "suspended in the team":
        await db.teammember.update_many(
            where={"teamId": scene.squad, **person}, data=suspended
        )
    elif how == "suspended in the organization":
        await db.orgmember.update_many(
            where={"orgId": scene.org_id, **person}, data=suspended
        )
    elif how == "team archived":
        await db.team.update(where={"id": scene.squad}, data={"archivedAt": MID_WINDOW})
    else:
        await db.organization.update(
            where={"id": scene.org_id}, data={"deletedAt": MID_WINDOW}
        )

    assert not await _readable(scene, scene.member)
    for listed, *opened in await _library_answers(api, scene, scene.member):
        assert listed in ("not listed", "refused: 403")
        assert set(opened) <= {403, 404}
    assert (await _run(scene, chat))["error"] == "expert_unavailable"
    with pytest.raises(ExpertNotFoundError):
        await _start_run(scene, scene.member)
    assert not await db.agentgraphexecution.count(where={"expertId": scene.expert_id})


@pytest.mark.parametrize(
    "asked",
    [
        {"schedule_name": "Daily", "cron": "0 9 * * *"},
        {"save_as_preset": True, "preset_name": "Mine"},
        {"preset_id": "any"},
    ],
)
async def test_it_only_runs_now(
    scene: Scene,
    asked: dict[str, Any],
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """And nobody is asked about what is refused either way."""
    acts = Resolved(BlockEffect.EXTERNAL, GetCurrentTimeBlock())
    monkeypatch.setattr(subject, "graph_effect", lambda _: acts)
    await db.expert.update(
        where={"id": scene.expert_id}, data={"autopilotMode": "ask_first"}
    )
    chat = await _chat(scene, scene.member)
    if "preset_id" in asked:
        answer = await _tool(chat, "run_agent", **asked)
    else:
        answer = await _run(scene, chat, **asked)
    assert answer.get("error") == "not_for_team_experts", answer
    assert not queue.entries
    assert not await db.pendinghumanreview.count(where={"organizationId": scene.org_id})


async def test_a_workflow_the_team_didnt_give_it_isnt_run(
    scene: Scene, queue: Queue
) -> None:
    """The member has it in the team's library, as their own."""
    graph_id, _ = await _published(scene.publisher)
    entry = await db.libraryagent.create(
        data={
            "userId": scene.member.user_id,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
        }
    )
    chat = await _chat(scene, scene.member)
    answer = await _tool(chat, "run_agent", library_agent_id=entry.id)
    assert answer["error"] == "workflow_not_installed"
    assert "Someone who manages the team's experts can add it" in answer["message"]
    assert not queue.entries
    # Nor where a run is added, whoever asks.
    with pytest.raises(GraphNotAccessibleError, match="team gave it"):
        await execution_utils.add_graph_execution(
            graph_id=graph_id,
            graph_version=1,
            user_id=scene.member.user_id,
            expert_id=scene.expert_id,
        )
    assert not queue.entries


@pytest.mark.parametrize("named_by", ["listing", "own entry", "own entry and version"])
async def test_it_runs_the_version_the_team_gave_it(
    scene: Scene, queue: Queue, named_by: str
) -> None:
    """A newer one is in the marketplace, and the member keeps it."""
    slug = await _newer_version(scene)
    own = await db.libraryagent.create(
        data={
            "userId": scene.member.user_id,
            "agentGraphId": scene.graph_id,
            "agentGraphVersion": 2,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
        }
    )
    named = {
        "listing": {"username_agent_slug": slug},
        "own entry": {"library_agent_id": own.id},
        "own entry and version": {"library_agent_id": own.id, "graph_version": 2},
    }[named_by]
    chat = await _chat(scene, scene.member)

    answer = await _tool(chat, "run_agent", use_defaults=True, **named)

    assert answer["type"] == "execution_started", answer
    assert (await _only_run(scene)).agentGraphVersion == 1
    assert queue.entries[0].graph_version == 1


async def test_the_version_the_team_gave_holds_where_a_run_is_added(
    api: httpx.AsyncClient, scene: Scene, queue: Queue
) -> None:
    """The team made the workflow itself, so its members may run any version of it,
    as themselves. The expert follows its entry, before and after a change."""
    made = await api.post(
        "/api/graphs",
        json={"graph": _steps(), "source": "builder"},
        headers=scene.headers(scene.admin),
    )
    assert made.status_code == 200, made.text
    ours = made.json()["id"]
    entry = await db.libraryagent.find_first_or_raise(where={"agentGraphId": ours})
    given = await api.post(
        scene.path("/workflows"),
        json={"library_agent_id": entry.id},
        headers=scene.headers(scene.admin),
    )
    assert given.status_code == 200, given.text
    saved = await api.put(
        f"/api/graphs/{ours}",
        json={**_steps(), "id": ours, "version": 2},
        headers=scene.headers(scene.admin),
    )
    assert saved.status_code == 200, saved.text

    async def start(version: int | None, expert_id: str | None) -> int:
        await execution_utils.add_graph_execution(
            graph_id=ours,
            graph_version=version,
            user_id=scene.member.user_id,
            organization_id=scene.org_id,
            team_id=scene.squad,
            expert_id=expert_id,
        )
        return queue.entries[-1].graph_version

    async def refused(version: int) -> None:
        with pytest.raises(GraphNotAccessibleError, match=f"Version {version} of"):
            await start(version, scene.expert_id)

    for gave, other in ((1, 2), (2, 1)):
        await db.libraryagent.update_many(
            where={"agentGraphId": ours, "userId": None},
            data={"agentGraphVersion": gave},
        )
        # The member, as themselves: either one.
        assert [await start(v, None) for v in (1, 2)] == [1, 2]
        # The expert: the one its team gave, also when nobody names one.
        assert [await start(v, scene.expert_id) for v in (gave, None)] == [gave, gave]
        await refused(other)


async def test_nested_it_is_the_version_the_team_gave_too(
    api: httpx.AsyncClient, scene: Scene, queue: Queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In the team's workflow around it. One the member puts around a newer
    version isn't the expert's to run."""
    await _newer_version(scene)
    await db.libraryagent.create(
        data={
            "userId": scene.member.user_id,
            "agentGraphId": scene.graph_id,
            "agentGraphVersion": 2,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
        }
    )
    chat = await _chat(scene, scene.member)

    async def around(version: int, person: Account) -> str:
        inside = {
            "user_id": person.user_id,
            "graph_id": scene.graph_id,
            "graph_version": version,
            "input_schema": {},
            "output_schema": {},
        }
        step = graph_db.Node(block_id=AgentExecutorBlock().id, input_default=inside)
        outer = graph_db.Graph(name="Around it", description="", nodes=[step])
        made = await api.post(
            "/api/graphs",
            json={"graph": outer.model_dump(mode="json"), "source": "builder"},
            headers=scene.headers(person),
        )
        assert made.status_code == 200, made.text
        return made.json()["id"]

    mine = await around(2, scene.member)
    refused = await _tool(chat, "run_agent", library_agent_id=mine, use_defaults=True)
    assert refused["error"] == "workflow_not_installed", refused

    teams = await around(1, scene.admin)
    entry = await db.libraryagent.find_first_or_raise(where={"agentGraphId": teams})
    given = await api.post(
        scene.path("/workflows"),
        json={"library_agent_id": entry.id},
        headers=scene.headers(scene.admin),
    )
    assert given.status_code == 200, given.text
    started = await _tool(chat, "run_agent", library_agent_id=teams, use_defaults=True)
    assert started["type"] == "execution_started", started

    async def finished(*_: Any, **__: Any) -> AsyncIterator[tuple[str, Any]]:
        return
        yield

    monkeypatch.setattr(AgentExecutorBlock, "_run", finished)
    [outer] = queue.entries
    step = await db.agentnode.find_first_or_raise(where={"agentGraphId": teams})
    inside = {**step.constantInput, "user_id": scene.member.user_id}
    async for _ in AgentExecutorBlock().run(
        AgentExecutorBlock.Input(**inside),
        graph_exec_id=outer.graph_exec_id,
        execution_context=outer.execution_context,
    ):
        pass
    nested = queue.entries[-1]
    assert (nested.graph_id, nested.graph_version) == (scene.graph_id, 1)
    assert queue.actors == [scene.expert_id] * 2


@pytest.mark.parametrize("teams", [True, False])
async def test_it_asks_as_the_teams_entry_says_and_not_the_members(
    api: httpx.AsyncClient, scene: Scene, queue: Queue, teams: bool
) -> None:
    """Also when an answer resumes the run, which reads the member's own."""
    entry = await db.libraryagent.find_first_or_raise(
        where={"agentGraphId": scene.graph_id, "teamId": scene.squad}
    )
    saved = await api.patch(
        f"/api/library/agents/{entry.id}",
        json={"settings": {"human_in_the_loop_safe_mode": teams}},
        headers=scene.headers(scene.admin),
    )
    assert saved.status_code == 200, saved.text
    await db.libraryagent.create(
        data={
            "userId": scene.member.user_id,
            "agentGraphId": scene.graph_id,
            "agentGraphVersion": 1,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
            "settings": SafeJson({"human_in_the_loop_safe_mode": not teams}),
        }
    )
    chat = await _chat(scene, scene.member)
    await _run(scene, chat)
    review = await _waits_for_an_answer(scene)
    assert (await _answer(api, scene, review)).status_code == 200

    asks = [e.execution_context.human_in_the_loop_safe_mode for e in queue.entries]
    assert asks == [teams, teams]


async def test_a_save_changes_the_experts_entry_only_for_who_manages_it(
    scene: Scene,
) -> None:
    """The team has another version too, which no expert has. All its entries change,
    or none."""
    entries = await _experts_and_newer(scene)
    asks_not = GraphSettings(human_in_the_loop_safe_mode=False)

    with pytest.raises(NotAuthorizedError, match=EXPERT_HAS_IT):
        await library_db.save_graph_settings(entries[1], scene.member.user_id, asks_not)
    assert await _asks(entries) == [True, True]

    await library_db.save_graph_settings(entries[1], scene.admin.user_id, asks_not)
    assert await _asks(entries) == [False, False]


async def test_only_an_entry_the_expert_has_says_how_it_runs(
    api: httpx.AsyncClient, scene: Scene, queue: Queue
) -> None:
    """Its own is archived, and a member may change the team's live one."""
    experts, newer = await _experts_and_newer(scene)
    await db.libraryagent.update(where={"id": experts}, data={"isArchived": True})
    asks_not = {"human_in_the_loop_safe_mode": False}
    changed = await api.patch(
        f"/api/library/agents/{newer}",
        json={"settings": asks_not},
        headers=scene.headers(scene.member),
    )
    assert changed.status_code == 200, changed.text
    assert await _asks([experts, newer]) == [True, False]

    await _start_run(scene, scene.member)
    await db.expertworkflow.create(
        data={"expertId": scene.expert_id, "libraryAgentId": newer}
    )
    await _start_run(scene, scene.member)

    asks = [e.execution_context.human_in_the_loop_safe_mode for e in queue.entries]
    assert asks == [True, False]


async def _experts_and_newer(scene: Scene) -> list[str]:
    """The team's entry its expert has, and one for a newer version."""
    experts = await db.libraryagent.find_first_or_raise(
        where={"agentGraphId": scene.graph_id, "teamId": scene.squad}
    )
    await db.agentgraph.create(
        data={
            "id": scene.graph_id,
            "version": 2,
            "userId": scene.publisher.user_id,
            "organizationId": scene.publisher.org_id,
            "teamId": scene.publisher.team_id,
        }
    )
    newer = await db.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": scene.graph_id,
            "agentGraphVersion": 2,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
        }
    )
    return [experts.id, newer.id]


async def _asks(entries: list[str]) -> list[bool]:
    rows = {
        row.id: GraphSettings.model_validate(row.settings)
        for row in await db.libraryagent.find_many(where={"id": {"in": entries}})
    }
    return [rows[each].human_in_the_loop_safe_mode for each in entries]


@pytest.mark.parametrize("why", ["by hand", "the weekly budget"])
async def test_an_answer_isnt_used_up_while_the_expert_is_paused(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
    why: str,
) -> None:
    monkeypatch.setattr(
        spend_approval.settings.config, "expert_spend_approval_threshold_default", 0
    )
    chat = await _chat(scene, scene.member)
    await _run(scene, chat)
    review = await _waits_for_an_answer(scene)
    headers = scene.headers(scene.admin)
    if why == "by hand":
        paused = await api.post(scene.path("/pause"), headers=headers)
        assert paused.status_code == 200, paused.text
    else:
        await db.expert.update(
            where={"id": scene.expert_id}, data={"weeklyBudget": 100}
        )
        await add_weekly_spend(scene.expert_id, 100)

    refused = await _answer(api, scene, review)
    assert refused.status_code == 409, refused.text
    assert "paused" in refused.json()["detail"]
    assert "you can give it again later" in refused.json()["detail"]
    kept = await db.pendinghumanreview.find_unique_or_raise(
        where={"nodeExecId": review}
    )
    assert kept.status == ReviewStatus.WAITING

    resumed = await api.post(scene.path("/resume"), headers=headers)
    assert resumed.status_code == 200, resumed.text
    assert (await _answer(api, scene, review)).status_code == 200
    assert len(queue.entries) == 2
    assert (await _only_run(scene)).executionStatus == AgentExecutionStatus.QUEUED


async def test_an_answer_isnt_used_up_while_these_chats_are_off(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = await _chat(scene, scene.member)
    await _run(scene, chat)
    review = await _waits_for_an_answer(scene)

    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
    refused = await _answer(api, scene, review)
    assert refused.status_code == 409, refused.text
    assert "isn't available to you right now" in refused.json()["detail"]
    kept = await db.pendinghumanreview.find_unique_or_raise(
        where={"nodeExecId": review}
    )
    assert kept.status == ReviewStatus.WAITING
    # Nor does whatever else resumes the run.
    run = await _only_run(scene)
    with pytest.raises(ExpertRunPausedError, match="right now"):
        await execution_utils.add_graph_execution(
            graph_id=scene.graph_id, user_id=run.userId, graph_exec_id=run.id
        )
    assert len(queue.entries) == 1
    assert (await _only_run(scene)).executionStatus == AgentExecutionStatus.REVIEW

    monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")
    assert (await _answer(api, scene, review)).status_code == 200
    assert len(queue.entries) == 2


async def test_answers_to_several_cards_of_a_run_ask_about_its_expert_once(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chat = await _chat(scene, scene.member)
    await _run(scene, chat)
    first = await _waits_for_an_answer(scene)
    cards = [await _card(scene, chat, step) for step in (first, await _one_more(scene))]
    asked = AsyncMock(wraps=review_service.refuse_while_team_expert_is_stopped)
    monkeypatch.setattr(review_service, "refuse_while_team_expert_is_stopped", asked)

    answered = await api.post(
        "/api/review/action",
        json={"reviews": [{"node_exec_id": card, "approved": True} for card in cards]},
        headers=scene.headers(scene.member),
    )

    assert answered.status_code == 200, answered.text
    asked.assert_awaited_once_with(scene.member.user_id, scene.expert_id)
    assert (await _only_run(scene)).executionStatus == AgentExecutionStatus.QUEUED
    assert len(queue.entries) == 2


@pytest.mark.parametrize("but", ["", "it goes on", "a write fails"])
async def test_a_run_whose_expert_is_archived_during_its_answer_ends_and_says_why(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
    but: str,
) -> None:
    chat = await _chat(scene, scene.member)
    await _run(scene, chat)
    review = await _waits_for_an_answer(scene)
    run = await _only_run(scene)
    await db.agentgraphexecution.update(
        where={"id": run.id}, data={"stats": SafeJson({"is_dry_run": True, "cost": 7})}
    )
    save_answer = review_service.process_all_reviews_for_execution

    events = MagicMock(publish=AsyncMock())
    monkeypatch.setattr(review_service, "get_async_execution_event_bus", lambda: events)

    async def then_stopped(**answer: Any) -> Any:
        saved = await save_answer(**answer)
        await db.expert.update(where={"id": scene.expert_id}, data={"isArchived": True})
        return saved

    read, running = review_service.get_graph_execution, AgentExecutionStatus.RUNNING

    async def then_goes_on(**asked: Any) -> Any:
        stored = await read(**asked)
        if but == "it goes on":
            await db.agentgraphexecution.update(
                where={"id": run.id}, data={"executionStatus": running}
            )
        return stored

    monkeypatch.setattr(review_service, "get_graph_execution", then_goes_on)
    if but == "a write fails":
        # The steps' write, which comes after the run's.
        broken = MagicMock(side_effect=RuntimeError("the database is away"))
        steps_end = execution_db._get_update_status_data
        monkeypatch.setattr(execution_db, "_get_update_status_data", broken)

    monkeypatch.setattr(
        review_service, "process_all_reviews_for_execution", then_stopped
    )
    assert (await _answer(api, scene, review)).status_code == 200

    assert len(queue.entries) == 1
    step = await db.agentnodeexecution.find_unique_or_raise(where={"id": review})
    run = await _only_run(scene)
    waits = AgentExecutionStatus.REVIEW
    if but:
        now = running if but == "it goes on" else waits
        assert (run.executionStatus, step.executionStatus) == (now, waits)
        events.publish.assert_not_awaited()
    if but == "it goes on":
        return
    if but == "a write fails":
        # The regular check ends it then.
        monkeypatch.setattr(execution_db, "_get_update_status_data", steps_end)
        monkeypatch.setattr(review_service, "PICK_UPS_AT_ONCE", 10_000)
        five_minutes_ago = datetime.now(timezone.utc) - timedelta(minutes=5)
        await db.pendinghumanreview.update(
            where={"nodeExecId": review}, data={"reviewedAt": five_minutes_ago}
        )
        await review_service.resume_answered_runs()
        step = await db.agentnodeexecution.find_unique_or_raise(where={"id": review})
        run = await _only_run(scene)
    ended = AgentExecutionStatus.TERMINATED
    assert (run.executionStatus, step.executionStatus) == (ended, ended)
    said = str(run.stats)
    assert "This run couldn't go on" in said
    assert "isn't available to you any more" in said
    all_told = [call.args[0] for call in events.publish.await_args_list]
    [told] = [each for each in all_told if each.id == run.id]
    assert told.status == ended
    # The rest is kept, that it was a dry run included.
    assert (told.is_dry_run, told.stats.cost) == (True, 7)


@pytest.mark.parametrize("meanwhile", ["switched off", "paused", "over its limit"])
async def test_a_run_refused_for_now_goes_on_later_and_once(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
    meanwhile: str,
) -> None:
    """Refused just as its answer is saved. Whoever manages the team's experts, or the
    switch, can undo that, so it waits."""
    monkeypatch.setattr(review_service, "PICK_UPS_AT_ONCE", 10_000)
    monkeypatch.setattr(
        spend_approval.settings.config, "expert_spend_approval_threshold_default", 0
    )
    headers = scene.headers(scene.admin)
    chat = await _chat(scene, scene.member)
    await _run(scene, chat)
    review = await _waits_for_an_answer(scene)
    save_answer = review_service.process_all_reviews_for_execution

    async def then_refused(**answer: Any) -> Any:
        saved = await save_answer(**answer)
        if meanwhile == "switched off":
            monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "false")
        elif meanwhile == "paused":
            paused = await api.post(scene.path("/pause"), headers=headers)
            assert paused.status_code == 200, paused.text
        else:
            await db.expert.update(
                where={"id": scene.expert_id}, data={"weeklyBudget": 100}
            )
            await add_weekly_spend(scene.expert_id, 100)
        return saved

    monkeypatch.setattr(
        review_service, "process_all_reviews_for_execution", then_refused
    )
    assert (await _answer(api, scene, review)).status_code == 200
    five_minutes_ago = datetime.now(timezone.utc) - timedelta(minutes=5)
    await db.pendinghumanreview.update(
        where={"nodeExecId": review}, data={"reviewedAt": five_minutes_ago}
    )

    def ours() -> list[GraphExecutionEntry]:
        return [
            e for e in queue.entries if e.graph_exec_id == step.agentGraphExecutionId
        ]

    step = await db.agentnodeexecution.find_unique_or_raise(where={"id": review})
    await review_service.resume_answered_runs()
    assert (await _only_run(scene)).executionStatus == AgentExecutionStatus.REVIEW
    assert len(ours()) == 1

    if meanwhile == "switched off":
        monkeypatch.setenv("FORCE_FLAG_COPILOT_AUTO_MODE", "true")
    else:
        resumed = await api.post(scene.path("/resume"), headers=headers)
        assert resumed.status_code == 200, resumed.text
    await review_service.resume_answered_runs()
    await review_service.resume_answered_runs()
    assert len(ours()) == 2
    assert ours()[-1].execution_context.expert_id == scene.expert_id


async def test_a_version_a_member_saves_is_checked_as_the_one_before(
    api: httpx.AsyncClient, scene: Scene, queue: Queue
) -> None:
    """Whoever may edit the team's workflow changes what its expert runs, and
    the run says which version it was. A step on the editor's own login fails:
    the expert wasn't given it."""
    made = await api.post(
        "/api/graphs",
        json={"graph": _steps(), "source": "builder"},
        headers=scene.headers(scene.admin),
    )
    assert made.status_code == 200, made.text
    graph_id = made.json()["id"]
    entry = await db.libraryagent.find_first_or_raise(where={"agentGraphId": graph_id})
    given = await api.post(
        scene.path("/workflows"),
        json={"library_agent_id": entry.id},
        headers=scene.headers(scene.admin),
    )
    assert given.status_code == 200, given.text
    login = APIKeyCredentials(
        provider="github", title="Their own", api_key=SecretStr("own")
    )
    await (
        IntegrationCredentialsManager()
        .scoped(scene.org_id)
        .create(scene.other.user_id, login)
    )
    chat = await _chat(scene, scene.member)

    async def save_and_run(version: int, **step: Any) -> dict[str, Any]:
        saved = await api.put(
            f"/api/graphs/{graph_id}",
            json={**_steps(**step), "id": graph_id, "version": version},
            headers=scene.headers(scene.other),
        )
        assert saved.status_code == 200, saved.text
        return await _tool(
            chat, "run_agent", library_agent_id=graph_id, use_defaults=True
        )

    answer = await save_and_run(2)
    assert answer["type"] == "execution_started", answer
    run = await db.agentgraphexecution.find_first_or_raise(
        where={"agentGraphId": graph_id}, include={"AgentGraph": True}
    )
    assert run.agentGraphVersion == 2
    assert run.AgentGraph and run.AgentGraph.createdByUserId == scene.other.user_id

    own = {"id": login.id, "provider": "github", "type": "api_key", "title": "Own"}
    refused = await save_and_run(3, credentials=own)
    assert refused["type"] != "execution_started", refused
    assert len(queue.entries) == 1


async def test_an_open_chat_learns_what_the_team_gives_and_takes(
    api: httpx.AsyncClient, scene: Scene, queue: Queue
) -> None:
    chat = await _chat(scene, scene.member)
    actor = await team_expert_actor(scene.member.user_id, scene.expert_id)
    begun = await append_and_save_message(
        chat.session_id, ChatMessage(role="user", content="Hi")
    )
    assert begun is not None
    with acting_as(actor):
        await inject_user_context(
            None,
            "Hi",
            chat.session_id,
            begun.messages,
            user_id=scene.member.user_id,
            expert_id=scene.expert_id,
            organization_id=scene.org_id,
            team_id=scene.squad,
            others_read=False,
        )
    stored = await db.chatmessage.find_first_or_raise(
        where={"sessionId": chat.session_id}
    )
    first_message = stored.content or ""
    assert scene.graph_id in first_message and first_message.endswith("Hi")

    async def told(first: str) -> str:
        with acting_as(actor):
            return await build_team_workflows_update(
                scene.member.user_id, scene.expert_id, first
            )

    assert await told(first_message) == ""

    graph_id, listing = await _published(scene.publisher)
    added = await api.post(
        scene.path("/workflows"),
        json={"store_listing_version_id": listing},
        headers=scene.headers(scene.admin),
    )
    assert added.status_code == 200, added.text
    both = await told(first_message)
    assert both.startswith("<expert_workflows>\nYour team can change")
    assert scene.graph_id in both and graph_id in both
    await _tool(chat, "run_agent", library_agent_id=graph_id, use_defaults=True)
    assert [entry.graph_id for entry in queue.entries] == [graph_id]

    given = await db.expertworkflow.find_first_or_raise(
        where={
            "expertId": scene.expert_id,
            "LibraryAgent": {"is": {"agentGraphId": scene.graph_id}},
        }
    )
    taken = await api.delete(
        scene.path(f"/workflows/{given.id}"), headers=scene.headers(scene.admin)
    )
    assert taken.status_code == 204, taken.text
    left = await told(first_message)
    assert graph_id in left and scene.graph_id not in left
    assert await told(both) == left
    # A chat that starts now is told already.
    assert await told(left) == ""
    # And the one taken away runs neither from the chat nor where a run is added.
    refused = await _run(scene, chat)
    assert refused["error"] == "workflow_not_installed"
    with pytest.raises(GraphNotAccessibleError, match="team gave it"):
        await execution_utils.add_graph_execution(
            graph_id=scene.graph_id,
            graph_version=1,
            user_id=scene.member.user_id,
            expert_id=scene.expert_id,
        )
    assert len(queue.entries) == 1


async def test_the_weekly_limit_is_shared_and_stops_everybody(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        spend_approval.settings.config, "expert_spend_approval_threshold_default", 0
    )
    await db.expert.update(where={"id": scene.expert_id}, data={"weeklyBudget": 100})
    mine = await _chat(scene, scene.member)
    theirs = await _chat(scene, scene.other)
    await add_weekly_spend(scene.expert_id, 100)

    refused = await _run(scene, mine)
    assert refused["error"] == "expert_paused"
    assert "(100/100)" in refused["message"]
    assert "is paused" in (await _run(scene, theirs))["message"]
    pause = await db.expertpauseevent.find_first_or_raise(
        where={"expertId": scene.expert_id}
    )
    assert pause.reason.startswith("Weekly credit budget reached")
    # Said in the chat that asked, and in nobody else's.
    assert not await db.chatmessage.count(
        where={"sessionId": {"in": [mine.session_id, theirs.session_id]}}
    )

    async def reset(person: Account, window: str) -> httpx.Response:
        return await api.post(
            scene.path("/budget/reset"),
            json={"window": window},
            headers=scene.headers(person),
        )

    assert (await reset(scene.member, "week")).status_code == 403
    # Another limit's reset doesn't end the pause.
    assert (await reset(scene.admin, "day")).json()["expert"]["paused_at"]
    assert (await reset(scene.admin, "week")).json()["expert"]["paused_at"] is None
    assert (await _run(scene, theirs))["type"] == "execution_started"
    audited = await db.auditlog.find_many(
        where={"entityId": scene.expert_id}, order={"createdAt": "asc"}
    )
    assert [(row.action, row.actorUserId) for row in audited][-2:] == [
        ("TEAM_EXPERT_BUDGET_RESET", scene.admin.user_id),
        ("TEAM_EXPERT_BUDGET_RESET", scene.admin.user_id),
    ]


async def test_resuming_counts_the_limits_from_zero(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        spend_approval.settings.config, "expert_spend_approval_threshold_default", 0
    )
    await db.expert.update(where={"id": scene.expert_id}, data={"weeklyBudget": 100})
    chat = await _chat(scene, scene.member)
    await add_weekly_spend(scene.expert_id, 100)
    assert (await _run(scene, chat))["error"] == "expert_paused"

    resumed = await api.post(scene.path("/resume"), headers=scene.headers(scene.admin))
    assert resumed.status_code == 200, resumed.text
    assert (await _run(scene, chat))["type"] == "execution_started"


async def test_a_daily_limit_stops_new_runs_and_pauses_nothing(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        spend_approval.settings.config, "expert_spend_approval_threshold_default", 0
    )
    await db.expert.update(where={"id": scene.expert_id}, data={"dailyBudget": 10})
    chat = await _chat(scene, scene.member)
    await add_weekly_spend(scene.expert_id, 10)

    refused = await _run(scene, chat)
    assert refused["error"] == "expert_paused"
    assert "daily credits (10/10)" in refused["message"]
    assert f"{window_end('day', MID_WINDOW):%H:%M} UTC" in refused["message"]
    expert = await db.expert.find_unique_or_raise(where={"id": scene.expert_id})
    assert expert.schedulesPausedAt is None


async def test_one_approval_by_a_manager_lets_every_member_spend_on(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(spend_approval.settings.config, "enable_credit", True)
    monkeypatch.setattr(
        spend_approval.settings.config, "expert_spend_approval_threshold_default", 50
    )
    chats = [await _chat(scene, p) for p in (scene.member, scene.other)]
    await add_weekly_spend(scene.expert_id, 50)

    for chat in chats:
        refused = await _run(scene, chat)
        assert refused["error"] == "expert_paused"
        assert "manages the team's experts can approve more" in refused["message"]
    # Nobody is asked for an answer they can't give, and no run waits for one.
    assert not await db.pendinghumanreview.count(where={"organizationId": scene.org_id})
    assert not await db.agentgraphexecution.count(where={"expertId": scene.expert_id})

    async def approve(person: Account) -> httpx.Response:
        return await api.post(
            scene.path("/spending/approve"), headers=scene.headers(person)
        )

    before = await api.get(scene.path(), headers=scene.headers(scene.member))
    assert before.json()["waits_for_spend_approval"] is True
    assert (await approve(scene.member)).status_code == 403
    assert (await approve(scene.owner)).status_code == 403
    assert (await approve(scene.admin)).json()["waits_for_spend_approval"] is False
    for chat in chats:
        assert (await _run(scene, chat))["type"] == "execution_started"


async def test_a_workflow_inside_one_that_runs_waits_for_the_managers_too(
    api: httpx.AsyncClient,
    scene: Scene,
    queue: Queue,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another member's work may have passed the threshold since it started."""
    monkeypatch.setattr(spend_approval.settings.config, "enable_credit", True)
    monkeypatch.setattr(
        spend_approval.settings.config, "expert_spend_approval_threshold_default", 50
    )
    chat = await _chat(scene, scene.member)
    await _run(scene, chat)
    [parent] = queue.entries
    inner, _ = await _published(scene.publisher)
    await add_weekly_spend(scene.expert_id, 50)

    with pytest.raises(ExpertRunPausedError, match="can approve more"):
        await _nested(scene, parent, inner)
    assert len(queue.entries) == 1
    assert not await db.pendinghumanreview.count(where={"organizationId": scene.org_id})

    approved = await api.post(
        scene.path("/spending/approve"), headers=scene.headers(scene.admin)
    )
    assert approved.status_code == 200, approved.text
    await _nested(scene, parent, inner)
    assert len(queue.entries) == 2


async def test_a_weekly_reset_leaves_a_pause_made_by_hand_meanwhile(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It looks at the weekly pause. Then somebody resumes the expert, and pauses
    it by hand."""
    monkeypatch.setattr(
        spend_approval.settings.config, "expert_spend_approval_threshold_default", 0
    )
    await db.expert.update(where={"id": scene.expert_id}, data={"weeklyBudget": 100})
    chat = await _chat(scene, scene.member)
    await add_weekly_spend(scene.expert_id, 100)
    assert (await _run(scene, chat))["error"] == "expert_paused"
    headers = scene.headers(scene.admin)
    others: list[asyncio.Task[None]] = []

    async def resume_and_pause() -> None:
        for step in ("/resume", "/pause"):
            answer = await api.post(scene.path(step), headers=headers)
            assert answer.status_code == 200, answer.text

    looked = scheduling.has_open_weekly_budget_pause

    async def then_others_act(*asked: Any) -> bool:
        found = await looked(*asked)
        others.append(asyncio.create_task(resume_and_pause()))
        async with asyncio.timeout(LOCK_WAIT):
            while not others[0].done() and not await _waiting_for_a_row():
                await asyncio.sleep(0.05)
        return found

    monkeypatch.setattr(scheduling, "has_open_weekly_budget_pause", then_others_act)
    try:
        reset = await api.post(
            scene.path("/budget/reset"), json={"window": "week"}, headers=headers
        )
        assert reset.status_code == 200, reset.text
        async with asyncio.timeout(LOCK_WAIT):
            await others[0]
    finally:
        for task in others:
            await cancel_left_running(task)

    expert = await db.expert.find_unique_or_raise(where={"id": scene.expert_id})
    assert expert.schedulesPausedAt is not None
    [pause] = await db.expertpauseevent.find_many(
        where={"expertId": scene.expert_id, "clearedAt": None}
    )
    assert pause.reason == "Paused by hand"


@pytest.mark.parametrize("change", ["reset", "resume", "approve"])
async def test_without_its_record_a_spending_decision_changes_nothing(
    scene: Scene, monkeypatch: pytest.MonkeyPatch, change: str
) -> None:
    await db.expert.update(
        where={"id": scene.expert_id}, data={"schedulesPausedAt": MID_WINDOW}
    )
    await add_weekly_spend(scene.expert_id, 100)
    monkeypatch.setattr(
        TeamExpertChange, "record", AsyncMock(side_effect=RuntimeError("no audit"))
    )
    who = (scene.admin.user_id, scene.org_id, scene.squad, scene.expert_id)
    with pytest.raises(RuntimeError, match="no audit"):
        if change == "reset":
            await team_expert_spending.restart_window(*who, "week")
        elif change == "resume":
            await team_expert_spending.resume(*who)
        else:
            await team_expert_spending.approve_more(*who)

    assert await expert_spend.get_weekly_spend(scene.expert_id) == 100
    window = spend_approval.approval_window()
    assert not await expert_spend.spend_approved(scene.expert_id, window)
    expert = await db.expert.find_unique_or_raise(where={"id": scene.expert_id})
    assert expert.schedulesPausedAt is not None


async def test_a_paid_step_in_the_chat_waits_for_the_managers_too(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(spend_approval.settings.config, "enable_credit", True)
    monkeypatch.setattr(
        spend_approval.settings.config, "expert_spend_approval_threshold_default", 50
    )
    monkeypatch.setattr(helpers, "_pre_run_charge", lambda *_: (10, {}))
    ran = AsyncMock(return_value=ErrorResponse(message="ran", error="ran"))
    monkeypatch.setattr(run_block, "execute_block", ran)
    chat = await _chat(scene, scene.member)
    step = {"id": f"block:{GetCurrentTimeBlock().id}", "input": {"trigger": "now"}}

    async def paid() -> dict[str, Any]:
        return await _capability(chat, step)

    assert (await paid())["error"] == "ran"
    await add_weekly_spend(scene.expert_id, 50)
    refused = await paid()
    assert refused["error"] == "spend_approval_needed"
    assert "manages the team's experts can approve more" in refused["message"]
    assert ran.await_count == 1
    assert not await db.pendinghumanreview.count(where={"organizationId": scene.org_id})

    approved = await api.post(
        scene.path("/spending/approve"), headers=scene.headers(scene.admin)
    )
    assert approved.status_code == 200, approved.text
    assert (await paid())["error"] == "ran"


@pytest.mark.parametrize(
    ("limit", "words", "pauses"),
    [
        (
            "weeklyBudget",
            "used its credits for this week (60/40), so it is paused",
            True,
        ),
        ("dailyBudget", "used its daily credits (60/40)", False),
        ("fiveHourBudget", "used its 5-hour credits (60/40)", False),
    ],
)
async def test_a_paid_step_in_the_chat_asks_the_limits_as_a_workflow_does(
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
    limit: Literal["weeklyBudget", "dailyBudget", "fiveHourBudget"],
    words: str,
    pauses: bool,
) -> None:
    """Also with the wait for approval switched off, and for one that was approved
    before that was spent."""
    monkeypatch.setattr(spend_approval.settings.config, "enable_credit", True)
    cost = 10
    monkeypatch.setattr(helpers, "_pre_run_charge", lambda *_: (cost, {}))
    ran = AsyncMock(return_value=ErrorResponse(message="ran", error="ran"))
    for module in (run_block, continue_run_block):
        monkeypatch.setattr(module, "execute_block", ran)
    await db.expert.update(
        where={"id": scene.expert_id}, data={"spendApprovalThreshold": 0, limit: 40}
    )
    chat = await _chat(scene, scene.member)
    block = f"block:{GetCurrentTimeBlock().id}"
    review_id = f"copilot-node-{GetCurrentTimeBlock().id}:1"
    await get_or_create_human_review(
        user_id=scene.member.user_id,
        node_exec_id=review_id,
        chat_session_id=chat.session_id,
        input_data={"trigger": "now"},
        message="Go?",
        editable=False,
    )
    await db.pendinghumanreview.update_many(
        where={"nodeExecId": review_id}, data={"status": ReviewStatus.APPROVED}
    )

    async def both() -> list[dict[str, Any]]:
        step = {"id": block, "input": {"trigger": "now"}}
        resumed = await tools.execute_tool(
            "resume_capability",
            {"review_id": review_id},
            chat.user_id,
            chat,
            "call",
            disabled_groups=(),
            disabled_tools=(),
        )
        return [await _capability(chat, step), loads(str(resumed.output))]

    assert [answer["error"] for answer in await both()] == ["ran", "ran"]
    await add_weekly_spend(scene.expert_id, 60)
    for answer in await both():
        assert answer["error"] == "expert_paused", answer
    expert = await db.expert.find_unique_or_raise(where={"id": scene.expert_id})
    assert (expert.schedulesPausedAt is not None) is pauses
    # Whichever of the two asked first.
    if not pauses:
        assert words in (await both())[0]["message"]
    assert ran.await_count == 2
    # What costs nothing goes on.
    cost = 0
    assert (await both())[0]["error"] == "ran"


async def test_a_run_waits_for_the_members_yes_when_the_managers_said_to_ask(
    scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The workflow here only takes an input, which nobody is asked about.
    acts = Resolved(BlockEffect.EXTERNAL, GetCurrentTimeBlock())
    monkeypatch.setattr(subject, "graph_effect", lambda _: acts)
    await db.expert.update(
        where={"id": scene.expert_id}, data={"autopilotMode": "ask_first"}
    )
    chat = await _chat(scene, scene.member)

    held = await _run(scene, chat)

    assert held["type"] == "approval_required", held
    assert not await db.agentgraphexecution.count(where={"expertId": scene.expert_id})
    [card] = await db.pendinghumanreview.find_many(
        where={"organizationId": scene.org_id}
    )
    assert card.userId == scene.member.user_id


async def test_a_resumed_run_is_the_experts_though_the_call_doesnt_say(
    scene: Scene, queue: Queue
) -> None:
    """As an answered review resumes one: with a context of its own."""
    chat = await _chat(scene, scene.member)
    await _run(scene, chat)
    run = await _only_run(scene)
    await db.agentgraphexecution.update(
        where={"id": run.id}, data={"executionStatus": AgentExecutionStatus.REVIEW}
    )

    async def resume() -> None:
        await execution_utils.add_graph_execution(
            graph_id=scene.graph_id,
            user_id=scene.member.user_id,
            graph_exec_id=run.id,
            execution_context=ExecutionContext(),
        )

    await resume()
    assert queue.actors == [scene.expert_id] * 2
    context = queue.entries[-1].execution_context
    assert (context.expert_id, context.files_session_id) == (
        scene.expert_id,
        chat.session_id,
    )

    await db.agentgraphexecution.update(
        where={"id": run.id}, data={"executionStatus": AgentExecutionStatus.REVIEW}
    )
    await db.teammember.delete_many(
        where={"teamId": scene.squad, "userId": scene.member.user_id}
    )
    with pytest.raises(ExpertNotFoundError):
        await resume()


async def test_a_workflow_inside_the_workflow_keeps_the_expert(
    scene: Scene, queue: Queue
) -> None:
    chat = await _chat(scene, scene.member)
    await _run(scene, chat)
    parent = queue.entries[0]
    inner, _ = await _published(scene.publisher)
    around = parent.execution_context.model_copy(
        update={"parent_execution_id": parent.graph_exec_id}
    )

    async def nested(context: ExecutionContext) -> None:
        # As the step that starts one calls it: the expert is in the context.
        await execution_utils.add_graph_execution(
            graph_id=inner,
            graph_version=1,
            user_id=scene.member.user_id,
            execution_context=context,
            organization_id=scene.org_id,
            team_id=scene.squad,
            trigger=execution_utils.ExecutionTrigger.SUBGRAPH,
            trigger_ref=parent.graph_exec_id,
        )

    await nested(around)
    assert queue.actors == [scene.expert_id] * 2
    context = queue.entries[-1].execution_context
    assert (context.expert_id, context.files_session_id) == (
        scene.expert_id,
        chat.session_id,
    )
    row = await db.agentgraphexecution.find_first_or_raise(
        where={"agentGraphId": inner}
    )
    assert row.expertId == scene.expert_id

    # One that lost it would be the member's own, with all that is theirs.
    actor = await team_expert_actor(scene.member.user_id, scene.expert_id)
    with acting_as(actor), pytest.raises(ExpertNotFoundError):
        await nested(around.model_copy(update={"expert_id": None}))


@pytest.mark.parametrize("now", [True, False])
async def test_a_resumed_inner_workflow_asks_as_the_outermost_says(
    scene: Scene, queue: Queue, now: bool
) -> None:
    """The team has no entry for the ones inside, which came with it."""
    [entry] = await db.libraryagent.find_many(
        where={"agentGraphId": scene.graph_id, "teamId": scene.squad}
    )

    async def managers_say(asks: bool) -> None:
        await library_db.save_graph_settings(
            entry.id,
            scene.admin.user_id,
            GraphSettings(human_in_the_loop_safe_mode=asks),
        )

    await managers_say(False)
    await _run(scene, await _chat(scene, scene.member))
    for around in range(2):
        inner, _ = await _published(scene.publisher)
        await _nested(scene, queue.entries[around], inner)
    run = await db.agentgraphexecution.find_first_or_raise(
        where={"agentGraphId": inner}
    )
    await db.agentgraphexecution.update(
        where={"id": run.id}, data={"executionStatus": AgentExecutionStatus.REVIEW}
    )

    await managers_say(now)
    await execution_utils.add_graph_execution(
        graph_id=inner, user_id=run.userId, graph_exec_id=run.id
    )
    asks = [e.execution_context.human_in_the_loop_safe_mode for e in queue.entries]
    assert asks == [False, False, False, now]


async def test_a_run_opens_the_files_of_its_chat_and_no_others(
    scene: Scene, queue: Queue, mocker: MockerFixture
) -> None:
    for module in ("backend.util.file", "backend.util.workspace"):
        mocker.patch(f"{module}.scan_content_safe", AsyncMock())
    chat = await _chat(scene, scene.member)
    another = await _chat(scene, scene.member)
    here = await _file(scene, chat.session_id, "here.txt")
    kept = {
        "of another chat with it": await _file(scene, another.session_id, "b.txt"),
        "on the Files page": await _file(scene, None, "private.txt"),
    }
    await _run(scene, chat)
    entry = queue.entries[0]
    context = entry.execution_context.model_copy(
        update={"graph_exec_id": entry.graph_exec_id}
    )
    actor = await team_expert_actor(scene.member.user_id, scene.expert_id)

    async def opened(file_id: str, context: ExecutionContext) -> str:
        return await store_media_file(
            MediaFileType(f"workspace://{file_id}"),
            context,
            return_format="for_external_api",
        )

    with acting_as(actor), separate_exec_files(entry.graph_exec_id):
        assert (await opened(here, context)).startswith("data:text/plain")
        for file_id in kept.values():
            with pytest.raises((ValueError, FileNotFoundError, PermissionError)):
                await opened(file_id, context)
        # A run nobody started from a chat has none.
        with pytest.raises((ValueError, FileNotFoundError, PermissionError)):
            await opened(here, context.model_copy(update={"files_session_id": None}))
        made = await store_media_file(
            MediaFileType("data:text/plain;base64,aGk="),
            context,
            return_format="for_block_output",
        )
    saved = await db.userworkspacefile.find_unique_or_raise(
        where={"id": made.removeprefix("workspace://").split("#")[0]}
    )
    assert saved.path.startswith(f"/sessions/{chat.session_id}/")


async def test_the_result_lands_in_the_chat_the_run_was_started_from(
    scene: Scene, queue: Queue
) -> None:
    chat = await _chat(scene, scene.member)
    await _run(scene, chat)
    newer = await _chat(scene, scene.member)
    others = await _chat(scene, scene.other)
    started_from = queue.entries[0].execution_context.files_session_id

    async def posted(session_id: str | None) -> str | None:
        return await chat_db.append_expert_run_message(
            user_id=scene.member.user_id,
            expert_id=scene.expert_id,
            content="I ran it.",
            message_id=str(uuid.uuid4()),
            organization_id=scene.org_id,
            team_id=scene.squad,
            session_id=session_id,
        )

    assert await posted(started_from) == chat.session_id
    assert await db.chatmessage.count(where={"sessionId": newer.session_id}) == 0
    # Somebody else's chat, or one that is gone, gets nothing, and none is made.
    assert await posted(others.session_id) is None
    assert await posted(str(uuid.uuid4())) is None
    assert await db.chatsession.count(where={"expertId": scene.expert_id}) == 3


async def test_entries_made_hidden_before_are_shown(
    accounts: Accounts, scene: Scene
) -> None:
    """Only those an expert at work in a live team has."""
    another = await accounts.workflow(scene.admin, scene.org_id, scene.squad)
    theirs = {"teamId": scene.squad, "userId": None}
    await db.libraryagent.update_many(where=theirs, data={"isHidden": True})
    made_by_the_team = await db.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "isCreatedByUser": True,
            "isHidden": True,
            "agentGraphId": another.graph_id,
            "agentGraphVersion": 1,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
        }
    )
    unused, _ = await _published(scene.publisher)
    no_experts = await db.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "isHidden": True,
            "agentGraphId": unused,
            "agentGraphVersion": 1,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
        }
    )
    retired = await _expert_with_its_own(scene, scene.squad)
    await db.expert.update(where={"id": retired[0]}, data={"isArchived": True})
    closed = await accounts.team(scene.org_id, scene.admin)
    in_closed_team = await _expert_with_its_own(scene, closed)
    await db.team.update(where={"id": closed}, data={"archivedAt": MID_WINDOW})
    # Taken back at the end: it reaches every team in the database.
    with pytest.raises(_TakenBack):
        async with db.tx() as tx:
            for statement in sql_statements(MIGRATION.read_text(encoding="utf-8")):
                await tx.execute_raw(statement)
            entries = await tx.libraryagent.find_many(
                where={"organizationId": scene.org_id, "userId": None}
            )
            raise _TakenBack
    assert {entry.id for entry in entries if entry.isHidden} == {
        made_by_the_team.id,
        no_experts.id,
        retired[1],
        in_closed_team[1],
    }
    # Those four, and the one the team's expert at work has.
    assert len(entries) == 5


class _TakenBack(Exception):
    pass


async def _expert_with_its_own(scene: Scene, team_id: str) -> tuple[str, str]:
    """An expert of that team, and the hidden entry only it has."""
    graph_id, _ = await _published(scene.publisher)
    place = {"organizationId": scene.org_id, "teamId": team_id}
    entry = await db.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "isHidden": True,
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            **place,
        }
    )
    expert = await db.expert.create(
        data={
            "name": "Cy",
            "role": "",
            "identity": "You are Cy.",
            "ownerType": OwnerType.TEAM,
            "visibility": ResourceVisibility.TEAM,
            "Workflows": {"create": [{"libraryAgentId": entry.id}]},
            **place,
        }
    )
    return expert.id, entry.id


async def _published(publisher: Account) -> tuple[str, str]:
    """A workflow of *publisher*'s in the marketplace: its id and its listing's."""
    graph = await _brief(publisher)
    listing = await db.storelisting.create(
        data={
            "slug": f"brief-{uuid.uuid4().hex[:8]}",
            "agentGraphId": graph.id,
            "owningUserId": publisher.user_id,
            "owningOrgId": publisher.org_id,
            "hasApprovedVersion": True,
        }
    )
    version = await db.storelistingversion.create(
        data={
            "storeListingId": listing.id,
            "agentGraphId": graph.id,
            "agentGraphVersion": 1,
            "name": "Weekly brief",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.APPROVED,
            "organizationId": publisher.org_id,
            "teamId": publisher.team_id,
        }
    )
    return graph.id, version.id


def _steps(**github_step: Any) -> dict[str, Any]:
    """A workflow that says the time, with a step on GitHub if one is given."""
    nodes = [
        graph_db.Node(
            block_id=GetCurrentTimeBlock().id, input_default={"trigger": "now"}
        )
    ]
    if github_step:
        asked = {"repo_url": "https://github.com/acme/site", **github_step}
        nodes.append(
            graph_db.Node(block_id=GithubListIssuesBlock().id, input_default=asked)
        )
    graph = graph_db.Graph(name="Our brief", description="", nodes=nodes)
    return graph.model_dump(mode="json")


async def _brief(publisher: Account, **named: Any) -> graph_db.GraphModel:
    brief = graph_db.Graph(
        name="Weekly brief",
        description="",
        nodes=[
            graph_db.Node(
                block_id=AgentInputBlock().id,
                input_default={"name": "brief", "value": "This week"},
            )
        ],
        **named,
    )
    return await graph_db.create_graph(
        graph_db.make_graph_model(brief, publisher.user_id),
        publisher.user_id,
        organization_id=publisher.org_id,
        team_id=publisher.team_id,
    )


async def _newer_version(scene: Scene) -> str:
    """Version 2 of the workflow, approved in the marketplace; its slug there."""
    publisher = scene.publisher
    await _brief(publisher, id=scene.graph_id, version=2)
    listing = await db.storelisting.find_first_or_raise(
        where={"agentGraphId": scene.graph_id}
    )
    newer = await db.storelistingversion.create(
        data={
            "storeListingId": listing.id,
            "version": 2,
            "agentGraphId": scene.graph_id,
            "agentGraphVersion": 2,
            "name": "Weekly brief",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.APPROVED,
            "organizationId": publisher.org_id,
            "teamId": publisher.team_id,
        }
    )
    await db.storelisting.update(
        where={"id": listing.id}, data={"activeVersionId": newer.id}
    )
    return await _slug(scene)


async def _slug(scene: Scene) -> str:
    """Its address in the marketplace."""
    listing = await db.storelisting.find_first_or_raise(
        where={"agentGraphId": scene.graph_id}
    )
    if listing.activeVersionId is None:
        version = await db.storelistingversion.find_first_or_raise(
            where={"storeListingId": listing.id}
        )
        await db.storelisting.update(
            where={"id": listing.id}, data={"activeVersionId": version.id}
        )
    profile = await db.profile.find_first_or_raise(
        where={"userId": scene.publisher.user_id}
    )
    return f"{profile.username}/{listing.slug}"


async def _chat(scene: Scene, person: Account) -> ChatSession:
    return await create_chat_session(
        person.user_id, dry_run=False, expert_id=scene.expert_id
    )


async def _tool(chat: ChatSession, name: str, **asked: Any) -> dict[str, Any]:
    return await _capability(chat, {"id": f"tool:{name}", "input": asked})


async def _capability(chat: ChatSession, asked: dict[str, Any]) -> dict[str, Any]:
    answered = await tools.execute_tool(
        "run_capability",
        asked,
        chat.user_id,
        chat,
        "call",
        disabled_groups=(),
        disabled_tools=(),
    )
    return loads(str(answered.output))


async def _run(scene: Scene, chat: ChatSession, **asked: Any) -> dict[str, Any]:
    return await _tool(
        chat,
        "run_agent",
        library_agent_id=scene.graph_id,
        use_defaults=True,
        **asked,
    )


async def _nested(scene: Scene, parent: GraphExecutionEntry, graph_id: str) -> None:
    """As a step of *parent* starts a workflow: the expert is in its context."""
    await execution_utils.add_graph_execution(
        graph_id=graph_id,
        graph_version=1,
        user_id=parent.user_id,
        execution_context=parent.execution_context.model_copy(
            update={"parent_execution_id": parent.graph_exec_id}
        ),
        organization_id=scene.org_id,
        team_id=scene.squad,
        trigger=execution_utils.ExecutionTrigger.SUBGRAPH,
        trigger_ref=parent.graph_exec_id,
    )


async def _waits_for_an_answer(scene: Scene) -> str:
    """The member's one run, as a step that asks them leaves it; the review."""
    run = await _only_run(scene)
    step = await db.agentnodeexecution.find_first_or_raise(
        where={"agentGraphExecutionId": run.id}
    )
    review = AgentExecutionStatus.REVIEW
    await db.agentnodeexecution.update(
        where={"id": step.id}, data={"executionStatus": review}
    )
    await db.agentgraphexecution.update(
        where={"id": run.id}, data={"executionStatus": review}
    )
    await _ask(run, step.id)
    return step.id


async def _ask(run: prisma.models.AgentGraphExecution, step_id: str) -> None:
    await get_or_create_human_review(
        user_id=run.userId,
        node_exec_id=step_id,
        input_data={"text": "Go?"},
        message="Go?",
        editable=False,
        graph_exec_id=run.id,
        graph_id=run.agentGraphId,
        graph_version=run.agentGraphVersion,
        organization_id=run.organizationId,
        team_id=run.teamId,
    )


async def _one_more(scene: Scene) -> str:
    """Another step of the member's one run that waits for an answer. Returns the
    step's id, which is its review's too."""
    run = await _only_run(scene)
    node = await db.agentnode.find_first_or_raise(
        where={"agentGraphId": scene.graph_id}
    )
    step = await db.agentnodeexecution.create(
        data={
            "agentGraphExecutionId": run.id,
            "agentNodeId": node.id,
            "executionStatus": AgentExecutionStatus.REVIEW,
        }
    )
    await _ask(run, step.id)
    return step.id


async def _card(scene: Scene, chat: ChatSession, step_id: str) -> str:
    """The card in the chat for a step that waits."""
    run = await _only_run(scene)
    step = WorkflowStep(
        graph_id=run.agentGraphId,
        graph_version=run.agentGraphVersion,
        graph_exec_id=run.id,
        node_exec_id=step_id,
        name="Brief",
    )
    card = step_card_id(scene.member.user_id, step_id)
    await get_or_create_human_review(
        user_id=scene.member.user_id,
        node_exec_id=card,
        input_data={"workflow": step.model_dump()},
        message="Go?",
        editable=False,
        chat_session_id=chat.session_id,
        organization_id=scene.org_id,
        team_id=scene.squad,
    )
    return card


async def _answer(api: httpx.AsyncClient, scene: Scene, review: str) -> httpx.Response:
    return await api.post(
        "/api/review/action",
        json={"reviews": [{"node_exec_id": review, "approved": True}]},
        headers=scene.headers(scene.member),
    )


async def _waiting_for_a_row() -> bool:
    """Whether a session waits for a row another transaction has locked."""
    [row] = await db.query_raw(
        "SELECT count(*)::int AS n FROM pg_stat_activity "
        "WHERE datname = current_database() AND wait_event_type = 'Lock' "
        "AND wait_event IN ('transactionid', 'tuple')"
    )
    return row["n"] > 0


async def _start_run(scene: Scene, person: Account) -> None:
    await execution_utils.add_graph_execution(
        graph_id=scene.graph_id,
        graph_version=1,
        user_id=person.user_id,
        expert_id=scene.expert_id,
    )


async def _only_run(scene: Scene) -> prisma.models.AgentGraphExecution:
    [run] = await db.agentgraphexecution.find_many(
        where={"organizationId": scene.org_id}
    )
    return run


async def _readable(scene: Scene, person: Account) -> bool:
    """Asked as a caller that names the team without having checked it."""
    return (
        await graph_db.get_graph(
            scene.graph_id,
            1,
            user_id=person.user_id,
            organization_id=scene.org_id,
            team_id=scene.squad,
        )
        is not None
    )


async def _library_answers(
    api: httpx.AsyncClient, scene: Scene, person: Account
) -> list[tuple[str, int, int]]:
    """In the team, at the organization's home and in the person's own space: whether
    the library lists the workflow, and what opening its entry and it answers."""
    entry = await db.libraryagent.find_first_or_raise(
        where={"agentGraphId": scene.graph_id, "teamId": scene.squad}
    )
    answers: list[tuple[str, int, int]] = []
    for headers in (
        scene.headers(person),
        {**person.signed_in(), "X-Org-Id": scene.org_id},
        person.headers(),
    ):
        library = await api.get("/api/library/agents", headers=headers)
        listed = f"refused: {library.status_code}"
        if library.status_code == 200:
            ids = {agent["id"] for agent in library.json()["agents"]}
            listed = "listed" if entry.id in ids else "not listed"
        opened = [
            (await api.get(path, headers=headers)).status_code
            for path in (
                f"/api/library/agents/{entry.id}",
                f"/api/graphs/{scene.graph_id}",
            )
        ]
        answers.append((listed, opened[0], opened[1]))
    return answers


async def _file(scene: Scene, session_id: str | None, name: str) -> str:
    workspace = await workspace_db.get_or_create_workspace(scene.member.user_id)
    manager = WorkspaceManager(
        scene.member.user_id,
        workspace.id,
        session_id,
        organization_id=scene.org_id,
        team_id=scene.squad,
    )
    return (await manager.write_file(b"hello", name)).id
