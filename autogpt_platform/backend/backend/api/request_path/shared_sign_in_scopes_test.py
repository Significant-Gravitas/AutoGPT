"""What a sign-in made for a team, or for the organization, asks a service for,
through the real app and Postgres: what the work there needs, or everything our steps
can use while nothing there uses the service yet."""

from collections.abc import AsyncIterator, Iterator
from datetime import datetime, timezone
from typing import Any

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OwnerType, ResourceVisibility, SubmissionStatus
from prisma.models import AgentGraph
from pydantic import BaseModel

from backend.api.features.integrations import sign_in_scopes, workflow_chains
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks import get_block_definition, get_blocks
from backend.blocks._base import Block
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.google.calendar import GoogleCalendarReadEventsBlock
from backend.blocks.google.gmail import (
    GmailListLabelsBlock,
    GmailReadBlock,
    GmailSendBlock,
)
from backend.blocks.llm import AITextGeneratorBlock
from backend.blocks.stripe_link.mpp import StripeLinkMPPPayBlock
from backend.data.db import prisma
from backend.data.profile import ensure_profile
from backend.integrations.oauth.google import GoogleOAuthHandler
from backend.integrations.providers import ProviderName
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")

GOOGLE = "https://www.googleapis.com/auth/"
READ = {f"{GOOGLE}gmail.readonly"}
SEND = {f"{GOOGLE}gmail.send"}
CALENDAR = {f"{GOOGLE}calendar.readonly"}
LABELS = {f"{GOOGLE}gmail.labels"}
# What onboarding asks for (`lib/google-access.ts`), which a test there holds to our
# steps.
ALL_OF_GOOGLE = {
    f"{GOOGLE}{name}"
    for name in (
        "calendar",
        "calendar.readonly",
        "drive.file",
        "gmail.labels",
        "gmail.modify",
        "gmail.readonly",
        "gmail.send",
    )
}


class Scene(BaseModel):
    """Squad's admin and a member of it. The organization's owner isn't in Squad."""

    owner: Account
    lead: Account
    member: Account
    outsider: Account
    org_id: str
    general: str
    squad: str
    other_squad: str


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest.fixture(autouse=True)
def google_configured(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Our Google steps are off where no Google client is set up, as in these tests."""
    for block_id in get_blocks():
        block = get_block_definition(block_id)
        assert block
        if "/google/" in f"/{type(block).__module__.replace('.', '/')}":
            monkeypatch.setattr(block, "disabled", False)
    sign_in_scopes.scopes_of_every_step.cache_clear()
    yield
    sign_in_scopes.scopes_of_every_step.cache_clear()


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts) -> AsyncIterator[Scene]:
    owner, lead, member, outsider = [await accounts.personal() for _ in range(4)]
    org_id, general = await accounts.team_org(owner)
    for person in (lead, member, outsider):
        await accounts.join(person, org_id, general)
    squad = await accounts.team(org_id, member)
    other_squad = await accounts.team(org_id, outsider)
    await prisma.teammember.create(
        data={"teamId": squad, "userId": lead.user_id, "isAdmin": True}
    )
    yield Scene(
        owner=owner,
        lead=lead,
        member=member,
        outsider=outsider,
        org_id=org_id,
        general=general,
        squad=squad,
        other_squad=other_squad,
    )
    await prisma.agentpreset.delete_many(where={"organizationId": org_id})
    await prisma.libraryagent.delete_many(where={"organizationId": org_id})
    await prisma.storelisting.delete_many(
        where={"owningOrgId": {"in": [org_id, outsider.org_id]}}
    )


async def test_asks_for_everything_until_something_uses_the_service(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    assert await _google(api, scene) == (ALL_OF_GOOGLE, "uses_none")

    await _workflow(scene, GmailReadBlock)

    assert await _google(api, scene) == (READ, "needs_these")
    # Another service isn't narrowed by it.
    assert (await _asked(api, scene))["stripe_link"]["work_there"] == "uses_none"


async def test_counts_only_the_work_that_is_the_teams(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _workflow(scene, GmailReadBlock)
    # Neither another team's, nor one that is gone, nor a colleague's own.
    await _workflow(scene, GmailSendBlock, team_id=scene.other_squad)
    await _workflow(scene, GmailSendBlock, deleted=True)
    await _workflow(scene, GmailSendBlock, owner=scene.member)
    # Kept for the whole organization.
    await _workflow(scene, GoogleCalendarReadEventsBlock, team_id=None)

    assert await _google(api, scene) == (READ, "needs_these")
    # Every team may use the organization's own, whoever connects it.
    assert await _google(api, scene, scene.owner, team_id=None) == (
        READ | SEND | CALENDAR,
        "needs_these",
    )


async def test_counts_what_the_teams_experts_do(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _workflow(scene, GmailReadBlock)
    # Kept for the whole organization, so it counts here through the expert only.
    entry = await _workflow(scene, GmailSendBlock, team_id=None)
    expert_id = await _expert(scene, entry)

    assert await _google(api, scene) == (READ | SEND, "needs_these")

    # A colleague's own expert there isn't the team's.
    own = await _workflow(scene, GoogleCalendarReadEventsBlock, owner=scene.member)
    await prisma.expert.create(
        data={
            "name": "Maria",
            "role": "Marketing",
            "identity": "You are Maria.",
            "ownerType": OwnerType.USER,
            "ownerUserId": scene.member.user_id,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
            "Workflows": {"create": [{"libraryAgentId": own}]},
        }
    )
    assert await _google(api, scene) == (READ | SEND, "needs_these")

    # Once they are fired, their work doesn't count.
    await prisma.expert.update(where={"id": expert_id}, data={"isArchived": True})
    assert await _google(api, scene) == (READ, "needs_these")


@pytest.mark.parametrize(
    ("kind", "read"),
    [
        ("the team's own", True),
        ("the organization's own", True),
        ("run by one it runs", True),
        ("in two versions", True),
        ("somebody else's, in the Marketplace", True),
        ("somebody else's", False),
        ("another team's", False),
        ("in a version that is gone", False),
        ("too many", False),
        ("with too many steps", False),
        ("named as it runs", False),
        ("in a version named as it runs", False),
        ("in a version that can't be", False),
    ],
)
@pytest.mark.parametrize("parents_step", [GmailReadBlock, AITextGeneratorBlock])
async def test_counts_the_workflows_they_run_or_says_it_cant(
    api: httpx.AsyncClient,
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
    parents_step: type[Block],
    kind: str,
    read: bool,
) -> None:
    """Though the library has no entry for them, and whether or not the workflow that
    runs them signs in to the service itself."""
    runs = await _that_sends(scene, kind, monkeypatch)
    entry = await _entry(scene, await _graph(scene, [_node(parents_step), *runs]))
    await _expert(scene, entry)

    asked = await _asked(api, scene)
    if read:
        needs = SEND | (READ if parents_step is GmailReadBlock else set())
        assert await _google(api, scene) == (needs, "needs_these")
        assert asked["stripe_link"]["work_there"] == "uses_none"
        assert await _scopes_of_its_workflow(api, scene) == {"google": sorted(needs)}
    else:
        assert await _google(api, scene) == (ALL_OF_GOOGLE, "not_all_read")
        assert asked["stripe_link"]["work_there"] == "not_all_read"
        assert await _scopes_of_its_workflow(api, scene) is None


async def test_workflows_that_run_each_other_are_read_once(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    first = await _graph(scene, [_node(GmailReadBlock)])
    second = await _graph(scene, [_node(GmailSendBlock), _runs(first)])
    await prisma.agentnode.create(
        data={
            "agentBlockId": AgentExecutorBlock().id,
            "agentGraphId": first.id,
            "agentGraphVersion": first.version,
            "constantInput": SafeJson(_runs(second).input),
        }
    )
    await _entry(scene, first)

    assert await _google(api, scene) == (READ | SEND, "needs_these")


async def test_a_step_that_names_no_workflow_runs_none(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """As a copy keeps one, where the original named a workflow of its new owner."""
    blank = Node(
        block_id=AgentExecutorBlock().id, input={"graph_id": "", "graph_version": 1}
    )
    await _entry(scene, await _graph(scene, [_node(GmailReadBlock), blank]))

    assert await _google(api, scene) == (READ, "needs_these")


async def test_counts_an_older_version_that_a_saved_input_runs(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    older = await _graph(scene, [_node(GmailSendBlock)])
    newer = await _graph(scene, [_node(GmailReadBlock)], newer_than=older)
    await _entry(scene, newer)
    assert await _google(api, scene) == (READ, "needs_these")

    preset_id = await _saved_input(scene, older)

    assert await _google(api, scene) == (READ | SEND, "needs_these")

    await prisma.agentpreset.update(where={"id": preset_id}, data={"isDeleted": True})
    assert await _google(api, scene) == (READ, "needs_these")


async def test_counts_the_callers_own_workflow_there(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _workflow(scene, GmailReadBlock, owner=scene.lead)

    assert await _google(api, scene) == (READ, "needs_these")


async def test_a_step_that_is_switched_off_needs_nothing(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    await _entry(
        scene, await _graph(scene, [_node(GmailReadBlock), _node(GmailSendBlock)])
    )
    assert await _google(api, scene) == (READ | SEND, "needs_these")

    sends = get_block_definition(GmailSendBlock().id)
    monkeypatch.setattr(sends, "disabled", True)

    assert await _google(api, scene) == (READ, "needs_these")


async def test_an_archived_workflow_still_counts(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Archiving it stops neither its triggers nor its schedules."""
    await _workflow(scene, GmailReadBlock)
    listed = await _from_the_marketplace(scene, [_node(GmailSendBlock)])
    entry_id = await _installed(scene, listed, by=scene.lead)
    assert await _google(api, scene) == (READ | SEND, "needs_these")

    await prisma.libraryagent.update(where={"id": entry_id}, data={"isDeleted": True})
    assert await _google(api, scene) == (READ, "needs_these")


@pytest.mark.parametrize(
    ("whose", "runs_in", "counts"),
    [
        ("lead", "squad", True),
        ("the team", "squad", True),
        # Neither a colleague's own, nor one that runs in another team.
        ("member", "squad", False),
        ("lead", "general", False),
    ],
)
async def test_counts_a_saved_input_where_it_runs(
    api: httpx.AsyncClient, scene: Scene, whose: str, runs_in: str, counts: bool
) -> None:
    """Of a workflow from the Marketplace, which stays in its creator's organization,
    and whose archived entry is kept for the whole organization."""
    await _workflow(scene, GmailReadBlock)
    listed = await _from_the_marketplace(scene, [_node(GmailSendBlock)])
    owner = None if whose == "the team" else getattr(scene, whose)
    await _installed(scene, listed, by=owner, team_id=None)
    assert await _google(api, scene) == (READ, "needs_these")

    await _saved_input(
        scene, listed, by=owner or scene.member, team_id=getattr(scene, runs_in)
    )

    needs = READ | SEND if counts else READ
    assert await _google(api, scene) == (needs, "needs_these")


async def test_a_team_that_is_gone_needs_nothing(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _workflow(scene, GmailReadBlock)
    await _workflow(scene, GmailSendBlock, team_id=scene.other_squad)
    entry = await _workflow(
        scene, GoogleCalendarReadEventsBlock, team_id=scene.other_squad
    )
    await _expert(scene, entry, team_id=scene.other_squad)
    older = await _graph(
        scene, [_node(GmailListLabelsBlock)], team_id=scene.other_squad
    )
    await _saved_input(scene, older)
    everywhere = (READ | SEND | CALENDAR | LABELS, "needs_these")
    assert await _google(api, scene, scene.owner, team_id=None) == everywhere

    await prisma.team.update(
        where={"id": scene.other_squad}, data={"archivedAt": datetime.now(timezone.utc)}
    )

    assert await _google(api, scene, scene.owner, team_id=None) == (READ, "needs_these")


async def test_a_step_that_takes_one_of_several_services_counts_for_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    [field] = GmailReadBlock().input_schema.get_credentials_fields_info().values()
    either = field.model_copy(
        update={"provider": frozenset({ProviderName.GOOGLE, ProviderName.GITHUB})}
    )
    monkeypatch.setattr(
        GmailReadBlock.Input,
        "get_credentials_fields_info",
        classmethod(lambda _: {"credentials": either}),
    )

    assert sign_in_scopes.scopes_of_steps([GmailReadBlock().id]) == {}


@pytest.mark.parametrize(
    ("person", "team", "status"),
    [
        ("lead", "squad", 200),
        ("member", "squad", 403),
        ("outsider", "squad", 403),
        ("owner", "squad", 403),
        ("lead", None, 403),
        ("owner", None, 200),
        ("lead", "no-such-team", 404),
    ],
)
async def test_only_who_may_connect_there_asks(
    api: httpx.AsyncClient, scene: Scene, person: str, team: str | None, status: int
) -> None:
    team_id = scene.squad if team == "squad" else team
    answer = await _ask(api, scene, getattr(scene, person), team_id)

    assert answer.status_code == status, answer.text


async def test_lists_only_services_a_step_needs_something_of(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _workflow(scene, StripeLinkMPPPayBlock)

    asked = await _asked(api, scene)

    assert asked["stripe_link"] == {
        "provider": "stripe_link",
        "scopes": ["payment_methods.agentic", "userinfo:read"],
        "work_there": "needs_these",
    }
    # It is signed in to as well, but none of its steps needs a scope.
    assert "codex" not in asked


class Node(BaseModel):
    block_id: str
    input: dict[str, Any] = {}
    # Its input that a step before it fills in.
    linked: str | None = None


def _node(block: type[Block]) -> Node:
    return Node(block_id=block().id)


def _runs(graph: AgentGraph) -> Node:
    return Node(
        block_id=AgentExecutorBlock().id,
        input={"graph_id": graph.id, "graph_version": graph.version},
    )


async def _that_sends(
    scene: Scene, kind: str, monkeypatch: pytest.MonkeyPatch
) -> list[Node]:
    """What runs a workflow of that *kind*, one step of which sends an email."""
    sends = [_node(GmailSendBlock)]
    match kind:
        case "the organization's own":
            return [_runs(await _graph(scene, sends, team_id=None))]
        case "run by one it runs":
            child = await _graph(scene, [_runs(await _graph(scene, sends))])
            return [_runs(child)]
        case "in two versions":
            older = await _graph(scene, sends)
            newer = await _graph(scene, [_node(AITextGeneratorBlock)], newer_than=older)
            return [_runs(older), _runs(newer)]
        case "somebody else's, in the Marketplace":
            child = await _graph(
                scene, sends, owner=scene.outsider, team_id=scene.other_squad
            )
            await _publish(child)
            return [_runs(child)]
        case "somebody else's":
            return [_runs(await _graph(scene, sends, owner=scene.member))]
        case "another team's":
            return [_runs(await _graph(scene, sends, team_id=scene.other_squad))]
        case "in a version that is gone":
            child = await _graph(scene, sends)
            return [_runs(child.model_copy(update={"version": 7}))]
        case "named as it runs":
            child = await _graph(scene, sends)
            return [_runs(child).model_copy(update={"linked": "graph_id"})]
        case "in a version named as it runs":
            child = await _graph(scene, sends)
            return [_runs(child).model_copy(update={"linked": "graph_version"})]
        case "in a version that can't be":
            child = await _graph(scene, sends)
            return [_runs(child.model_copy(update={"version": 0}))]
        case "too many":
            monkeypatch.setattr(workflow_chains, "MAX_WORKFLOWS", 1)
        case "with too many steps":
            monkeypatch.setattr(workflow_chains, "MAX_STEPS", 2)
    return [_runs(await _graph(scene, sends))]


async def _graph(
    scene: Scene,
    nodes: list[Node],
    *,
    team_id: str | None = "",
    owner: Account | None = None,
    newer_than: AgentGraph | None = None,
) -> AgentGraph:
    """A workflow in Squad, or in *team_id*; the team's own unless it is *owner*'s."""
    place = scene.squad if team_id == "" else team_id
    version = (
        {"id": newer_than.id, "version": newer_than.version + 1} if newer_than else {}
    )
    graph = await prisma.agentgraph.create(
        data={
            **version,
            "userId": owner.user_id if owner else None,
            "ownerType": _owner_type(owner, place),
            "name": "Weekly brief",
            "description": "",
            "organizationId": scene.org_id,
            "teamId": place,
            "Nodes": {
                "create": [
                    {
                        "agentBlockId": node.block_id,
                        "constantInput": SafeJson(node.input),
                    }
                    for node in nodes
                ]
            },
        },
        include={"Nodes": True},
    )
    for node in nodes:
        if node.linked:
            [source] = [n for n in graph.Nodes or [] if n.agentBlockId != node.block_id]
            [sink] = [n for n in graph.Nodes or [] if n.agentBlockId == node.block_id]
            await prisma.agentnodelink.create(
                data={
                    "agentNodeSourceId": source.id,
                    "sourceName": "result",
                    "agentNodeSinkId": sink.id,
                    "sinkName": node.linked,
                }
            )
    return graph


async def _entry(scene: Scene, graph: AgentGraph, *, deleted: bool = False) -> str:
    entry = await prisma.libraryagent.create(
        data={
            "userId": graph.userId,
            "ownerType": graph.ownerType,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": scene.org_id,
            "teamId": graph.teamId,
            "isDeleted": deleted,
        }
    )
    return entry.id


async def _from_the_marketplace(scene: Scene, nodes: list[Node]) -> AgentGraph:
    """A workflow that somebody made in their own organization, and listed."""
    creator = scene.outsider
    graph = await prisma.agentgraph.create(
        data={
            "userId": creator.user_id,
            "ownerType": OwnerType.USER,
            "name": "Weekly brief",
            "description": "",
            "organizationId": creator.org_id,
            "teamId": creator.team_id,
            "Nodes": {"create": [{"agentBlockId": node.block_id} for node in nodes]},
        }
    )
    await _publish(graph)
    return graph


async def _installed(
    scene: Scene,
    graph: AgentGraph,
    *,
    by: Account | None,
    team_id: str | None = "",
    archived: bool = True,
) -> str:
    """Its entry in Squad's library, or in *team_id*'s; the team's or the
    organization's own unless it is *by*'s."""
    place = scene.squad if team_id == "" else team_id
    entry = await prisma.libraryagent.create(
        data={
            "userId": by.user_id if by else None,
            "ownerType": _owner_type(by, place),
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": scene.org_id,
            "teamId": place,
            "isArchived": archived,
        }
    )
    return entry.id


async def _publish(graph: AgentGraph) -> None:
    author = graph.userId
    assert author
    await ensure_profile(author, f"{author}@example.com")
    listing = await prisma.storelisting.create(
        data={
            "slug": f"brief-{graph.id}",
            "agentGraphId": graph.id,
            "owningUserId": author,
            "owningOrgId": graph.organizationId,
            "hasApprovedVersion": True,
        }
    )
    await prisma.storelistingversion.create(
        data={
            "storeListingId": listing.id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "name": "Brief",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.APPROVED,
            "organizationId": graph.organizationId,
            "teamId": graph.teamId,
        }
    )


async def _saved_input(
    scene: Scene,
    graph: AgentGraph,
    *,
    by: Account | None = None,
    team_id: str | None = None,
) -> str:
    team_id = team_id or graph.teamId
    in_squad = team_id == scene.squad
    preset = await prisma.agentpreset.create(
        data={
            "name": "Mondays",
            "description": "",
            "userId": (by or (scene.member if in_squad else scene.outsider)).user_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": scene.org_id,
            "teamId": team_id,
        }
    )
    return preset.id


def _owner_type(owner: Account | None, team_id: str | None) -> OwnerType:
    if owner:
        return OwnerType.USER
    return OwnerType.TEAM if team_id else OwnerType.ORG


async def _workflow(
    scene: Scene,
    block: type[Block],
    *,
    team_id: str | None = "",
    owner: Account | None = None,
    deleted: bool = False,
) -> str:
    """The library's entry of a workflow with one step."""
    graph = await _graph(scene, [_node(block)], team_id=team_id, owner=owner)
    return await _entry(scene, graph, deleted=deleted)


async def _expert(scene: Scene, entry_id: str, *, team_id: str | None = None) -> str:
    """One of Squad's experts, or of *team_id*'s, with that workflow."""
    expert = await prisma.expert.create(
        data={
            "name": "Quinn",
            "role": "Bookkeeper",
            "identity": "You are Quinn.",
            "ownerType": OwnerType.TEAM,
            "visibility": ResourceVisibility.TEAM,
            "organizationId": scene.org_id,
            "teamId": team_id or scene.squad,
            "Workflows": {"create": [{"libraryAgentId": entry_id}]},
        }
    )
    return expert.id


async def _scopes_of_its_workflow(
    api: httpx.AsyncClient, scene: Scene
) -> dict[str, list[str]] | None:
    """As the team's one expert is listed, and read by itself."""
    experts = f"/api/orgs/{scene.org_id}/workspaces/{scene.squad}/experts"
    headers = scene.lead.headers(scene.org_id, scene.general)
    listed = await api.get(experts, headers=headers)
    assert listed.status_code == 200, listed.text
    [expert] = listed.json()["experts"]
    read = await api.get(f"{experts}/{expert['id']}", headers=headers)
    [workflow] = expert["workflows"]
    assert read.json()["expert"]["workflows"] == [workflow]
    return workflow["integration_scopes"]


async def _ask(
    api: httpx.AsyncClient, scene: Scene, person: Account, team_id: str | None
) -> httpx.Response:
    return await api.get(
        "/api/integrations/shared-credentials/sign-in-scopes",
        params={"team_id": team_id} if team_id else {},
        headers=person.headers(scene.org_id, scene.general),
    )


async def _asked(
    api: httpx.AsyncClient,
    scene: Scene,
    person: Account | None = None,
    team_id: str | None = "",
) -> dict[str, dict]:
    place = scene.squad if team_id == "" else team_id
    answer = await _ask(api, scene, person or scene.lead, place)
    assert answer.status_code == 200, answer.text
    return {service["provider"]: service for service in answer.json()}


async def _google(
    api: httpx.AsyncClient,
    scene: Scene,
    person: Account | None = None,
    team_id: str | None = "",
) -> tuple[set[str], str]:
    """What Google is asked for beside who signs in, and what the work there needs of
    it."""
    google = (await _asked(api, scene, person, team_id))["google"]
    who = set(GoogleOAuthHandler.DEFAULT_SCOPES)
    assert who <= set(google["scopes"])
    return set(google["scopes"]) - who, google["work_there"]
