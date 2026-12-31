"""What a sign-in made for a team, or for the organization, asks a service for,
through the real app and Postgres: what the work there needs, or everything our steps
can use while nothing there uses the service yet."""

from collections.abc import AsyncIterator, Iterator

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OwnerType, ResourceVisibility
from pydantic import BaseModel

from backend.api.features.integrations import sign_in_scopes
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks import get_block_definition, get_blocks
from backend.blocks.google.calendar import GoogleCalendarReadEventsBlock
from backend.blocks.google.gmail import GmailReadBlock, GmailSendBlock
from backend.blocks.stripe_link.mpp import StripeLinkMPPPayBlock
from backend.data.db import prisma
from backend.integrations.oauth.google import GoogleOAuthHandler

pytestmark = pytest.mark.asyncio(loop_scope="session")

GOOGLE = "https://www.googleapis.com/auth/"
READ = {f"{GOOGLE}gmail.readonly"}
SEND = {f"{GOOGLE}gmail.send"}
CALENDAR = {f"{GOOGLE}calendar.readonly"}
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


async def test_asks_for_everything_until_something_uses_the_service(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    assert await _google(api, scene) == (ALL_OF_GOOGLE, False)

    await _workflow(scene, [GmailReadBlock().id])

    assert await _google(api, scene) == (READ, True)
    # Another service isn't narrowed by it.
    assert not (await _asked(api, scene))["stripe_link"]["needed"]


async def test_counts_only_the_work_that_is_the_teams(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    read, send, calendar = (
        GmailReadBlock().id,
        GmailSendBlock().id,
        GoogleCalendarReadEventsBlock().id,
    )
    await _workflow(scene, [read])
    # Neither another team's, nor one that is gone, nor a colleague's own.
    await _workflow(scene, [send], team_id=scene.other_squad)
    await _workflow(scene, [send], deleted=True)
    await _workflow(scene, [send], owner=scene.member)
    # Kept for the whole organization.
    await _workflow(scene, [calendar], team_id=None)

    assert await _google(api, scene) == (READ, True)
    # Every team may use the organization's own, whoever connects it.
    assert await _google(api, scene, scene.owner, team_id=None) == (
        READ | SEND | CALENDAR,
        True,
    )


async def test_counts_what_the_teams_experts_do(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _workflow(scene, [GmailReadBlock().id])
    entry = await _workflow(scene, [GmailSendBlock().id], archived=True)
    expert = await prisma.expert.create(
        data={
            "name": "Quinn",
            "role": "Bookkeeper",
            "identity": "You are Quinn.",
            "ownerType": OwnerType.TEAM,
            "visibility": ResourceVisibility.TEAM,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
            "Workflows": {"create": [{"libraryAgentId": entry}]},
        }
    )

    assert await _google(api, scene) == (READ | SEND, True)

    # Once they are fired, their work doesn't count.
    await prisma.expert.update(where={"id": expert.id}, data={"isArchived": True})
    assert await _google(api, scene) == (READ, True)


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
    await _workflow(scene, [StripeLinkMPPPayBlock().id])

    asked = await _asked(api, scene)

    assert asked["stripe_link"] == {
        "provider": "stripe_link",
        "scopes": ["payment_methods.agentic", "userinfo:read"],
        "needed": True,
    }
    assert "agent_mail" not in asked


async def _workflow(
    scene: Scene,
    block_ids: list[str],
    *,
    team_id: str | None = "",
    owner: Account | None = None,
    deleted: bool = False,
    archived: bool = False,
) -> str:
    """The entry of a workflow kept in Squad, or in *team_id*; the team's own unless
    it is *owner*'s."""
    place = scene.squad if team_id == "" else team_id
    user_id = owner.user_id if owner else None
    owner_type = OwnerType.USER if owner else OwnerType.TEAM if place else OwnerType.ORG
    graph = await prisma.agentgraph.create(
        data={
            "userId": user_id,
            "ownerType": owner_type,
            "name": "Weekly brief",
            "description": "",
            "organizationId": scene.org_id,
            "teamId": place,
            "Nodes": {"create": [{"agentBlockId": id} for id in block_ids]},
        }
    )
    entry = await prisma.libraryagent.create(
        data={
            "userId": user_id,
            "ownerType": owner_type,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "organizationId": scene.org_id,
            "teamId": place,
            "isDeleted": deleted,
            "isArchived": archived,
        }
    )
    return entry.id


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
) -> tuple[set[str], bool]:
    """What Google is asked for beside who signs in, and whether work there needs
    it."""
    google = (await _asked(api, scene, person, team_id))["google"]
    who = set(GoogleOAuthHandler.DEFAULT_SCOPES)
    assert who <= set(google["scopes"])
    return set(google["scopes"]) - who, google["needed"]
