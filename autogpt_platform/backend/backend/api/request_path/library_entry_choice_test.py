"""Which library entry answers for a workflow that has several in one team: the
person's own, else the one the team keeps, else a teammate's. End to end through
the real app and Postgres, with a marketplace workflow two members and the team
itself have added."""

import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OwnerType, SubmissionStatus
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.api.features.library import db as library_db
from backend.api.request_path.conftest import Account, Accounts
from backend.blocks.io import AgentInputBlock
from backend.copilot import tools
from backend.copilot.model import create_chat_session
from backend.copilot.tools import run_agent
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.data.org_credit import OrgCreditModel
from backend.data.profile import ensure_profile
from backend.executor import utils as execution_utils
from backend.util.json import loads

pytestmark = pytest.mark.asyncio(loop_scope="session")

Whose = Literal["ann", "ben", "team"]


class Scene(BaseModel):
    """A team of two, and a marketplace workflow."""

    ann: Account
    ben: Account
    org_id: str
    team_id: str
    graph_id: str
    slug: str

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.team_id)


@pytest_asyncio.fixture(loop_scope="session")
async def scene(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch, no_schedules: None
) -> AsyncIterator[Scene]:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    ann, ben, publisher = [await accounts.personal() for _ in range(3)]
    org_id, general = await accounts.team_org(ann)
    await accounts.join(ben, org_id, general)
    await ensure_profile(publisher.user_id, f"{publisher.user_id}@example.com")
    graph_id, slug = await _published(publisher)
    try:
        yield Scene(
            ann=ann,
            ben=ben,
            org_id=org_id,
            team_id=general,
            graph_id=graph_id,
            slug=slug,
        )
    finally:
        await prisma.agentgraphexecution.delete_many(where={"organizationId": org_id})
        await prisma.chatsession.delete_many(where={"organizationId": org_id})
        await prisma.libraryagent.delete_many(where={"agentGraphId": graph_id})
        await prisma.storelisting.delete_many(where={"owningUserId": publisher.user_id})


@pytest.mark.parametrize(
    ("added", "bens"),
    [
        (["ann", "team", "ben"], "ben"),
        (["ben", "team", "ann"], "ben"),
        (["ann", "team"], "team"),
        (["team", "ann"], "team"),
        # To look at it, and to make a copy.
        (["ann"], "ann"),
    ],
)
async def test_the_nearest_entry_answers_for_the_workflow(
    api: httpx.AsyncClient, scene: Scene, added: list[Whose], bens: Whose
) -> None:
    entries = {whose: await _add(scene, whose) for whose in added}

    found = await api.get(
        f"/api/library/agents/by-graph/{scene.graph_id}",
        headers=scene.headers(scene.ben),
    )

    assert found.status_code == 200, found.text
    assert found.json()["id"] == entries[bens]


async def test_the_builder_changes_the_settings_of_the_nearest_entry(
    api: httpx.AsyncClient, accounts: Accounts, scene: Scene
) -> None:
    """The team's workflow, which Ann has an entry of her own for."""
    made = await accounts.workflow(scene.ann, scene.org_id, scene.team_id)
    teams = await prisma.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": made.graph_id,
            "agentGraphVersion": 1,
            "organizationId": scene.org_id,
            "teamId": scene.team_id,
        }
    )

    async def changed_by(person: Account) -> set[str]:
        answer = await api.patch(
            f"/api/graphs/{made.graph_id}/settings",
            json={"human_in_the_loop_safe_mode": False},
            headers=scene.headers(person),
        )
        assert answer.status_code == 200, answer.text
        rows = await prisma.libraryagent.find_many(
            where={"agentGraphId": made.graph_id}
        )
        return {
            row.id
            for row in rows
            if isinstance(row.settings, dict)
            and row.settings.get("human_in_the_loop_safe_mode") is False
        }

    assert await changed_by(scene.ben) == {teams.id}
    assert await changed_by(scene.ann) == {teams.id, made.library_agent_id}


async def test_a_workflow_a_teammate_added_too_runs_from_the_persons_own_entry(
    scene: Scene, mocker: MockerFixture
) -> None:
    """Asked for in a chat, by its listing. The first run adds it."""
    mocker.patch.object(OrgCreditModel, "get_credits", AsyncMock(return_value=1000))
    mocker.patch.object(run_agent, "_safe_link_to_chat_share", AsyncMock())
    mocker.patch.object(
        execution_utils,
        "get_async_execution_queue",
        AsyncMock(return_value=MagicMock(publish_message=AsyncMock())),
    )
    await _add(scene, "ann")
    chat = await create_chat_session(
        scene.ben.user_id,
        dry_run=False,
        organization_id=scene.org_id,
        team_id=scene.team_id,
    )

    async def run() -> dict[str, Any]:
        answered = await tools.execute_tool(
            "run_capability",
            {
                "id": "tool:run_agent",
                "input": {"username_agent_slug": scene.slug, "use_defaults": True},
            },
            scene.ben.user_id,
            chat,
            "call",
            disabled_groups=(),
            disabled_tools=(),
        )
        return loads(str(answered.output))

    for _ in range(2):
        answer = await run()
        assert answer["type"] == "execution_started", answer
    assert (
        await prisma.libraryagent.count(
            where={"agentGraphId": scene.graph_id, "userId": scene.ben.user_id}
        )
        == 1
    )


async def test_a_run_is_named_and_linked_by_the_nearest_entry(scene: Scene) -> None:
    """Ann keeps a newer version, under a name of her own."""
    await _add(scene, "ann", version=2)
    teams = await _add(scene, "team")
    place = (scene.org_id, scene.team_id)

    async def named() -> tuple[str | None, list[str]]:
        person = scene.ben.user_id
        refs = await library_db.get_library_agent_refs_by_graph_ids(
            person, [scene.graph_id], *place
        )
        linked = await library_db.get_library_agent_id_by_graph_id(
            person, scene.graph_id, *place
        )
        return linked, [ref.id for ref in refs]

    assert await named() == (teams, [teams])
    own = await _add(scene, "ben")
    assert await named() == (own, [own])


async def test_in_the_personal_space_each_version_has_its_entry(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    ben = scene.ben
    entries = {
        version: await _entry(scene, ben, ben.org_id, ben.team_id, version)
        for version in (1, 2)
    }
    # Nothing in the team counts here.
    await _add(scene, "ben")

    for version, entry in entries.items():
        found = await api.get(
            f"/api/library/agents/by-graph/{scene.graph_id}",
            params={"version": version},
            headers=ben.headers(),
        )
        assert found.json()["id"] == entry, found.text


async def _add(scene: Scene, whose: Whose, version: int = 1) -> str:
    person = {"ann": scene.ann, "ben": scene.ben, "team": None}[whose]
    return await _entry(scene, person, scene.org_id, scene.team_id, version)


async def _entry(
    scene: Scene, person: Account | None, org_id: str, team_id: str, version: int
) -> str:
    owner = {"userId": person.user_id} if person else {"ownerType": OwnerType.TEAM}
    entry = await prisma.libraryagent.create(
        data={
            **owner,
            "agentGraphId": scene.graph_id,
            "agentGraphVersion": version,
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    return entry.id


async def _published(publisher: Account) -> tuple[str, str]:
    """A workflow with two versions in the marketplace: its id, and its address
    there."""
    graph_id = str(uuid.uuid4())
    for version in (1, 2):
        await graph_db.create_graph(
            graph_db.make_graph_model(
                graph_db.Graph(
                    id=graph_id,
                    version=version,
                    name="Weekly brief",
                    description="",
                    nodes=[
                        graph_db.Node(
                            block_id=AgentInputBlock().id,
                            input_default={"name": "brief", "value": "This week"},
                        )
                    ],
                ),
                publisher.user_id,
            ),
            publisher.user_id,
            organization_id=publisher.org_id,
            team_id=publisher.team_id,
        )
    listing = await prisma.storelisting.create(
        data={
            "slug": f"brief-{uuid.uuid4().hex[:8]}",
            "agentGraphId": graph_id,
            "owningUserId": publisher.user_id,
            "owningOrgId": publisher.org_id,
            "hasApprovedVersion": True,
        }
    )
    for version in (2, 1):
        listed = await prisma.storelistingversion.create(
            data={
                "storeListingId": listing.id,
                "version": version,
                "agentGraphId": graph_id,
                "agentGraphVersion": version,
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
    await prisma.storelisting.update(
        where={"id": listing.id}, data={"activeVersionId": listed.id}
    )
    profile = await prisma.profile.find_first_or_raise(
        where={"userId": publisher.user_id}
    )
    return graph_id, f"{profile.username}/{listing.slug}"
