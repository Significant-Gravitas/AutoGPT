"""A row written without an org lands in its owner's personal org and default
team, the tenancy the org bootstrap gives every older row: each writer of the
tables it tags, and of activity events, against Postgres.

Lives outside ``orgs/``, whose conftest stubs the ``server`` fixture; these
tests need only Postgres, so they connect Prisma themselves.
"""

import contextlib
import json
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from unittest.mock import AsyncMock, patch

import pytest
import pytest_asyncio
from prisma.enums import APIKeyPermission
from pydantic import BaseModel, SecretStr

from backend.api.features.builder.db import update_search
from backend.api.features.builder.model import SearchEntry
from backend.api.features.library import db as library_db
from backend.api.features.store import db as store_db
from backend.blocks.agent import AgentExecutorBlock
from backend.blocks.github.triggers import GithubPullRequestTriggerBlock
from backend.copilot import db as chat_db
from backend.copilot.onboarding_interview import (
    get_or_create_onboarding_interview_session,
)
from backend.data import execution as execution_db
from backend.data import graph as graph_db
from backend.data import human_review, org_migration, tenancy
from backend.data.activity_event import ActivityEventDraft, create_activity_event
from backend.data.auth.api_key import create_api_key
from backend.data.db import prisma
from backend.data.integrations import Webhook, create_webhook
from backend.data.model import APIKeyCredentials
from backend.data.tenancy import tenancy_for_new_row
from backend.data.user import set_user_credentials
from backend.integrations.providers import ProviderName
from backend.integrations.webhooks import _base as webhooks_base
from backend.integrations.webhooks import utils as webhooks_utils
from backend.integrations.webhooks.github import GithubWebhooksManager
from backend.util.exceptions import NotAuthorizedError, NotFoundError


class Tenancy(BaseModel):
    organization_id: str | None
    team_id: str | None


@pytest_asyncio.fixture(loop_scope="session")
async def user_id() -> AsyncIterator[str]:
    """A user with no personal org yet, so each writer has to make one."""
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    uid = f"new-row-{uuid.uuid4().hex[:12]}"
    await prisma.user.create(data={"id": uid, "email": f"{uid}@example.com"})
    try:
        yield uid
    finally:
        try:
            await prisma.integrationwebhook.delete_many(where={"userId": uid})
            await prisma.storelisting.delete_many(where={"owningUserId": uid})
            orgs = await prisma.organization.find_many(
                where={"OR": [{"bootstrapUserId": uid}, {"slug": f"team-{uid}"}]}
            )
            org_ids = [org.id for org in orgs]
            # A team's or an organization's workflows and entries are theirs,
            # not the user's, and hold on to the org's teams.
            await prisma.libraryagent.delete_many(
                where={"organizationId": {"in": org_ids}}
            )
            await prisma.agentgraph.delete_many(
                where={"organizationId": {"in": org_ids}}
            )
            await prisma.user.delete_many(where={"id": uid})
            await prisma.organization.delete_many(where={"id": {"in": org_ids}})
        finally:
            if connected_here and prisma.is_connected():
                await prisma.disconnect()


@pytest_asyncio.fixture(loop_scope="session")
async def reviewer_id(user_id: str) -> AsyncIterator[str]:
    """A second user to review with, so the creator's org can't stand in for it."""
    uid = f"reviewer-{uuid.uuid4().hex[:12]}"
    await prisma.user.create(data={"id": uid, "email": f"{uid}@example.com"})
    try:
        yield uid
    finally:
        await prisma.user.delete_many(where={"id": uid})
        await prisma.organization.delete_many(where={"bootstrapUserId": uid})


@pytest.mark.asyncio(loop_scope="session")
async def test_without_an_org_a_new_row_gets_the_owners_personal_org(user_id):
    first = await tenancy_for_new_row(user_id, None)
    again = await tenancy_for_new_row(user_id, None)

    assert first == again == await _personal_tenancy(user_id)
    assert await tenancy_for_new_row(user_id, "org-given", None) == ("org-given", None)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_given_without_its_org_is_dropped_with_a_warning(user_id):
    with patch.object(tenancy, "logger") as logger:
        written = await tenancy_for_new_row(user_id, None, "team-elsewhere")

    assert written == await _personal_tenancy(user_id)
    logger.warning.assert_called_once()


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "writer", ["graph", "library_folder", "api_key", "activity_event"]
)
async def test_without_a_personal_org_a_writer_raises_and_writes_nothing(
    user_id, writer
):
    """When the personal org can't be made, a writer given no org fails
    rather than write a row with none."""
    with patch.object(org_migration, "ensure_personal_org", new=AsyncMock()):
        with pytest.raises(RuntimeError, match="has no personal organization"):
            await tenancy_for_new_row(user_id, None)
        with pytest.raises(RuntimeError, match="has no personal organization"):
            await _WRITERS[writer](user_id)

    assert await _ROW_COUNTS[writer](user_id) == 0
    assert await prisma.orgmember.count(where={"userId": user_id}) == 0


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize(
    "writer",
    [
        "graph",
        "graph_execution",
        "chat_session",
        "plain_message_chat",
        "onboarding_interview",
        "library_agent",
        "library_folder",
        "webhook",
        "human_review",
    ],
)
async def test_a_writer_given_no_org_tags_the_row_with_the_personal_org(
    user_id, writer
):
    written = await _WRITERS[writer](user_id)

    assert written == Tenancy.model_validate(
        dict(zip(("organization_id", "team_id"), await _personal_tenancy(user_id)))
    )


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("writer", ["api_key", "builder_search", "activity_event"])
async def test_an_org_only_writer_given_no_org_tags_the_personal_org(user_id, writer):
    written = await _WRITERS[writer](user_id)

    assert written.organization_id == (await _personal_tenancy(user_id))[0]


@pytest.mark.asyncio(loop_scope="session")
async def test_an_auto_approval_record_takes_its_runs_org_and_team(user_id):
    org = await prisma.organization.create(
        data={"name": "Shared", "slug": f"shared-{uuid.uuid4().hex[:8]}"}
    )
    try:
        await prisma.orgmember.create(
            data={"orgId": org.id, "userId": user_id, "status": "ACTIVE"}
        )
        team_id = await _team(org.id, user_id)
        # A run starts only from a workflow in the library where it runs.
        graph = await _in_library(user_id, await _graph(user_id, org.id, team_id))
        run = await execution_db.create_graph_execution(
            graph_id=graph.id,
            graph_version=graph.version,
            starting_nodes_input=[],
            inputs={},
            user_id=user_id,
            organization_id=org.id,
            team_id=team_id,
        )
        node_id = str(uuid.uuid4())
        await human_review.create_auto_approval_record(
            user_id=user_id,
            node_id=node_id,
            payload={},
            graph_exec_id=run.id,
            graph_id=graph.id,
            graph_version=graph.version,
        )
        record = await prisma.pendinghumanreview.find_unique_or_raise(
            where={"nodeExecId": human_review.get_auto_approve_key(run.id, node_id)}
        )
        assert (record.organizationId, record.teamId) == (org.id, team_id)
    finally:
        await prisma.libraryagent.delete_many(where={"organizationId": org.id})
        await prisma.agentgraph.delete_many(where={"organizationId": org.id})
        await prisma.organization.delete_many(where={"id": org.id})


@pytest.mark.asyncio(loop_scope="session")
async def test_a_folder_made_in_a_parent_joins_the_parents_org_and_team(user_id):
    """A folder made inside another by a caller that names no org, as the web
    app's folder route does, goes where its parent is, so it shows under its
    parent in that org's folder tree."""
    team_org_id = await _team_org(user_id)
    team_id = await _team(team_org_id, user_id)
    parent = await library_db.create_folder(
        user_id, "Clients", organization_id=team_org_id, team_id=team_id
    )

    child = await library_db.create_folder(user_id, "Acme", parent_id=parent.id)

    row = await prisma.libraryfolder.find_unique_or_raise(where={"id": child.id})
    assert (row.organizationId, row.teamId) == (team_org_id, team_id)
    [root] = await library_db.get_folder_tree(
        user_id, organization_id=team_org_id, team_id_restriction=team_id
    )
    assert [folder.id for folder in root.children] == [child.id]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_folder_is_not_made_in_a_parent_in_another_org(user_id):
    team_org_id = await _team_org(user_id)
    parent = await library_db.create_folder(
        user_id, "Clients", organization_id=team_org_id
    )
    personal_org_id, _ = await tenancy_for_new_row(user_id, None)

    with pytest.raises(NotFoundError):
        await library_db.create_folder(
            user_id, "Acme", parent_id=parent.id, organization_id=personal_org_id
        )

    assert await prisma.libraryfolder.count(where={"userId": user_id}) == 1


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("left", ["team", "org"])
async def test_a_folder_is_not_made_in_a_parent_where_the_user_no_longer_works(
    user_id, left
):
    """Taking the parent's org and team is acting there: someone who has left
    the parent's team, or the whole org its home folder is in, can't add a
    folder to it without naming an org, as a request naming them couldn't."""
    team_org_id = await _team_org(user_id)
    team_id = await _team(team_org_id, user_id)
    parent = await library_db.create_folder(
        user_id,
        "Clients",
        organization_id=team_org_id,
        team_id=team_id if left == "team" else None,
    )
    if left == "team":
        await prisma.teammember.update_many(
            where={"teamId": team_id, "userId": user_id}, data={"status": "REMOVED"}
        )
    else:
        await prisma.orgmember.update_many(
            where={"orgId": team_org_id, "userId": user_id},
            data={"status": "REMOVED"},
        )

    with pytest.raises(NotAuthorizedError):
        await library_db.create_folder(user_id, "Acme", parent_id=parent.id)

    assert await prisma.libraryfolder.count(where={"userId": user_id}) == 1


@pytest.mark.asyncio(loop_scope="session")
async def test_a_store_submission_tags_its_listing_and_version(user_id):
    await prisma.profile.create(
        data={
            "userId": user_id,
            "username": user_id,
            "name": "Creator",
            "description": "Makes workflows",
            "links": [],
        }
    )
    graph = await _graph(user_id)
    personal_org_id, _ = await _personal_tenancy(user_id)

    submission = await store_db.create_store_submission(
        user_id=user_id,
        graph_id=graph.id,
        graph_version=graph.version,
        slug=f"briefing-{uuid.uuid4().hex[:8]}",
        name="Briefing",
        sub_heading="Summarises the week",
        description="Summarises the week",
    )

    version = await prisma.storelistingversion.find_unique_or_raise(
        where={"id": submission.listing_version_id}, include={"StoreListing": True}
    )
    assert version.StoreListing is not None
    assert (version.organizationId, version.StoreListing.owningOrgId) == (
        personal_org_id,
        personal_org_id,
    )


@pytest.mark.asyncio(loop_scope="session")
# A version whose org isn't its listing's and its workflow's (none, or the
# personal one beside a team org's listing) is one this database refuses
# (`enforce_store_listing_version_tenancy`), and the org bootstrap tagged the
# older ones to match, so only versions in their listing's org are tried.
@pytest.mark.parametrize(
    "listed_in, version_org",
    [
        ("personal", "listing"),
        ("team", "listing"),
    ],
)
async def test_an_approved_sub_workflow_is_listed_in_its_workflows_org(
    user_id, reviewer_id, listed_in, version_org
):
    """The sub-workflow of an approved submission is listed in the org of the
    submission's listing: the team org it was made in, or the creator's
    personal org. A version written before versions carried an org, which has
    none or the personal org the org bootstrap gave it, doesn't change that.
    Never the reviewer's."""
    await _creator_profile(user_id)
    team_org_id = await _team_org(user_id) if listed_in == "team" else None
    sub = await _graph(user_id, team_org_id)
    parent = await _workflow_using(user_id, sub, team_org_id)
    if team_org_id:
        await _as_their_own(user_id, sub, parent)
    submission = await _submit(user_id, parent, team_org_id)
    personal_org_id, _ = await tenancy_for_new_row(user_id, None)
    if version_org != "listing":
        await prisma.storelistingversion.update(
            where={"id": submission.listing_version_id},
            data={
                "organizationId": personal_org_id if version_org == "personal" else None
            },
        )

    await _approve(submission, reviewer_id)

    expected = team_org_id or personal_org_id
    sub_listing = await prisma.storelisting.find_first_or_raise(
        where={"agentGraphId": sub.id}, include={"Versions": True}
    )
    assert sub_listing.owningOrgId == expected
    assert [v.organizationId for v in sub_listing.Versions or []] == [expected]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_sub_workflows_new_version_joins_its_listings_org(user_id, reviewer_id):
    """A sub-workflow listed from a team org keeps its later versions there,
    when another workflow brings a new one."""
    await _creator_profile(user_id)
    team_org_id = await _team_org(user_id)
    sub = await _graph(user_id, team_org_id)
    parent = await _workflow_using(user_id, sub, team_org_id)
    await _as_their_own(user_id, sub, parent)
    await _approve(await _submit(user_id, parent, team_org_id), reviewer_id)
    sub_v2 = await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(
                id=sub.id, version=2, name="Briefing", description="Summarises it"
            ),
            user_id,
        ),
        user_id,
        organization_id=team_org_id,
    )

    # The workflow that brings the new version is the user's own in the team
    # org too: one in their personal org can't list a sub-workflow it can't
    # reach there ("Agent composition contains a missing or inaccessible
    # subgraph").
    parent_v2 = await _workflow_using(user_id, sub_v2, team_org_id)
    await _as_their_own(user_id, parent_v2)
    await _approve(await _submit(user_id, parent_v2, team_org_id), reviewer_id)

    sub_listing = await prisma.storelisting.find_first_or_raise(
        where={"agentGraphId": sub.id}, include={"Versions": True}
    )
    assert sorted(
        (v.agentGraphVersion, v.organizationId) for v in sub_listing.Versions or []
    ) == [(1, team_org_id), (2, team_org_id)]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_new_workflow_and_its_library_entry_get_one_org(user_id):
    """The personal org is looked up once for both, so they can't land in two
    orgs when it changes in between, as when the account is converted."""
    personal = await tenancy_for_new_row(user_id, None)
    lookups = AsyncMock(side_effect=[personal, (await _team_org(user_id), None)])

    with (
        _no_library_background_work(),
        patch.object(tenancy, "personal_org_tenancy", lookups),
    ):
        graph, entry = await library_db.create_graph_in_library(
            graph_db.Graph(name="Briefing", description="Summarises the week"),
            user_id,
        )

    row = await prisma.libraryagent.find_unique_or_raise(where={"id": entry.id})
    assert (graph.organization_id, row.organizationId) == (personal[0], personal[0])


@pytest.mark.asyncio(loop_scope="session")
async def test_a_fork_or_copy_returns_the_org_it_was_written_to(user_id):
    graph = await _graph(user_id)
    team_org_id = await _team_org(user_id)
    team_id = await _team(team_org_id, user_id)
    # A copy is made from a workflow in the org it goes to.
    source = await _graph(user_id, team_org_id)

    fork = await graph_db.fork_graph(graph.id, graph.version, user_id)
    copy = await graph_db.copy_graph(
        source.id,
        source.version,
        user_id,
        organization_id=team_org_id,
        target_team_id=team_id,
    )

    assert (fork.organization_id, fork.team_id) == await _personal_tenancy(user_id)
    assert (copy.organization_id, copy.team_id) == (team_org_id, team_id)
    for made in (fork, copy):
        row = await prisma.agentgraph.find_unique_or_raise(
            where={"graphVersionId": {"id": made.id, "version": made.version}}
        )
        assert (row.organizationId, row.teamId) == (made.organization_id, made.team_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_copy_into_a_team_needs_the_teams_org():
    with pytest.raises(ValueError, match="needs the team's organization"):
        await graph_db.copy_graph("graph-1", 1, "user-1", target_team_id="team-1")


@pytest.mark.asyncio(loop_scope="session")
async def test_a_library_entry_restored_without_an_org_keeps_its_org(user_id):
    """Re-adding a workflow from a caller that names no org, such as a key from
    before organizations, restores its entry where it was, team and all."""
    team_org_id = await _team_org(user_id)
    team_id = await _team(team_org_id, user_id)
    graph = await _graph(user_id, team_org_id, team_id)

    with _no_library_background_work():
        [entry] = await library_db.create_library_agent(
            graph, user_id, organization_id=team_org_id, team_id=team_id
        )
        await prisma.libraryagent.update(
            where={"id": entry.id}, data={"isDeleted": True}
        )
        await library_db.create_library_agent(graph, user_id)

    row = await prisma.libraryagent.find_unique_or_raise(where={"id": entry.id})
    assert (row.isDeleted, row.organizationId, row.teamId) == (
        False,
        team_org_id,
        team_id,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_version_saved_without_an_org_stays_in_the_workflows_org(user_id):
    """An edit from a chat in the web app names no org: the new version stays
    in the team org the workflow is in, which still sees it, and so does its
    library entry."""
    team_org_id = await _team_org(user_id)
    team_id = await _team(team_org_id, user_id)
    with _no_library_background_work():
        graph, entry = await library_db.create_graph_in_library(
            graph_db.Graph(name="Briefing", description="Summarises the week"),
            user_id,
            organization_id=team_org_id,
            team_id=team_id,
        )

        edited, _ = await library_db.update_graph_in_library(
            graph_db.Graph(
                id=graph.id, name="Briefing", description="Summarises the month"
            ),
            user_id,
        )

    row = await prisma.libraryagent.find_unique_or_raise(where={"id": entry.id})
    assert (edited.version, edited.organization_id, edited.team_id) == (
        2,
        team_org_id,
        team_id,
    )
    assert (row.agentGraphVersion, row.organizationId, row.teamId) == (
        2,
        team_org_id,
        team_id,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_version_of_a_workflow_from_before_orgs_goes_to_the_personal_org(
    user_id,
):
    """A workflow made before orgs has no org on any version, so an edit that
    names none, as a chat in the web app does, has none to stay in: the new
    version and its library entry go to the owner's personal org and default
    team."""
    with _no_library_background_work():
        graph, entry = await library_db.create_graph_in_library(
            graph_db.Graph(name="Briefing", description="Summarises the week"),
            user_id,
        )
        await prisma.agentgraph.update_many(
            where={"id": graph.id}, data={"organizationId": None, "teamId": None}
        )
        await prisma.libraryagent.update_many(
            where={"id": entry.id}, data={"organizationId": None, "teamId": None}
        )

        edited, _ = await library_db.update_graph_in_library(
            graph_db.Graph(
                id=graph.id, name="Briefing", description="Summarises the month"
            ),
            user_id,
        )

    personal_org_id, default_team_id = await _personal_tenancy(user_id)
    row = await prisma.libraryagent.find_unique_or_raise(where={"id": entry.id})
    assert (edited.version, edited.organization_id, edited.team_id) == (
        2,
        personal_org_id,
        default_team_id,
    )
    assert (row.agentGraphVersion, row.organizationId, row.teamId) == (
        2,
        personal_org_id,
        default_team_id,
    )


@pytest.mark.asyncio(loop_scope="session")
@pytest.mark.parametrize("left", ["team", "org"])
async def test_a_version_saved_after_leaving_the_team_is_the_users_own_copy(
    user_id, left
):
    """Saved without an org by someone who has left the workflow's team, or
    its whole org: new work in a team is the team's, so the team keeps its
    workflow and its library entry, and the edit is saved as the user's own
    copy in their personal org, which their library there lists."""
    team_org_id = await _team_org(user_id)
    team_id = await _team(team_org_id, user_id)
    with _no_library_background_work():
        graph, entry = await library_db.create_graph_in_library(
            graph_db.Graph(name="Briefing", description="Summarises the week"),
            user_id,
            organization_id=team_org_id,
            team_id=team_id,
        )
        await prisma.teammember.update_many(
            where={"teamId": team_id, "userId": user_id}, data={"status": "REMOVED"}
        )
        if left == "org":
            await prisma.orgmember.update_many(
                where={"orgId": team_org_id, "userId": user_id},
                data={"status": "REMOVED"},
            )

        edited, copied = await library_db.update_graph_in_library(
            graph_db.Graph(
                id=graph.id, name="Briefing", description="Summarises the month"
            ),
            user_id,
        )

    personal_org_id, default_team_id = await _personal_tenancy(user_id)
    row = await prisma.libraryagent.find_unique_or_raise(where={"id": entry.id})
    listed = await library_db.list_library_agents(
        user_id,
        organization_id=personal_org_id,
        team_id_restriction=default_team_id,
        include_root_only=True,
    )
    assert edited.id != graph.id
    assert (edited.organization_id, edited.team_id) == (
        personal_org_id,
        default_team_id,
    )
    assert (row.agentGraphId, row.agentGraphVersion) == (graph.id, graph.version)
    assert (row.organizationId, row.teamId) == (team_org_id, team_id)
    assert (copied.organization_id, copied.team_id, copied.folder_id) == (
        personal_org_id,
        default_team_id,
        None,
    )
    assert [agent.id for agent in listed.agents] == [copied.id]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_stale_save_leaves_an_entry_a_newer_save_has_moved_on(user_id):
    """Two saves of one workflow can overlap, and the older one's move of the
    entry can come last, when the entry already runs the newer version. It
    then changes nothing: the entry keeps the newer version's org and team."""
    team_org_id = await _team_org(user_id)
    team_id = await _team(team_org_id, user_id)
    with _no_library_background_work():
        graph, entry = await library_db.create_graph_in_library(
            graph_db.Graph(name="Briefing", description="Summarises the week"),
            user_id,
            organization_id=team_org_id,
            team_id=team_id,
        )
        newer, current = await library_db.update_graph_in_library(
            graph_db.Graph(
                id=graph.id, name="Briefing", description="Summarises the month"
            ),
            user_id,
        )
    personal_org_id, default_team_id = await org_migration.personal_org_tenancy(user_id)
    stale = graph.model_copy(
        update={"organization_id": personal_org_id, "team_id": default_team_id}
    )

    kept = await library_db._move_entry_to_version_tenancy(current, stale)

    row = await prisma.libraryagent.find_unique_or_raise(where={"id": entry.id})
    assert (row.agentGraphVersion, row.organizationId, row.teamId) == (
        newer.version,
        team_org_id,
        team_id,
    )
    assert (kept.organization_id, kept.team_id) == (team_org_id, team_id)


@pytest.fixture
def github_trigger(monkeypatch) -> tuple[APIKeyCredentials, dict]:
    """GitHub credentials, and the config of a pull-request trigger on
    owner/repo using them, with a platform URL for its webhook."""
    for config in (webhooks_base.app_config, webhooks_utils.app_config):
        monkeypatch.setattr(config, "platform_base_url", "https://platform.example")
    credentials = APIKeyCredentials(
        provider="github", api_key=SecretStr("not-a-key"), title="GitHub"
    )
    return credentials, {
        "repo": "owner/repo",
        "events": {"opened": True},
        "credentials": {
            "id": credentials.id,
            "provider": "github",
            "type": "api_key",
            "title": "GitHub",
        },
    }


@pytest.mark.asyncio(loop_scope="session")
async def test_a_webhook_set_up_again_without_an_org_is_reused(user_id, github_trigger):
    """A trigger of a workflow with no org sets its webhook up with none: the
    webhook is found again in the personal org it was stored in, not
    registered with the provider a second time."""
    credentials, trigger_config = github_trigger
    await _stored(user_id, credentials)
    register = AsyncMock(return_value=("provider-hook-1", {}))

    with patch.object(GithubWebhooksManager, "_register_webhook", register):
        first, _ = await webhooks_utils.setup_webhook_for_block(
            user_id,
            GithubPullRequestTriggerBlock(),
            trigger_config,
            credentials=credentials,
        )
        again, _ = await webhooks_utils.setup_webhook_for_block(
            user_id,
            GithubPullRequestTriggerBlock(),
            trigger_config,
            credentials=credentials,
        )

    assert first is not None and again is not None
    assert again.id == first.id
    register.assert_awaited_once()
    assert (again.organization_id, again.team_id) == await _personal_tenancy(user_id)


@pytest.mark.asyncio(loop_scope="session")
async def test_an_untagged_webhook_is_found_beside_another_orgs(
    user_id, github_trigger
):
    """A webhook stored before tagging, and not tagged yet, is found again when
    its trigger is set up without an org, and moved to the personal org, even
    beside the user's webhook for the same repo in another org: the provider
    gets no second registration."""
    credentials, trigger_config = github_trigger
    await _stored(user_id, credentials)
    await _github_webhook(user_id, credentials.id, await _team_org(user_id))
    untagged = await _github_webhook(user_id, credentials.id, None)
    await prisma.integrationwebhook.update_many(
        where={"id": untagged.id}, data={"organizationId": None, "teamId": None}
    )
    register = AsyncMock(return_value=("provider-hook-2", {}))

    with patch.object(GithubWebhooksManager, "_register_webhook", register):
        found, _ = await webhooks_utils.setup_webhook_for_block(
            user_id,
            GithubPullRequestTriggerBlock(),
            trigger_config,
            credentials=credentials,
        )

    assert found is not None and found.id == untagged.id
    register.assert_not_awaited()
    assert (found.organization_id, found.team_id) == await _personal_tenancy(user_id)


async def _stored(user_id: str, credentials: APIKeyCredentials) -> None:
    """*credentials* in the user's own store in their personal org, where a
    trigger set up without an org reads them."""
    personal_org_id, _ = await tenancy_for_new_row(user_id, None)
    await set_user_credentials(user_id, [credentials], personal_org_id)


async def _github_webhook(
    user_id: str, credentials_id: str, organization_id: str | None
) -> Webhook:
    """A webhook for the pull requests of owner/repo, as `github_trigger`'s
    trigger registers it."""
    return await create_webhook(
        Webhook(
            id=str(uuid.uuid4()),
            user_id=user_id,
            provider=ProviderName.GITHUB,
            credentials_id=credentials_id,
            webhook_type="repo",
            resource="owner/repo",
            events=["pull_request.opened"],
            secret="not-a-secret",
            provider_webhook_id="provider-hook-1",
            organization_id=organization_id,
        )
    )


async def _personal_tenancy(user_id: str) -> tuple[str, str]:
    member = await prisma.orgmember.find_first_or_raise(
        where={"userId": user_id, "isOwner": True, "Org": {"is": {"isPersonal": True}}}
    )
    team = await prisma.team.find_first_or_raise(
        where={"orgId": member.orgId, "isDefault": True}
    )
    return member.orgId, team.id


async def _graph(
    user_id: str, organization_id: str | None = None, team_id: str | None = None
) -> graph_db.GraphModel:
    return await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(name="Briefing", description="Summarises the week"),
            user_id,
        ),
        user_id,
        organization_id=organization_id,
        team_id=team_id,
    )


async def _in_library(user_id: str, graph: graph_db.GraphModel) -> graph_db.GraphModel:
    """*graph*, in the library where it was saved, as a save puts it there: a
    run starts only from a workflow in the library where it runs."""
    with _no_library_background_work():
        await library_db.create_library_agent(
            graph,
            user_id,
            organization_id=graph.organization_id,
            team_id=graph.team_id,
        )
    return graph


async def _as_their_own(user_id: str, *graphs: graph_db.GraphModel) -> None:
    """Make workflows saved in a team org's home *user_id*'s own, as those
    saved before a team or organization owned new work there are: the only
    ones of a team org a person lists in the marketplace."""
    for graph in graphs:
        await prisma.agentgraph.update_many(
            where={"id": graph.id}, data={"userId": user_id, "ownerType": "USER"}
        )


async def _creator_profile(user_id: str) -> None:
    await prisma.profile.create(
        data={
            "userId": user_id,
            "username": user_id,
            "name": "Creator",
            "description": "Makes workflows",
            "links": [],
        }
    )


async def _team_org(user_id: str) -> str:
    """A team org *user_id* owns besides their personal one."""
    org = await prisma.organization.create(
        data={"name": "Creator's team", "slug": f"team-{user_id}"}
    )
    await prisma.orgmember.create(
        data={
            "orgId": org.id,
            "userId": user_id,
            "status": "ACTIVE",
            "isOwner": True,
            "isAdmin": True,
        }
    )
    return org.id


async def _team(org_id: str, user_id: str) -> str:
    """A team in *org_id* that *user_id* is on."""
    team = await prisma.team.create(data={"orgId": org_id, "name": "Research"})
    await prisma.teammember.create(
        data={"teamId": team.id, "userId": user_id, "status": "ACTIVE"}
    )
    return team.id


async def _workflow_using(
    user_id: str, sub: graph_db.GraphModel, organization_id: str | None
) -> graph_db.GraphModel:
    """A workflow whose one node runs *sub*.

    Its block's row is stored first, as server start-up stores every block's,
    so the node can refer to it when this file runs on its own.
    """
    block = AgentExecutorBlock()
    await prisma.agentblock.upsert(
        where={"id": block.id},
        data={
            "create": {
                "id": block.id,
                "name": block.name,
                "inputSchema": json.dumps(block.input_schema.jsonschema()),
                "outputSchema": json.dumps(block.output_schema.jsonschema()),
            },
            "update": {},
        },
    )
    return await graph_db.create_graph(
        graph_db.make_graph_model(
            graph_db.Graph(
                name="Briefing with a helper",
                description="Summarises the week",
                nodes=[
                    graph_db.Node(
                        block_id=block.id,
                        input_default={
                            "user_id": user_id,
                            "graph_id": sub.id,
                            "graph_version": sub.version,
                            "inputs": {},
                            "input_schema": {},
                            "output_schema": {},
                        },
                    )
                ],
            ),
            user_id,
        ),
        user_id,
        organization_id=organization_id,
    )


async def _submit(
    user_id: str, graph: graph_db.GraphModel, organization_id: str | None
):
    return await store_db.create_store_submission(
        user_id=user_id,
        graph_id=graph.id,
        graph_version=graph.version,
        slug=f"briefing-{uuid.uuid4().hex[:8]}",
        name="Briefing",
        sub_heading="Summarises the week",
        description="Summarises the week",
        organization_id=organization_id,
    )


async def _approve(submission, reviewer_id: str) -> None:
    await store_db.review_store_submission(
        submission.listing_version_id,
        is_approved=True,
        external_comments="",
        internal_comments="",
        reviewer_id=reviewer_id,
        notify_creator=False,
    )


async def _write_graph(user_id: str) -> Tenancy:
    graph = await _graph(user_id)
    row = await prisma.agentgraph.find_unique_or_raise(
        where={"graphVersionId": {"id": graph.id, "version": graph.version}}
    )
    return Tenancy(organization_id=row.organizationId, team_id=row.teamId)


async def _write_graph_execution(user_id: str) -> Tenancy:
    graph = await _in_library(user_id, await _graph(user_id))
    run = await execution_db.create_graph_execution(
        graph_id=graph.id,
        graph_version=graph.version,
        starting_nodes_input=[],
        inputs={},
        user_id=user_id,
    )
    return Tenancy(organization_id=run.organization_id, team_id=run.team_id)


async def _write_chat_session(user_id: str) -> Tenancy:
    session_id = str(uuid.uuid4())
    await chat_db.create_chat_session(session_id, user_id)
    return await _chat_tenancy(session_id)


async def _write_plain_message_chat(user_id: str) -> Tenancy:
    session_id = await chat_db.append_plain_session_message(
        user_id, "Your weekly briefing is ready.", str(uuid.uuid4())
    )
    assert session_id is not None
    return await _chat_tenancy(session_id)


async def _write_onboarding_interview(user_id: str) -> Tenancy:
    session = await get_or_create_onboarding_interview_session(user_id)
    return await _chat_tenancy(session.session_id)


async def _chat_tenancy(session_id: str) -> Tenancy:
    row = await prisma.chatsession.find_unique_or_raise(where={"id": session_id})
    return Tenancy(organization_id=row.organizationId, team_id=row.teamId)


async def _write_library_agent(user_id: str) -> Tenancy:
    graph = await _graph(user_id)
    with _no_library_background_work():
        [entry] = await library_db.create_library_agent(graph, user_id)
    row = await prisma.libraryagent.find_unique_or_raise(where={"id": entry.id})
    return Tenancy(organization_id=row.organizationId, team_id=row.teamId)


@contextlib.contextmanager
def _no_library_background_work() -> Iterator[None]:
    """Stub the image and embedding tasks a library entry starts, which would
    outlive the test."""
    with (
        patch.object(library_db, "add_generated_agent_image", new=AsyncMock()),
        patch.object(library_db, "schedule_library_agent_embedding"),
    ):
        yield


async def _write_library_folder(user_id: str) -> Tenancy:
    folder = await library_db.create_folder(user_id, "Reports")
    row = await prisma.libraryfolder.find_unique_or_raise(where={"id": folder.id})
    return Tenancy(organization_id=row.organizationId, team_id=row.teamId)


async def _write_webhook(user_id: str) -> Tenancy:
    webhook = await create_webhook(
        Webhook(
            id=str(uuid.uuid4()),
            user_id=user_id,
            provider=ProviderName.GITHUB,
            credentials_id="",
            webhook_type="repo",
            resource="owner/repo",
            events=["push"],
            secret="not-a-secret",
            provider_webhook_id="",
        )
    )
    return Tenancy(organization_id=webhook.organization_id, team_id=webhook.team_id)


async def _write_human_review(user_id: str) -> Tenancy:
    graph = await _in_library(user_id, await _graph(user_id))
    run = await execution_db.create_graph_execution(
        graph_id=graph.id,
        graph_version=graph.version,
        starting_nodes_input=[],
        inputs={},
        user_id=user_id,
    )
    node_exec_id = str(uuid.uuid4())
    await human_review.get_or_create_human_review(
        user_id=user_id,
        node_exec_id=node_exec_id,
        input_data={},
        message="Send it?",
        editable=False,
        graph_exec_id=run.id,
        graph_id=graph.id,
        graph_version=graph.version,
        alert=False,
    )
    return await _review_tenancy(node_exec_id)


async def _review_tenancy(node_exec_id: str) -> Tenancy:
    row = await prisma.pendinghumanreview.find_unique_or_raise(
        where={"nodeExecId": node_exec_id}
    )
    return Tenancy(organization_id=row.organizationId, team_id=row.teamId)


async def _write_api_key(user_id: str) -> Tenancy:
    key, _ = await create_api_key(
        "Reports", user_id, permissions=[APIKeyPermission.READ_GRAPH]
    )
    row = await prisma.apikey.find_unique_or_raise(where={"id": key.id})
    return Tenancy(organization_id=row.organizationId, team_id=row.teamId)


async def _write_builder_search(user_id: str) -> Tenancy:
    search_id = await update_search(user_id, SearchEntry(search_query="weekly"))
    row = await prisma.buildersearchhistory.find_unique_or_raise(
        where={"id": search_id}
    )
    return Tenancy(organization_id=row.organizationId, team_id=None)


async def _write_activity_event(user_id: str) -> Tenancy:
    event = await create_activity_event(
        user_id,
        ActivityEventDraft(
            category="INTEGRATION",
            event_type="integration.action",
            title="Airtable Create Table",
            provider="airtable",
        ),
    )
    row = await prisma.activityevent.find_unique_or_raise(where={"id": event.id})
    return Tenancy(organization_id=row.organizationId, team_id=None)


_WRITERS: dict[str, Callable[[str], Awaitable[Tenancy]]] = {
    "graph": _write_graph,
    "graph_execution": _write_graph_execution,
    "chat_session": _write_chat_session,
    "plain_message_chat": _write_plain_message_chat,
    "onboarding_interview": _write_onboarding_interview,
    "library_agent": _write_library_agent,
    "library_folder": _write_library_folder,
    "webhook": _write_webhook,
    "human_review": _write_human_review,
    "api_key": _write_api_key,
    "builder_search": _write_builder_search,
    "activity_event": _write_activity_event,
}

_ROW_COUNTS: dict[str, Callable[[str], Awaitable[int]]] = {
    "graph": lambda uid: prisma.agentgraph.count(where={"userId": uid}),
    "library_folder": lambda uid: prisma.libraryfolder.count(where={"userId": uid}),
    "api_key": lambda uid: prisma.apikey.count(where={"userId": uid}),
    "activity_event": lambda uid: prisma.activityevent.count(where={"userId": uid}),
}
