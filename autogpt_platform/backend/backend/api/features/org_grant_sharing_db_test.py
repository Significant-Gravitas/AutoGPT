"""Who may share a workflow with another team, end to end, against the real
schema.

A workflow a team owns can be shared, its shares seen and stopped, by that
team's admins, who may already delete it. A person's workflow stays its
owner's to share. The organization's owner and admins see and stop any
workflow's shares, but share one that lives in a team only once they've
joined that team, in a role there that sees its workflows, so the team sees
who shares its work; in the organization's home they share as before. The
list of a workflow's shares says whether the caller may share it, and names
the workflow's own team when joining it would let them. Every
request goes through the grant routes with the context their own dependency,
`get_request_context`, gives it, naming the team the person works in. Roles
are read as they are when the grant code runs, so an admin removed from the
team, or from its admins, is refused on their next attempt. Only an admin
who loses their standing after the route's own check is met below the
route, which is the only place that can happen.

Outside `orgs/`, whose conftest replaces the live checks and the database.
"""

import uuid
from collections.abc import Awaitable, Callable
from unittest.mock import patch

import fastapi
import prisma.models
import pytest
import pytest_asyncio
from autogpt_libs.auth.dependencies import get_request_context
from autogpt_libs.auth.models import RequestContext
from fastapi import HTTPException
from prisma.enums import OwnerType
from pydantic import BaseModel

from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs import grant_db, grant_routes, member_removal, team_db
from backend.api.features.orgs.grant_model import (
    CannotShareReason,
    CreateGrantRequest,
    GrantResponse,
    TeamToJoin,
)
from backend.data import ownership
from backend.data.graph import Graph, create_graph
from backend.data.user import get_or_create_user
from backend.util.exceptions import NotAuthorizedError
from backend.util.test import SpinTestServer

TEAM_ADMINS = (
    "an admin of the team this workflow belongs to, or an organization owner or "
    "admin,"
)
# Sharing a team's workflow, unlike seeing or stopping its shares, takes an
# owner or admin into the team.
TEAM_ADMINS_TO_SHARE = (
    "an admin of the team this workflow belongs to, or an organization owner or "
    "admin in that team,"
)
ITS_OWNER = "the workflow's owner, or an organization owner or admin,"
ORG_ADMINS = "an organization owner or admin"
JOIN_THE_TEAM = "Join this workflow's team to share it."
TEAM_ROLE_CANNOT_SHARE = (
    "Your role in this workflow's team doesn't cover its workflows, so you "
    "can't share it."
)
TEAM_DELETED_CANNOT_SHARE = "This workflow's team was deleted, so it can't be shared."
JOIN = CannotShareReason.JOIN_TEAM


class Org(BaseModel):
    """A team organization: Research owns `teams` and holds `persons`, a
    workflow its maker owns from before new work belonged to its team; Design
    owns `others`; the organization owns `orgs`, in its home."""

    id: str
    research: str
    design: str
    owner: str
    org_admin: str
    maker: str
    research_admin: str
    researcher: str
    design_admin: str
    teams: str
    persons: str
    others: str
    orgs: str


@pytest.mark.asyncio(loop_scope="session")
async def test_the_owning_teams_admin_shares_it_sees_its_shares_and_stops_one(
    org: Org,
):
    as_admin = await _as(org.research_admin, org, org.research)

    grant = await _share(as_admin, org.teams, org.design)

    assert (grant.principal_id, grant.created_by_user_id) == (
        org.design,
        org.research_admin,
    )
    assert await _shares(as_admin, org.teams) == [grant.id]
    await _stop(as_admin, org.teams, grant.id)
    assert await _shares(as_admin, org.teams) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_a_plain_member_of_the_owning_team_may_not_where_its_admin_may(
    org: Org,
):
    grant = await _share(
        await _as(org.research_admin, org, org.research), org.teams, org.design
    )

    await _assert_refused(
        await _as(org.researcher, org, org.research), grant, TEAM_ADMINS
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_an_admin_of_another_team_may_not_share_the_teams_workflow(org: Org):
    grant = await _share(
        await _as(org.research_admin, org, org.research), org.teams, org.design
    )

    await _assert_refused(
        await _as(org.design_admin, org, org.design), grant, TEAM_ADMINS
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_admin_may_not_share_a_workflow_their_team_does_not_own(
    org: Org,
):
    as_admin = await _as(org.research_admin, org, org.research)
    await _share(as_admin, org.teams, org.design)
    others = await _share(
        await _as(org.design_admin, org, org.design), org.others, org.research
    )
    # A person's workflow in their team is its owner's, not the team's.
    persons = await _share(
        await _as(org.maker, org, org.research), org.persons, org.design
    )
    orgs = await _share(await _as(org.owner, org), org.orgs, org.design)

    await _assert_refused(as_admin, others, TEAM_ADMINS)
    await _assert_refused(as_admin, persons, ITS_OWNER)
    await _assert_refused(as_admin, orgs, ORG_ADMINS)


@pytest.mark.asyncio(loop_scope="session")
async def test_the_maker_and_the_organizations_owner_and_admins_still_may(
    org: Org,
):
    """The maker shares their own workflow; the organization's owner and
    admins share one in its home, which no team needs them to join."""
    as_maker = await _as(org.maker, org, org.research)
    grant = await _share(as_maker, org.persons, org.design)
    assert await _shares(as_maker, org.persons) == [grant.id]
    await _stop(as_maker, org.persons, grant.id)

    for user_id in (org.owner, org.org_admin):
        ctx = await _as(user_id, org)
        grant = await _share(ctx, org.orgs, org.design)
        assert await _shares(ctx, org.orgs) == [grant.id]
        await _stop(ctx, org.orgs, grant.id)
        assert await _shares(ctx, org.orgs) == []


@pytest.mark.parametrize("role", ["owner", "org_admin"])
@pytest.mark.asyncio(loop_scope="session")
async def test_an_owner_or_admin_outside_the_team_joins_it_to_share_its_workflow(
    org: Org, role: str
):
    """From outside the team they see the workflow's shares and stop one, but
    neither share it again nor share it anew. Once they've joined it as a
    plain member, it's theirs to share."""
    user_id = getattr(org, role)
    studio, workflow = await _studio(org)
    shared = await _share(await _as(org.researcher, org, studio), workflow, org.design)
    ctx = await _as(user_id, org)

    await _assert_told_to_join(ctx, workflow, org.design)
    assert await _shares(ctx, workflow) == [shared.id]
    await _stop(ctx, workflow, shared.id)
    await _assert_told_to_join(ctx, workflow, org.design)
    assert await _shares(ctx, workflow) == []

    await team_db.join_team(studio, user_id, org.id)

    grant = await _share(ctx, workflow, org.design)
    assert (grant.principal_id, grant.created_by_user_id) == (org.design, user_id)
    assert await _shares(ctx, workflow) == [grant.id]


@pytest.mark.asyncio(loop_scope="session")
async def test_a_persons_workflow_in_a_team_also_takes_joining_the_team(org: Org):
    """The organization's admin isn't in Research. A person's workflow kept
    there takes joining Research to share, as the team's own does; seeing
    and stopping either's shares doesn't."""
    shares = [
        await _share(await _as(org.maker, org, org.research), org.persons, org.design),
        await _share(
            await _as(org.research_admin, org, org.research), org.teams, org.design
        ),
    ]
    ctx = await _as(org.org_admin, org)

    for grant in shares:
        graph_id = grant.agent_graph_id
        await _assert_told_to_join(ctx, graph_id, org.design)
        assert await _shares(ctx, graph_id) == [grant.id]
        await _stop(ctx, graph_id, grant.id)

    await team_db.join_team(org.research, org.org_admin, org.id)

    for graph_id in (org.persons, org.teams):
        grant = await _share(ctx, graph_id, org.design)
        assert await _shares(ctx, graph_id) == [grant.id]


@pytest.mark.asyncio(loop_scope="session")
async def test_the_shares_name_the_workflows_own_team_not_where_it_was_added(
    org: Org,
):
    """Research's workflow, added to Design's library: the organization's
    admin, in Design but not Research, sees its shares, told they may not
    share it until they join Research, and sharing it is refused. One of
    Research's admins may share it, and so may the admin once in Research."""
    await _add_to_library(org.teams, org, org.design)
    await team_db.join_team(org.design, org.org_admin, org.id)
    as_admin_in_design = await _as(org.org_admin, org, org.design)
    research = TeamToJoin(id=org.research, name="Research", can_join=True)

    assert await _standing(as_admin_in_design, org.teams) == (False, JOIN, research)
    await _assert_told_to_join(as_admin_in_design, org.teams, org.design)
    as_research_admin = await _as(org.research_admin, org, org.research)
    assert await _standing(as_research_admin, org.teams) == (True, None, None)

    await team_db.join_team(org.research, org.org_admin, org.id)

    assert await _standing(as_admin_in_design, org.teams) == (True, None, None)


@pytest.mark.asyncio(loop_scope="session")
async def test_a_private_teams_workflow_offers_no_joining_it_yourself(org: Org):
    """Research made private: the organization's admin outside it is still
    told to join it, but not that they may join it themselves."""
    await team_db.update_team(
        org.research,
        {"joinPolicy": "PRIVATE"},
        org_id=org.id,
        actor_user_id=org.owner,
    )

    assert await _standing(await _as(org.org_admin, org), org.teams) == (
        False,
        JOIN,
        TeamToJoin(id=org.research, name="Research", can_join=False),
    )


# Each kind of caller who may see a workflow's shares, and whether they may
# also share it.
_CALLERS = {
    "maker": True,
    "team_admin": True,
    "admin_in_team": True,
    "admin_outside": False,
    "owner_outside": False,
    "billing_only_admin": False,
    "admin_org_home": True,
    "admin_deleted_team": False,
}


@pytest.mark.parametrize("caller", list(_CALLERS))
@pytest.mark.asyncio(loop_scope="session")
async def test_the_list_says_they_may_share_exactly_when_sharing_succeeds(
    org: Org, caller: str
):
    """The list's answer is the decision creating a share makes, for every
    kind of caller, so it says they may share exactly when sharing does."""
    ctx, graph_id = await _caller(org, caller)
    may_share, _, _ = await _standing(ctx, graph_id)
    try:
        await _share(ctx, graph_id, org.design)
    except HTTPException as refused:
        assert refused.status_code == 403
        shared = False
    else:
        shared = True
    assert may_share == shared, "the list and sharing disagree"
    assert shared == _CALLERS[caller]


@pytest.mark.asyncio(loop_scope="session")
async def test_an_admin_in_the_team_in_a_role_without_its_workflows_is_named_no_team(
    org: Org,
):
    """The organization's admin is in Research only as its billing manager,
    a role that doesn't see its workflows. They may not share Research's
    workflow, and since they're in Research already, the list doesn't tell
    them to join it."""
    await team_db.add_team_member(
        org.research, org.org_admin, org.id, is_billing_manager=True
    )
    ctx = await _as(org.org_admin, org)

    assert await _standing(ctx, org.teams) == (
        False,
        CannotShareReason.TEAM_ROLE,
        None,
    )
    with pytest.raises(HTTPException) as refused:
        await _share(ctx, org.teams, org.design)
    assert (refused.value.status_code, refused.value.detail) == (
        403,
        TEAM_ROLE_CANNOT_SHARE,
    )


@pytest.mark.asyncio(loop_scope="session")
async def test_an_admin_who_joined_is_refused_once_out_of_the_team_or_it_is_deleted(
    org: Org,
):
    """Their membership is read as it is when they share: removed from the
    team, they're told to join it again; once the team is deleted, nobody
    joins it, and the list names no team. They still see and stop its
    workflow's shares."""
    studio, workflow = await _studio(org)
    ctx = await _as(org.org_admin, org)
    await team_db.join_team(studio, org.org_admin, org.id)
    grant = await _share(ctx, workflow, org.design)

    await member_removal.remove_team_member(
        studio, org.org_admin, org_id=org.id, requesting_user_id=org.researcher
    )
    await _assert_told_to_join(ctx, workflow, org.design)

    await team_db.join_team(studio, org.org_admin, org.id)
    assert (await _share(ctx, workflow, org.design)).id == grant.id
    await team_db.delete_team(studio, org_id=org.id, actor_user_id=org.owner)

    with pytest.raises(HTTPException) as refused:
        await _share(ctx, workflow, org.design)
    assert (refused.value.status_code, refused.value.detail) == (
        403,
        TEAM_DELETED_CANNOT_SHARE,
    )
    assert await _standing(ctx, workflow) == (
        False,
        CannotShareReason.TEAM_DELETED,
        None,
    )
    assert await _shares(ctx, workflow) == [grant.id]
    await _stop(ctx, workflow, grant.id)
    assert await _shares(ctx, workflow) == []


@pytest.mark.asyncio(loop_scope="session")
async def test_a_team_admin_is_refused_once_removed_from_the_team_or_its_admins(
    org: Org,
):
    """Each next attempt carries the context its request read while they were
    still an admin; the grant code reads the membership as it is now."""
    as_admin = await _as(org.research_admin, org, org.research)
    assert as_admin.is_team_admin
    grant = await _share(as_admin, org.teams, org.design)

    await member_removal.remove_team_member(
        org.research, org.research_admin, org_id=org.id, requesting_user_id=org.owner
    )

    await _assert_refused(as_admin, grant, TEAM_ADMINS)

    await team_db.update_team_member(
        org.research,
        org.researcher,
        is_admin=True,
        is_billing_manager=None,
        org_id=org.id,
        requesting_user_id=org.owner,
    )
    as_promoted = await _as(org.researcher, org, org.research)
    assert as_promoted.is_team_admin
    grant = await _share(as_promoted, org.teams, org.design)
    await team_db.update_team_member(
        org.research,
        org.researcher,
        is_admin=False,
        is_billing_manager=None,
        org_id=org.id,
        requesting_user_id=org.owner,
    )

    await _assert_refused(as_promoted, grant, TEAM_ADMINS)


@pytest.mark.parametrize("change", ["removed", "billing_only", "plain_member"])
@pytest.mark.asyncio(loop_scope="session")
async def test_an_admin_who_lost_their_standing_is_refused_as_anyone_else(
    org: Org, change: str
):
    """The route found an organization admin, who lost that standing before
    the grant code read it: removed from the organization, left only its
    billing manager, or made a plain member outside the private team the
    workflow lives in. Neither the list nor sharing says that team was
    deleted, or names a role in a team they're not in: they're refused as
    anyone else is."""
    studio, workflow = await _studio(org)
    await _lose_standing(org, change, studio)

    listing = await grant_db.list_grants_for_graph(
        org.id,
        workflow,
        requested_by_user_id=org.org_admin,
        requester_is_org_admin=True,
    )
    with pytest.raises(NotAuthorizedError) as refused:
        await grant_db.upsert_grant(
            org.id,
            workflow,
            principal_type="TEAM",
            principal_id=org.design,
            graph_version=None,
            capability="EXECUTE",
            credential_mode="CONSUMER",
            follow_latest=False,
            created_by_user_id=org.org_admin,
            sharer_is_org_admin=True,
        )

    assert (listing.may_share, listing.cannot_share_reason, listing.team_to_join) == (
        False,
        CannotShareReason.NOT_ALLOWED,
        None,
    )
    assert str(refused.value) == f"Only {TEAM_ADMINS_TO_SHARE} can share it"


@pytest.mark.parametrize(
    "caller, answer",
    [
        ("research_admin", (True, None, None)),
        ("researcher", (403, f"Only {TEAM_ADMINS} can see who it's shared with")),
    ],
    ids=["team_admin", "plain_member"],
)
@pytest.mark.asyncio(loop_scope="session")
async def test_the_list_reads_anyone_elses_role_once(
    org: Org, caller: str, answer: tuple
):
    """Anyone but the organization's owners and admins sees a workflow's
    shares exactly when they may share it, so one read of their role in the
    team answers the list, whether it shows them the shares or not."""
    ctx = await _as(getattr(org, caller), org, org.research)

    with patch.object(
        ownership, "shared_role_refusal", wraps=ownership.shared_role_refusal
    ) as reads:
        assert await _list_answer(ctx, org.teams) == answer

    assert reads.await_count == 1


@pytest_asyncio.fixture(loop_scope="session")
async def org(server: SpinTestServer, monkeypatch: pytest.MonkeyPatch) -> Org:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, org_admin, maker = [await _user() for _ in range(3)]
    research_admin, researcher, design_admin = [await _user() for _ in range(3)]
    created = await orgs_db.create_org("Sharing org", f"sharing-{_hex()}", owner)
    for user_id in (org_admin, maker, research_admin, researcher, design_admin):
        await orgs_db.add_org_member(created.id, user_id, is_admin=user_id == org_admin)
    research = await team_db.create_team(created.id, "Research", owner)
    design = await team_db.create_team(created.id, "Design", owner)
    await team_db.add_team_member(
        research.id, research_admin, created.id, is_admin=True
    )
    for user_id in (maker, researcher):
        await team_db.add_team_member(research.id, user_id, created.id)
    await team_db.add_team_member(design.id, design_admin, created.id, is_admin=True)
    persons = await prisma.models.AgentGraph.prisma().create(
        data={
            "name": "A person's workflow",
            "userId": maker,
            "ownerType": OwnerType.USER,
            "organizationId": created.id,
            "teamId": research.id,
        }
    )
    layout = Org(
        id=created.id,
        research=research.id,
        design=design.id,
        owner=owner,
        org_admin=org_admin,
        maker=maker,
        research_admin=research_admin,
        researcher=researcher,
        design_admin=design_admin,
        teams=await _workflow(researcher, created.id, research.id),
        persons=persons.id,
        others=await _workflow(design_admin, created.id, design.id),
        orgs=await _workflow(maker, created.id, None),
    )
    assert await _owners(layout) == {
        layout.teams: (OwnerType.TEAM, None, research.id),
        layout.persons: (OwnerType.USER, maker, research.id),
        layout.others: (OwnerType.TEAM, None, design.id),
        layout.orgs: (OwnerType.ORG, None, None),
    }
    return layout


async def _assert_refused(ctx: RequestContext, grant: GrantResponse, who: str) -> None:
    """*ctx* may neither share *grant*'s workflow again, nor see its shares,
    nor stop *grant*: each is refused saying who may, and *grant* stays."""
    graph_id = grant.agent_graph_id
    who_shares = TEAM_ADMINS_TO_SHARE if who == TEAM_ADMINS else who
    attempts: tuple[tuple[str, str, Callable[[], Awaitable[object]]], ...] = (
        ("share it", who_shares, lambda: _share(ctx, graph_id, grant.principal_id)),
        ("see who it's shared with", who, lambda: _shares(ctx, graph_id)),
        ("stop sharing it", who, lambda: _stop(ctx, graph_id, grant.id)),
    )
    for action, who_may, attempt in attempts:
        with pytest.raises(HTTPException) as refused:
            await attempt()
        assert (refused.value.status_code, refused.value.detail) == (
            403,
            f"Only {who_may} can {action}",
        )
    assert await prisma.models.AgentGraphGrant.prisma().count(where={"id": grant.id})


async def _assert_told_to_join(
    ctx: RequestContext, graph_id: str, team_id: str
) -> None:
    """Sharing *graph_id* with *team_id*, anew or again, is refused to *ctx*
    until they join the workflow's team, and its shares stay as they were."""
    before = await _grant_rows(graph_id)
    with pytest.raises(HTTPException) as refused:
        await _share(ctx, graph_id, team_id)
    assert (refused.value.status_code, refused.value.detail) == (403, JOIN_THE_TEAM)
    assert await _grant_rows(graph_id) == before


async def _grant_rows(graph_id: str) -> list[tuple[str, str]]:
    """(id, who shared it last) of each share of *graph_id*."""
    grants = await prisma.models.AgentGraphGrant.prisma().find_many(
        where={"agentGraphId": graph_id}, order={"id": "asc"}
    )
    return [(grant.id, grant.createdByUserId) for grant in grants]


async def _studio(org: Org) -> tuple[str, str]:
    """A team neither the organization's owner nor its admin is in, and a
    workflow it owns. The researcher made both, so they're its admin."""
    studio = await team_db.create_team(org.id, "Studio", org.researcher)
    return studio.id, await _workflow(org.researcher, org.id, studio.id)


async def _share(ctx: RequestContext, graph_id: str, team_id: str) -> GrantResponse:
    return await grant_routes.create_grant(
        ctx.org_id, graph_id, CreateGrantRequest(principal_id=team_id), ctx
    )


async def _shares(ctx: RequestContext, graph_id: str) -> list[str]:
    listing = await grant_routes.list_grants(ctx.org_id, graph_id, ctx)
    return [grant.id for grant in listing.grants]


async def _standing(
    ctx: RequestContext, graph_id: str
) -> tuple[bool, CannotShareReason | None, TeamToJoin | None]:
    """What the list of *graph_id*'s shares tells *ctx*: whether they may
    share it, why not, and the team to join first, if any."""
    listing = await grant_routes.list_grants(ctx.org_id, graph_id, ctx)
    return listing.may_share, listing.cannot_share_reason, listing.team_to_join


async def _caller(org: Org, caller: str) -> tuple[RequestContext, str]:
    """A context for *caller*, one of `_CALLERS`, and a workflow whose
    shares they may see."""
    if caller == "maker":
        return await _as(org.maker, org, org.research), org.persons
    if caller == "team_admin":
        return await _as(org.research_admin, org, org.research), org.teams
    if caller == "admin_in_team":
        await team_db.join_team(org.research, org.org_admin, org.id)
        return await _as(org.org_admin, org), org.teams
    if caller == "admin_outside":
        return await _as(org.org_admin, org), org.teams
    if caller == "owner_outside":
        _, workflow = await _studio(org)
        return await _as(org.owner, org), workflow
    if caller == "billing_only_admin":
        await team_db.add_team_member(
            org.research, org.org_admin, org.id, is_billing_manager=True
        )
        return await _as(org.org_admin, org), org.teams
    if caller == "admin_org_home":
        return await _as(org.org_admin, org), org.orgs
    if caller == "admin_deleted_team":
        studio, workflow = await _studio(org)
        await team_db.delete_team(studio, org_id=org.id, actor_user_id=org.owner)
        return await _as(org.org_admin, org), workflow
    raise AssertionError(f"No context for caller {caller!r}")


async def _lose_standing(org: Org, change: str, studio: str) -> None:
    """Take the organization admin's standing away, as *change* says."""
    if change == "removed":
        await member_removal.remove_org_member(
            org.id, org.org_admin, requesting_user_id=org.owner
        )
        return
    if change == "billing_only":
        await orgs_db.update_org_member(
            org.id,
            org.org_admin,
            is_admin=False,
            is_billing_manager=True,
            requesting_user_id=org.owner,
        )
        return
    if change == "plain_member":
        await team_db.update_team(
            studio, {"joinPolicy": "PRIVATE"}, org_id=org.id, actor_user_id=org.owner
        )
        await orgs_db.update_org_member(
            org.id,
            org.org_admin,
            is_admin=False,
            is_billing_manager=None,
            requesting_user_id=org.owner,
        )
        return
    raise AssertionError(f"No such change {change!r}")


async def _list_answer(
    ctx: RequestContext, graph_id: str
) -> tuple[bool, CannotShareReason | None, TeamToJoin | None] | tuple[int, str]:
    """What listing *graph_id*'s shares answers *ctx*: their standing, or
    the refusal's status and message."""
    try:
        return await _standing(ctx, graph_id)
    except HTTPException as refused:
        return refused.status_code, refused.detail


async def _add_to_library(graph_id: str, org: Org, team_id: str) -> None:
    """A library entry of *graph_id* in *team_id*, as adding a workflow from
    the marketplace to another team makes: the workflow keeps its own team."""
    await prisma.models.LibraryAgent.prisma().create(
        data={
            "agentGraphId": graph_id,
            "agentGraphVersion": 1,
            "ownerType": OwnerType.TEAM,
            "organizationId": org.id,
            "teamId": team_id,
        }
    )


async def _stop(ctx: RequestContext, graph_id: str, grant_id: str) -> None:
    await grant_routes.revoke_grant(ctx.org_id, graph_id, grant_id, ctx)


async def _as(user_id: str, org: Org, team_id: str | None = None) -> RequestContext:
    """The context the routes' dependency gives a request from *user_id* in
    the organization, naming *team_id* as the team they work in, if any."""
    headers = [(b"x-org-id", org.id.encode())]
    if team_id is not None:
        headers.append((b"x-team-id", team_id.encode()))
    request = fastapi.Request(
        {"type": "http", "method": "GET", "path": "/", "headers": headers}
    )
    return await get_request_context(request, {"sub": user_id})


async def _workflow(user_id: str, org_id: str, team_id: str | None) -> str:
    graph = await create_graph(
        Graph(name="Shared workflow", description="", nodes=[], links=[]),
        user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    return graph.id


async def _owners(
    org: Org,
) -> dict[str, tuple[OwnerType, str | None, str | None]]:
    """(ownerType, userId, teamId) of each workflow in the organization."""
    graphs = await prisma.models.AgentGraph.prisma().find_many(
        where={"organizationId": org.id}
    )
    return {graph.id: (graph.ownerType, graph.userId, graph.teamId) for graph in graphs}


async def _user() -> str:
    user = await get_or_create_user(
        {"sub": str(uuid.uuid4()), "email": f"sharing-{_hex()}@example.com"}
    )
    return user.id


def _hex() -> str:
    return uuid.uuid4().hex[:12]
