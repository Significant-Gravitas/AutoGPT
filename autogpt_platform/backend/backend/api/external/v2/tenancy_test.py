"""
Tests for v2 tenancy: which organization and team a request acts in.

Two things must hold. Structurally, every v2 route resolves its tenant through
`tenancy.require_auth` — a handler that skipped it would silently fall back to
"the user, across every org they belong to". Behaviourally, the tenant reaching
the database is the one bound to the credential: a key minted in org A never
passes org B, and a key with no org passes the caller's personal org.
"""

import ast
import inspect
import re
import textwrap
from datetime import datetime, timezone
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_mock
from fastapi import HTTPException, Response
from fastapi.routing import APIRoute
from prisma.enums import APIKeyPermission

from backend.api.org_rollout import CredentialScope
from backend.data.auth.base import APIAuthorizationInfo
from backend.data.execution import ExecutionStatus, GraphExecutionMeta
from backend.util.exceptions import NotAuthorizedError, NotFoundError

from . import runs, tenancy
from .pagination import PageRequest
from .routes import v2_router
from .tenancy import TenantContext, reaches, resolve_tenant

USER_ID = "user-1"
ORG_A = "org-a"
ORG_B = "org-b"
TEAM_A = "team-a"
PERSONAL_ORG = "personal-org"


@pytest.fixture(autouse=True)
def _org_a_is_the_callers_personal_org(mocker: pytest_mock.MockFixture) -> AsyncMock:
    """A credential naming its owner's personal org but no team acts in that
    org's default team, where personal rows live (`credential_scope`)."""
    return mocker.patch(
        "backend.api.org_rollout.get_user_default_team",
        new_callable=AsyncMock,
        return_value=(ORG_A, TEAM_A),
    )


# ============================================================================
# Structural: no handler can bypass tenant resolution
# ============================================================================


def test_every_v2_route_resolves_the_tenant() -> None:
    """Every route's dependency tree contains the one tenancy dependency."""
    bypassing = [
        f"{sorted(route.methods)[0]} {route.path}"
        for route in v2_router.routes
        if isinstance(route, APIRoute)
        and not _depends_on_tenancy(route.dependant.dependencies)
    ]
    assert not bypassing, f"routes that never resolve a tenant: {bypassing}"


def test_v2_router_has_routes_to_check() -> None:
    """Guards the test above against passing on an empty router."""
    assert len([r for r in v2_router.routes if isinstance(r, APIRoute)]) > 50


# ============================================================================
# Behavioural: the tenant reaching the database is the credential's
# ============================================================================


@pytest.mark.asyncio
async def test_library_listing_is_scoped_to_the_key_org(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A key minted in org A lists org A's library, never org B's."""
    from .library.agents import list_library_agents

    list_db = mocker.patch(
        "backend.api.features.library.db.list_library_agents",
        new_callable=AsyncMock,
        return_value=Mock(agents=[], pagination=Mock(total_items=0)),
    )

    await list_library_agents(
        published=None, favorite=None, page=_page(), auth=_key_for(ORG_A)
    )

    assert list_db.await_args.kwargs["organization_id"] == ORG_A
    assert list_db.await_args.kwargs["organization_id"] != ORG_B


@pytest.mark.asyncio
async def test_run_listing_is_scoped_to_the_key_org(
    mocker: pytest_mock.MockFixture,
) -> None:
    from .runs import list_runs

    list_db = mocker.patch(
        "backend.data.execution.get_graph_executions_paginated",
        new_callable=AsyncMock,
        return_value=Mock(executions=[], pagination=Mock(total_items=0)),
    )

    await list_runs(graph_id=None, page=_page(), auth=_key_for(ORG_B))

    assert list_db.await_args.kwargs["organization_id"] == ORG_B


@pytest.mark.asyncio
async def test_personal_key_passes_the_personal_org_not_none(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A key minted before orgs existed acts in the caller's personal org.

    Passing None instead would list the user's rows across every org they
    belong to — the pre-tenancy behaviour this replaces.
    """
    from .library.agents import list_library_agents

    list_db = mocker.patch(
        "backend.api.features.library.db.list_library_agents",
        new_callable=AsyncMock,
        return_value=Mock(agents=[], pagination=Mock(total_items=0)),
    )

    await list_library_agents(
        published=None, favorite=None, page=_page(), auth=_key_for(PERSONAL_ORG)
    )

    assert list_db.await_args.kwargs["organization_id"] == PERSONAL_ORG


@pytest.mark.asyncio
async def test_run_creation_carries_org_and_team(
    mocker: pytest_mock.MockFixture,
) -> None:
    """A team-pinned key tenants the runs it starts to that team."""
    from .library.agents import execute_agent
    from .models import AgentRunRequest

    mocker.patch(
        "backend.api.external.v2.library.helpers.get_credit_model",
        new_callable=AsyncMock,
        return_value=Mock(get_credits=AsyncMock(return_value=100)),
    )
    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new_callable=AsyncMock,
        return_value=Mock(
            organization_id=ORG_A, graph_id="graph-1", graph_version=1, input_schema={}
        ),
    )
    add_execution = mocker.patch(
        "backend.executor.utils.add_graph_execution",
        new_callable=AsyncMock,
        return_value=_run(),
    )

    await execute_agent(
        response=Response(),
        request=AgentRunRequest(inputs={}),
        agent_id="agent-1",
        auth=_key_for(ORG_A, team_id=TEAM_A),
    )

    assert add_execution.await_args.kwargs["organization_id"] == ORG_A
    assert add_execution.await_args.kwargs["team_id"] == TEAM_A


@pytest.mark.asyncio
async def test_billing_uses_the_org_credit_model(
    mocker: pytest_mock.MockFixture,
) -> None:
    """An org key bills the org ledger, not the owner's personal wallet."""
    from .credits import get_balance

    credit_model = mocker.patch(
        "backend.api.external.v2.credits.get_credit_model",
        new_callable=AsyncMock,
        return_value=Mock(get_credits=AsyncMock(return_value=42)),
    )

    balance = await get_balance(auth=_key_for(ORG_A))

    assert credit_model.await_args.args == (USER_ID, ORG_A)
    assert balance.balance_cents == 42


@pytest.mark.asyncio
async def test_marketplace_submissions_are_scoped_to_the_key_org(
    mocker: pytest_mock.MockFixture,
) -> None:
    from .marketplace import list_submissions

    list_db = mocker.patch(
        "backend.api.features.store.db.get_store_submissions",
        new_callable=AsyncMock,
        return_value=Mock(submissions=[], pagination=Mock(total_items=0)),
    )

    await list_submissions(page=_page(), auth=_key_for(ORG_A))

    assert list_db.await_args.kwargs["organization_id"] == ORG_A


@pytest.mark.asyncio
@pytest.mark.parametrize("team_id", [None, TEAM_A], ids=["home", "header"])
async def test_graph_read_from_an_unpinned_key_is_not_team_filtered(
    mocker: pytest_mock.MockFixture, team_id: str | None
) -> None:
    """`get_graph` treats a team as an exact-match filter, so v2 read paths
    pass none for a key that isn't pinned to a team, whatever team the request
    selects: with one, a key stops finding org-home graphs."""
    from .graphs import get_graph

    lookups = _mock_graph_lookups(mocker)

    with pytest.raises(HTTPException):
        await get_graph(
            graph_id="graph-1", version=None, auth=_key_for(ORG_A, team_id=team_id)
        )

    for lookup in lookups:
        assert lookup.await_args.kwargs["organization_id"] == ORG_A
        assert lookup.await_args.kwargs.get("team_id") is None


@pytest.mark.asyncio
async def test_graph_read_from_a_pinned_key_is_held_to_its_team(
    mocker: pytest_mock.MockFixture,
) -> None:
    from .graphs import get_graph

    lookups = _mock_graph_lookups(mocker)

    with pytest.raises(HTTPException):
        await get_graph(graph_id="graph-1", version=None, auth=_pinned(ORG_A, TEAM_A))

    for lookup in lookups:
        assert lookup.await_args.kwargs["organization_id"] == ORG_A
        assert lookup.await_args.kwargs["team_id"] == TEAM_A


# Each listing, the query under it and what that query returns when empty, and
# the arguments that hold it to a team: their values for a pinned key, and for
# one that isn't.
_PAGE = Mock(total_items=0)
_LISTINGS = {
    "runs": (
        "backend.data.execution.get_graph_executions_paginated",
        Mock(executions=[], pagination=_PAGE),
        {"team_id_restriction": (TEAM_A, None)},
    ),
    "reviews": (
        "backend.data.human_review.get_reviews",
        ([], _PAGE),
        {"team_id_restriction": (TEAM_A, None)},
    ),
    "library": (
        "backend.api.features.library.db.list_library_agents",
        Mock(agents=[], pagination=_PAGE),
        {"team_id_restriction": (TEAM_A, None)},
    ),
    "presets": (
        "backend.api.features.library.db.list_presets",
        Mock(presets=[], pagination=_PAGE),
        {"team_id": (TEAM_A, None), "enforce_team_scope": (True, False)},
    ),
    "submissions": (
        "backend.api.features.store.db.get_store_submissions",
        Mock(submissions=[], pagination=_PAGE),
        {"team_id_restriction": (TEAM_A, None)},
    ),
    "cost_summary": (
        "backend.api.external.v2.credits.get_user_cost_summary",
        Mock(),
        {"team_id_restriction": (TEAM_A, None)},
    ),
}


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "unpinned"])
@pytest.mark.parametrize("listing", list(_LISTINGS))
async def test_a_listing_passes_a_pinned_keys_team_to_its_query(
    mocker: pytest_mock.MockFixture, listing: str, pinned: bool
) -> None:
    """So its pages and counts hold that team's rows; a key that isn't
    pinned passes no team, and lists what it did."""
    from .credits import get_cost_summary
    from .library.agents import list_library_agents
    from .library.presets import list_presets
    from .marketplace import list_submissions
    from .runs import list_reviews, list_runs

    target, empty, held = _LISTINGS[listing]
    query = mocker.patch(target, new_callable=AsyncMock, return_value=empty)
    mocker.patch(
        "backend.api.external.v2.models.AutomationCostSummary.from_internal",
        side_effect=lambda summary: summary,
    )
    auth = _pinned(ORG_A, TEAM_A) if pinned else _key_for(ORG_A, team_id=TEAM_A)
    page = _page()
    call = {
        "runs": lambda: list_runs(graph_id=None, page=page, auth=auth),
        "reviews": lambda: list_reviews(
            run_id=None, review_status=None, page=page, auth=auth
        ),
        "library": lambda: list_library_agents(
            published=None, favorite=None, page=page, auth=auth
        ),
        "presets": lambda: list_presets(graph_id=None, page=page, auth=auth),
        "submissions": lambda: list_submissions(page=page, auth=auth),
        "cost_summary": lambda: get_cost_summary(
            since=None, until=None, top_runs_limit=10, auth=auth
        ),
    }[listing]

    await call()

    passed = query.await_args.kwargs
    assert passed["organization_id"] == ORG_A
    for name, (for_pinned, for_unpinned) in held.items():
        assert passed.get(name) == (for_pinned if pinned else for_unpinned)


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "unpinned"])
async def test_the_graph_listing_holds_a_pinned_key_to_what_it_opens(
    mocker: pytest_mock.MockFixture, pinned: bool
) -> None:
    """A key pinned to a team lists what it opens by id there: its team's
    workflows, and those in the team's library or shared with the team. A key
    that isn't pinned lists every workflow it sees in the organization."""
    from .graphs import list_graphs

    held = mocker.patch(
        "backend.data.team_graph_listing.list_team_graphs_paginated",
        new_callable=AsyncMock,
        return_value=([], _PAGE),
    )
    organization_wide = mocker.patch(
        "backend.data.graph.list_graphs_paginated",
        new_callable=AsyncMock,
        return_value=([], _PAGE),
    )
    auth = _pinned(ORG_A, TEAM_A) if pinned else _key_for(ORG_A, team_id=TEAM_A)

    await list_graphs(page=_page(), auth=auth)

    if pinned:
        organization_wide.assert_not_awaited()
        passed = held.await_args.kwargs
        assert (passed["organization_id"], passed["team_id"]) == (ORG_A, TEAM_A)
    else:
        held.assert_not_awaited()
        passed = organization_wide.await_args.kwargs
        assert passed["organization_id"] == ORG_A
        assert passed.get("team_id_restriction") is None


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "picked"])
async def test_a_submission_is_made_for_the_workflow_of_the_requests_team(
    mocker: pytest_mock.MockFixture, pinned: bool
) -> None:
    """A new submission is for the workflow in the team the request acts in:
    the team a key is pinned to, or the one a key that isn't pinned picks
    with `X-Team-Id`, as in the app with that team selected."""
    from . import marketplace

    query = mocker.patch(
        "backend.api.features.store.db.create_store_submission",
        new_callable=AsyncMock,
    )
    mocker.patch(
        "backend.api.external.v2.models.MarketplaceAgentSubmission.from_internal",
        side_effect=lambda submission: submission,
    )
    auth = _pinned(ORG_A, TEAM_A) if pinned else _key_for(ORG_A, team_id=TEAM_A)

    await marketplace.create_submission(request=Mock(changes_summary=None), auth=auth)

    assert query.await_args.kwargs["organization_id"] == ORG_A
    assert query.await_args.kwargs["team_id_restriction"] == TEAM_A


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [True, False], ids=["pinned", "unpinned"])
@pytest.mark.parametrize(
    "write", ["edit_store_submission", "delete_store_submission_or_raise"]
)
async def test_a_submission_write_is_held_to_a_pinned_keys_team(
    mocker: pytest_mock.MockFixture, write: str, pinned: bool
) -> None:
    """A submission changed or withdrawn by id must be the team's, as in the
    app with that team selected."""
    from . import marketplace

    query = mocker.patch(
        f"backend.api.features.store.db.{write}", new_callable=AsyncMock
    )
    mocker.patch(
        "backend.api.external.v2.models.MarketplaceAgentSubmission.from_internal",
        side_effect=lambda submission: submission,
    )
    auth = _pinned(ORG_A, TEAM_A) if pinned else _key_for(ORG_A, team_id=TEAM_A)
    call = {
        "edit_store_submission": lambda: marketplace.edit_submission(
            request=Mock(), version_id="v-1", auth=auth
        ),
        "delete_store_submission_or_raise": lambda: marketplace.delete_submission(
            version_id="v-1", auth=auth
        ),
    }[write]

    await call()

    assert query.await_args.kwargs["organization_id"] == ORG_A
    assert query.await_args.kwargs["team_id_restriction"] == (
        TEAM_A if pinned else None
    )


@pytest.mark.asyncio
async def test_a_pinned_key_replays_only_its_teams_run(
    mocker: pytest_mock.MockFixture,
) -> None:
    """An `Idempotency-Key` claim answers with the run it started, held to the
    key's team like any other read of a run."""
    from .idempotency import replayed_run

    lookup = mocker.patch(
        "backend.data.execution.get_graph_execution",
        new_callable=AsyncMock,
        return_value=_run().model_copy(update={"team_id": "team-other"}),
    )

    with pytest.raises(NotFoundError):
        await replayed_run(Mock(existing_run_id="run-1"), _pinned(ORG_A, TEAM_A))

    assert lookup.await_args.kwargs["team_id_restriction"] == TEAM_A


def _mock_graph_lookups(mocker: pytest_mock.MockFixture) -> list[AsyncMock]:
    """The active version's lookup and the graph's, finding nothing."""
    return [
        mocker.patch(
            f"backend.data.graph.{name}", new_callable=AsyncMock, return_value=None
        )
        for name in ("get_active_graph_version", "get_graph")
    ]


# ============================================================================
# Resolution: what the credential and the X-Team-Id header are allowed to say
# ============================================================================


@pytest.mark.asyncio
async def test_org_key_resolves_to_its_own_orgs_default_team(
    mocker: pytest_mock.MockFixture,
) -> None:
    _mock_membership(mocker, org_id=ORG_A)

    tenant = await resolve_tenant(_credential(organization_id=ORG_A))

    assert (tenant.organization_id, tenant.team_id) == (ORG_A, TEAM_A)


@pytest.mark.asyncio
async def test_a_team_organizations_key_acts_at_its_home(
    mocker: pytest_mock.MockFixture,
) -> None:
    _mock_membership(mocker, org_id=ORG_B)

    tenant = await resolve_tenant(_credential(organization_id=ORG_B))

    assert (tenant.organization_id, tenant.team_id) == (ORG_B, None)


@pytest.mark.asyncio
async def test_a_team_header_selects_another_team_its_owner_is_in(
    mocker: pytest_mock.MockFixture,
) -> None:
    _mock_membership(mocker, org_id=ORG_A)

    tenant = await resolve_tenant(
        _credential(organization_id=ORG_A), requested_team="team-other"
    )

    assert (tenant.organization_id, tenant.team_id) == (ORG_A, "team-other")


@pytest.mark.asyncio
async def test_team_pinned_key_resolves_to_its_team(
    mocker: pytest_mock.MockFixture,
    _org_a_is_the_callers_personal_org: AsyncMock,
) -> None:
    """In a company organization, and is restricted to it: the team is what
    it reaches, not only where it writes."""
    _org_a_is_the_callers_personal_org.return_value = (PERSONAL_ORG, "personal-team")
    _mock_membership(mocker, org_id=ORG_A)

    tenant = await resolve_tenant(
        _credential(organization_id=ORG_A, team_id_restriction=TEAM_A)
    )

    assert (tenant.organization_id, tenant.team_id) == (ORG_A, TEAM_A)
    assert tenant.team_id_restriction == TEAM_A


@pytest.mark.asyncio
async def test_a_key_pinned_to_its_owners_personal_team_is_not_restricted(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The app stores every key made in a personal organization pinned to its
    default team. It acts there, and reaches everything its owner has in the
    personal organization, rows from before organizations existed included."""
    _mock_membership(mocker, org_id=ORG_A)

    tenant = await resolve_tenant(
        _credential(organization_id=ORG_A, team_id_restriction=TEAM_A)
    )

    assert (tenant.organization_id, tenant.team_id) == (ORG_A, TEAM_A)
    assert tenant.team_id_restriction is None


@pytest.mark.asyncio
async def test_a_team_header_does_not_restrict_an_unpinned_key(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The header picks where the request writes; what it reads is the
    whole organization's."""
    _mock_membership(mocker, org_id=ORG_A)

    tenant = await resolve_tenant(
        _credential(organization_id=ORG_A), requested_team="team-other"
    )

    assert (tenant.team_id, tenant.team_id_restriction) == ("team-other", None)


@pytest.mark.asyncio
async def test_a_pinned_key_that_resolves_to_another_team_is_refused(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Rather than acting unrestricted: its reads would reach every team."""
    _mock_membership(mocker, org_id=ORG_A)
    mocker.patch(
        "backend.api.external.v2.tenancy.resolve_credential_scope",
        new_callable=AsyncMock,
        return_value=CredentialScope(
            organization_id=ORG_A, team_id=None, in_owners_personal_scope=False
        ),
    )

    with pytest.raises(NotAuthorizedError):
        await resolve_tenant(
            _credential(organization_id=ORG_A, team_id_restriction=TEAM_A)
        )


@pytest.mark.parametrize(
    "organization_id, team_id, unpinned, pinned",
    [
        (ORG_A, TEAM_A, True, True),
        (ORG_A, None, True, False),
        (ORG_A, "team-other", True, False),
        (None, None, True, False),
        ("", None, True, False),
        (ORG_B, TEAM_A, False, False),
        (ORG_B, None, False, False),
    ],
    ids=["its-team", "org-home", "other-team", "untagged", "untagged-schedule"]
    + ["other-org-same-team-id", "other-org"],
)
def test_what_a_key_reaches(
    organization_id: str | None, team_id: str | None, unpinned: bool, pinned: bool
) -> None:
    """A key that isn't pinned reaches its organization and untagged rows; one
    pinned to a team reaches that team's rows only."""
    assert reaches(_key_for(ORG_A), organization_id, team_id) is unpinned
    assert reaches(_key_for(ORG_A, team_id=TEAM_A), organization_id, team_id) is (
        unpinned
    )
    assert reaches(_pinned(ORG_A, TEAM_A), organization_id, team_id) is pinned


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "team_member",
    [
        None,
        Mock(status="INACTIVE", Team=Mock(orgId=ORG_A, archivedAt=None)),
        Mock(status="ACTIVE", Team=Mock(orgId=ORG_B, archivedAt=None)),
        Mock(
            status="ACTIVE",
            Team=Mock(orgId=ORG_A, archivedAt=datetime.now(tz=timezone.utc)),
        ),
    ],
    ids=["removed", "inactive", "team-moved-orgs", "team-deleted"],
)
async def test_team_pinned_key_is_rejected_once_its_team_membership_ends(
    mocker: pytest_mock.MockFixture, team_member: Mock | None
) -> None:
    """Leaving a team must disable the keys pinned to it."""
    prisma = _mock_membership(mocker, org_id=ORG_A)
    prisma.teammember.find_unique = AsyncMock(return_value=team_member)

    with pytest.raises(NotAuthorizedError):
        await resolve_tenant(
            _credential(organization_id=ORG_A, team_id_restriction=TEAM_A)
        )


@pytest.mark.asyncio
async def test_key_without_org_acts_in_the_personal_default_team(
    mocker: pytest_mock.MockFixture,
    _org_a_is_the_callers_personal_org: AsyncMock,
) -> None:
    """Where a personal organization's rows live: a team is an exact-match
    read filter, and migration 20261104140000 moved org-home rows there."""
    _org_a_is_the_callers_personal_org.return_value = (PERSONAL_ORG, "personal-team")

    tenant = await resolve_tenant(_credential())

    assert (tenant.organization_id, tenant.team_id) == (PERSONAL_ORG, "personal-team")


@pytest.mark.asyncio
async def test_key_is_rejected_once_membership_ends(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Leaving an org must disable the keys minted in it."""
    _mock_membership(mocker, org_id=ORG_A, status="INACTIVE")

    with pytest.raises(NotAuthorizedError):
        await resolve_tenant(_credential(organization_id=ORG_A))


@pytest.mark.asyncio
async def test_key_is_rejected_when_the_org_is_deleted(
    mocker: pytest_mock.MockFixture,
) -> None:
    _mock_membership(mocker, org_id=ORG_A, deleted_at=datetime.now(tz=timezone.utc))

    with pytest.raises(NotAuthorizedError):
        await resolve_tenant(_credential(organization_id=ORG_A))


@pytest.mark.asyncio
async def test_team_header_selects_a_team_the_caller_belongs_to(
    mocker: pytest_mock.MockFixture,
) -> None:
    prisma = _mock_membership(mocker, org_id=ORG_A)
    prisma.teammember.find_unique = AsyncMock(
        return_value=Mock(status="ACTIVE", Team=Mock(orgId=ORG_A, archivedAt=None))
    )

    tenant = await resolve_tenant(
        _credential(organization_id=ORG_A), requested_team=TEAM_A
    )

    assert tenant.team_id == TEAM_A


@pytest.mark.asyncio
async def test_team_header_cannot_override_a_pinned_key(
    mocker: pytest_mock.MockFixture,
) -> None:
    _mock_membership(mocker, org_id=ORG_A)

    with pytest.raises(NotAuthorizedError):
        await resolve_tenant(
            _credential(organization_id=ORG_A, team_id_restriction=TEAM_A),
            requested_team="other-team",
        )


@pytest.mark.asyncio
async def test_team_header_cannot_reach_another_orgs_team(
    mocker: pytest_mock.MockFixture,
) -> None:
    prisma = _mock_membership(mocker, org_id=ORG_A)
    prisma.teammember.find_unique = AsyncMock(
        return_value=Mock(status="ACTIVE", Team=Mock(orgId=ORG_B, archivedAt=None))
    )

    with pytest.raises(NotAuthorizedError):
        await resolve_tenant(
            _credential(organization_id=ORG_A), requested_team="team-b"
        )


@pytest.mark.asyncio
async def test_account_without_a_personal_org_is_rejected(
    _org_a_is_the_callers_personal_org: AsyncMock,
) -> None:
    _org_a_is_the_callers_personal_org.return_value = (None, None)

    with pytest.raises(NotAuthorizedError, match="No organization context"):
        await resolve_tenant(_credential())


# ============================================================================
# Cross-organization access: an org-A key must not reach org-B resources
# ============================================================================


@pytest.mark.asyncio
async def test_org_a_key_cannot_read_an_org_b_library_agent(
    mocker: pytest_mock.MockFixture,
) -> None:
    """404, not 403: whether it exists elsewhere is not this key's business."""
    from .library.agents import get_library_agent

    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new_callable=AsyncMock,
        return_value=Mock(organization_id=ORG_B),
    )

    with pytest.raises(NotFoundError):
        await get_library_agent(agent_id="la-1", auth=_key_for(ORG_A))


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [False, True], ids=["unpinned", "pinned"])
async def test_a_trigger_is_set_up_where_the_request_acts(
    mocker: pytest_mock.MockFixture, pinned: bool
) -> None:
    """In the team the request acts in, with its workflow's expert found
    there too, as the internal route sets one up: a key pinned to the team,
    or one that selected it."""
    from .library.presets import setup_trigger
    from .models import AgentTriggerSetupRequest

    mocker.patch(
        "backend.api.external.v2.library.presets._graph_in_tenant",
        new_callable=AsyncMock,
    )
    expert = mocker.patch(
        "backend.api.features.experts.experts_db.resolve_expert_for_graph",
        new_callable=AsyncMock,
        return_value=None,
    )
    setup = mocker.patch(
        "backend.api.features.library.triggers.setup_triggered_preset",
        new_callable=AsyncMock,
    )
    mocker.patch("backend.api.external.v2.library.presets.AgentPreset.from_internal")
    auth = _pinned(ORG_A, TEAM_A) if pinned else _key_for(ORG_A, team_id=TEAM_A)

    await setup_trigger(
        request=AgentTriggerSetupRequest(
            name="On a message",
            description="",
            graph_id="graph-1",
            graph_version=1,
            trigger_config={},
            inputs={},
            credentials_inputs={},
        ),
        auth=auth,
    )

    made = setup.await_args.kwargs
    assert (made["organization_id"], made["team_id"]) == (ORG_A, TEAM_A)
    found = expert.await_args.kwargs
    assert (found["organization_id"], found["team_id"], found["enforce_scope"]) == (
        ORG_A,
        TEAM_A,
        True,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("pinned", [False, True], ids=["unpinned", "pinned"])
@pytest.mark.parametrize("route", ["read", "fork"])
async def test_a_library_entry_out_of_reach_answers_as_a_missing_one(
    mocker: pytest_mock.MockFixture, route: str, pinned: bool
) -> None:
    """The same 404 and words for an entry in another organization as for
    one that doesn't exist, a fork's source included, so the answer doesn't
    say which."""
    from .library.agents import fork_library_agent, get_library_agent

    lookup = mocker.patch(
        "backend.api.features.library.db.get_library_agent", new_callable=AsyncMock
    )
    mocker.patch(
        "backend.api.external.v2.tenancy.resolve_graph_grant",
        new_callable=AsyncMock,
        return_value=None,
    )
    auth = _pinned(ORG_A, TEAM_A) if pinned else _key_for(ORG_A)
    call = {
        "read": lambda: get_library_agent(agent_id="la-1", auth=auth),
        "fork": lambda: fork_library_agent(agent_id="la-1", auth=auth),
    }[route]

    lookup.return_value = Mock(
        organization_id=ORG_B, team_id=None, graph_id="g1", graph_version=1
    )
    with pytest.raises(NotFoundError) as elsewhere:
        await call()
    lookup.side_effect = NotFoundError("Library agent #la-1 not found")
    with pytest.raises(NotFoundError) as missing:
        await call()

    assert str(elsewhere.value) == str(missing.value) == "Library entry #la-1 not found"


@pytest.mark.asyncio
async def test_org_a_key_cannot_run_an_org_b_library_agent(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The run would be tenanted, billed and visible in org A."""
    from .library.agents import execute_agent
    from .models import AgentRunRequest

    mocker.patch(
        "backend.api.external.v2.library.helpers.get_credit_model",
        new_callable=AsyncMock,
        return_value=Mock(get_credits=AsyncMock(return_value=100)),
    )
    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new_callable=AsyncMock,
        return_value=Mock(organization_id=ORG_B, graph_id="g1", graph_version=1),
    )
    add_execution = mocker.patch(
        "backend.executor.utils.add_graph_execution",
        new_callable=AsyncMock,
        return_value=_run(),
    )

    with pytest.raises(NotFoundError):
        await execute_agent(
            response=Response(),
            request=AgentRunRequest(inputs={}),
            agent_id="la-1",
            auth=_key_for(ORG_A),
        )
    add_execution.assert_not_awaited()


@pytest.mark.asyncio
async def test_org_a_key_cannot_delete_an_org_b_library_agent(
    mocker: pytest_mock.MockFixture,
) -> None:
    from .library.agents import delete_library_agent

    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new_callable=AsyncMock,
        return_value=Mock(organization_id=ORG_B),
    )
    delete = mocker.patch(
        "backend.api.features.library.db.delete_library_agent",
        new_callable=AsyncMock,
    )

    with pytest.raises(NotFoundError):
        await delete_library_agent(agent_id="la-1", auth=_key_for(ORG_A))
    delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_org_a_key_cannot_execute_an_org_b_preset(
    mocker: pytest_mock.MockFixture,
) -> None:
    from .library.presets import execute_preset

    mocker.patch(
        "backend.api.external.v2.library.helpers.get_credit_model",
        new_callable=AsyncMock,
        return_value=Mock(get_credits=AsyncMock(return_value=100)),
    )
    mocker.patch(
        "backend.api.features.library.db.get_preset",
        new_callable=AsyncMock,
        return_value=Mock(organization_id=ORG_B),
    )
    add_execution = mocker.patch(
        "backend.executor.utils.add_graph_execution",
        new_callable=AsyncMock,
        return_value=_run(),
    )

    with pytest.raises(NotFoundError):
        await execute_preset(response=Response(), preset_id="p-1", auth=_key_for(ORG_A))
    add_execution.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call, write",
    [
        ("get", None),
        ("update", "update_triggered_preset"),
        ("delete", "delete_preset_with_webhook_cleanup"),
    ],
)
async def test_org_a_key_cannot_reach_an_org_b_preset(
    mocker: pytest_mock.MockFixture, call: str, write: str | None
) -> None:
    from .library import presets
    from .models import AgentPresetUpdateRequest

    mocker.patch(
        "backend.api.features.library.db.get_preset",
        new_callable=AsyncMock,
        return_value=Mock(organization_id=ORG_B),
    )
    writes = {
        name: mocker.patch(
            f"backend.api.features.library.triggers.{name}", new_callable=AsyncMock
        )
        for name in ("update_triggered_preset", "delete_preset_with_webhook_cleanup")
    }
    handler = {
        "get": lambda: presets.get_preset(preset_id="p-1", auth=_key_for(ORG_A)),
        "update": lambda: presets.update_preset(
            request=AgentPresetUpdateRequest(is_active=True),
            preset_id="p-1",
            auth=_key_for(ORG_A),
        ),
        "delete": lambda: presets.delete_preset(preset_id="p-1", auth=_key_for(ORG_A)),
    }[call]

    with pytest.raises(NotFoundError):
        await handler()
    for mock in writes.values():
        mock.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("call", ["create", "setup_trigger"])
async def test_org_a_key_cannot_put_a_preset_on_an_org_b_graph(
    mocker: pytest_mock.MockFixture, call: str
) -> None:
    """A preset takes its graph's organization, so the graph must be in the key's."""
    from .library import presets
    from .models import AgentPresetCreateRequest, AgentTriggerSetupRequest

    get_graph = mocker.patch(
        "backend.data.graph.get_graph", new_callable=AsyncMock, return_value=None
    )
    create = mocker.patch(
        "backend.api.features.library.db.create_preset", new_callable=AsyncMock
    )
    setup = mocker.patch(
        "backend.api.features.library.triggers.setup_triggered_preset",
        new_callable=AsyncMock,
    )
    fields = {"name": "p", "graph_id": "graph-b", "graph_version": 1}
    handler = {
        "create": lambda: presets.create_preset(
            request=AgentPresetCreateRequest(**fields), auth=_key_for(ORG_A)
        ),
        "setup_trigger": lambda: presets.setup_trigger(
            request=AgentTriggerSetupRequest(**fields, trigger_config={}),
            auth=_key_for(ORG_A),
        ),
    }[call]

    with pytest.raises(NotFoundError):
        await handler()
    assert get_graph.await_args.kwargs["organization_id"] == ORG_A
    create.assert_not_awaited()
    setup.assert_not_awaited()


@pytest.mark.asyncio
async def test_org_a_key_cannot_delete_an_org_b_folder(
    mocker: pytest_mock.MockFixture,
) -> None:
    from .library.folders import delete_folder

    mocker.patch(
        "backend.api.features.library.db.get_folder_scope",
        new_callable=AsyncMock,
        return_value=(ORG_B, None),
    )
    mocker.patch(
        "backend.api.external.v2.library.helpers.get_user_team_ids",
        new_callable=AsyncMock,
        return_value=[],
    )
    delete = mocker.patch(
        "backend.api.features.library.db.delete_folder", new_callable=AsyncMock
    )

    with pytest.raises(NotFoundError):
        await delete_folder(folder_id="f-1", auth=_key_for(ORG_A))
    delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_org_a_key_cannot_delete_an_org_b_run(
    mocker: pytest_mock.MockFixture,
) -> None:
    from .runs import delete_run

    mocker.patch(
        "backend.data.execution.get_graph_execution",
        new_callable=AsyncMock,
        return_value=_run(organization_id=ORG_B),
    )
    delete = mocker.patch(
        "backend.data.execution.delete_graph_execution", new_callable=AsyncMock
    )

    with pytest.raises(NotFoundError):
        await delete_run(run_id="run-1", auth=_key_for(ORG_A))
    delete.assert_not_awaited()


@pytest.mark.asyncio
async def test_org_a_key_cannot_see_or_delete_an_org_b_schedule(
    mocker: pytest_mock.MockFixture,
) -> None:
    """The scheduler keeps a schedule its owner made in any org, so v2 filters
    on the schedule's own org rather than trusting that listing."""
    from .schedules import delete_schedule, list_all_schedules

    scheduler = Mock(
        get_graph_execution_schedules=AsyncMock(
            return_value=[_schedule("s-a", ORG_A), _schedule("s-b", ORG_B)]
        ),
        get_graph_execution_schedule=AsyncMock(return_value=_schedule("s-b", ORG_B)),
        delete_schedule=AsyncMock(),
    )
    mocker.patch(
        "backend.api.external.v2.schedules.get_scheduler_client",
        return_value=scheduler,
    )
    mocker.patch(
        "backend.api.external.v2.schedules.get_user_team_ids",
        new_callable=AsyncMock,
        return_value=[],
    )
    mocker.patch(
        "backend.api.external.v2.schedules.visible_graph_schedules",
        new_callable=AsyncMock,
        side_effect=lambda schedules, _user_id: schedules,
    )
    mocker.patch(
        "backend.api.external.v2.models.AgentRunSchedule.from_internal",
        side_effect=lambda s: s,
    )

    listed = await list_all_schedules(graph_id=None, page=_page(), auth=_key_for(ORG_A))

    assert [s.id for s in listed.items] == ["s-a"]

    with pytest.raises(NotFoundError):
        await delete_schedule(schedule_id="s-b", auth=_key_for(ORG_A))
    scheduler.delete_schedule.assert_not_awaited()


@pytest.mark.asyncio
async def test_untagged_rows_stay_reachable(
    mocker: pytest_mock.MockFixture,
) -> None:
    """Rows created before org tagging belong to their owner, not to nobody."""
    from .library.agents import get_library_agent

    mocker.patch(
        "backend.api.features.library.db.get_library_agent",
        new_callable=AsyncMock,
        return_value=_library_agent(organization_id=None),
    )
    from_internal = mocker.patch(
        "backend.api.external.v2.models.LibraryAgent.from_internal"
    )

    await get_library_agent(agent_id="la-1", auth=_key_for(ORG_A))

    assert from_internal.call_args.args[0].organization_id is None


@pytest.mark.asyncio
async def test_preset_and_review_listing_are_scoped_to_the_key_org(
    mocker: pytest_mock.MockFixture,
) -> None:
    """These list by user id underneath, so the org has to reach the query."""
    from .library.presets import list_presets
    from .runs import list_reviews

    presets = mocker.patch(
        "backend.api.features.library.db.list_presets",
        new_callable=AsyncMock,
        return_value=Mock(presets=[], pagination=Mock(total_items=0)),
    )
    reviews = mocker.patch(
        "backend.data.human_review.get_reviews",
        new_callable=AsyncMock,
        return_value=([], Mock(total_items=0)),
    )

    await list_presets(graph_id=None, page=_page(), auth=_key_for(ORG_A))
    await list_reviews(
        run_id=None, review_status=None, page=_page(), auth=_key_for(ORG_A)
    )

    assert presets.await_args.kwargs["organization_id"] == ORG_A
    assert reviews.await_args.kwargs["organization_id"] == ORG_A


def test_every_item_handler_checks_the_tenant() -> None:
    """A handler that fetches by id must enforce the tenant on what it fetched.

    Resolving the tenant is only half of it: several lookups underneath match
    on user id alone, so a handler that skips the check reads across
    organizations. Either form counts — `in_tenant` on the row, or passing the
    org into a query that filters on it.
    """
    unchecked = [
        f"{sorted(route.methods)[0]} {route.path}"
        for route in v2_router.routes
        if isinstance(route, APIRoute)
        and "{" in route.path
        and route.endpoint.__name__ not in _ITEM_HANDLERS_WITHOUT_TENANTED_ROWS
        and not _checks_tenant(inspect.getsource(route.endpoint))
    ]
    assert not unchecked, f"item handlers that never check the tenant: {unchecked}"


def _checks_tenant(source: str) -> bool:
    return (
        "in_tenant" in source
        or "organization_id=auth.organization_id" in source
        or any(f"{helper.__name__}(" in source for helper in _TENANT_CHECKING_HELPERS)
    )


# Helpers that fetch a row by id and check its tenant before returning it.
_TENANT_CHECKING_HELPERS = [runs._assert_run_in_tenant, runs._assert_own_run_in_tenant]


def test_the_tenant_checking_helpers_check_the_tenant() -> None:
    """Each calls `in_tenant`, or another of them that does."""
    for helper in _TENANT_CHECKING_HELPERS:
        checks = ["in_tenant"] + [
            other.__name__ for other in _TENANT_CHECKING_HELPERS if other is not helper
        ]
        body = _body(helper)
        assert any(re.search(rf"\b{name}\(", body) for name in checks), helper.__name__


def _body(function) -> str:
    """The function's statements without its signature, whose name says "tenant"."""
    definition = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    assert isinstance(definition, (ast.FunctionDef, ast.AsyncFunctionDef))
    return "\n".join(ast.unparse(statement) for statement in definition.body)


# Item handlers that touch nothing an organization owns: workspace files and
# integration credentials are stored per user, and marketplace listings and
# creator profiles are public — a published listing is readable by anyone.
_ITEM_HANDLERS_WITHOUT_TENANTED_ROWS = {
    "get_file",
    "delete_file",
    "download_file",
    "delete_credential",
    "get_agent_by_version",
    "get_agent_details",
    "get_creator_details",
    "get_marketplace_listing_for_graph",
}


# ============================================================================
# Helpers
# ============================================================================


def _depends_on_tenancy(dependencies) -> bool:
    return any(
        dep.call is tenancy.require_auth or _depends_on_tenancy(dep.dependencies)
        for dep in dependencies
    )


def _key_for(organization_id: str, team_id: str | None = None) -> TenantContext:
    return TenantContext(
        user_id=USER_ID,
        scopes=list(APIKeyPermission),
        type="api_key",
        organization_id=organization_id,
        team_id=team_id,
    )


def _pinned(organization_id: str, team_id: str) -> TenantContext:
    """A key pinned to the team, as `resolve_tenant` resolves one."""
    return _key_for(organization_id, team_id).model_copy(
        update={"team_id_restriction": team_id}
    )


def _credential(
    organization_id: str | None = None, team_id_restriction: str | None = None
) -> APIAuthorizationInfo:
    return APIAuthorizationInfo(
        user_id=USER_ID,
        scopes=list(APIKeyPermission),
        type="api_key",
        created_at=datetime.now(tz=timezone.utc),
        organization_id=organization_id,
        team_id_restriction=team_id_restriction,
    )


def _mock_membership(
    mocker: pytest_mock.MockFixture,
    org_id: str,
    status: str = "ACTIVE",
    deleted_at: datetime | None = None,
) -> Mock:
    prisma = mocker.patch("backend.api.external.v2.tenancy.prisma")
    prisma.orgmember.find_unique = AsyncMock(
        return_value=Mock(status=status, Org=Mock(id=org_id, deletedAt=deleted_at))
    )
    prisma.teammember.find_unique = AsyncMock(
        return_value=Mock(status="ACTIVE", Team=Mock(orgId=org_id, archivedAt=None))
    )
    return prisma


def _page() -> PageRequest:
    return PageRequest(limit=20)


def _schedule(schedule_id: str, organization_id: str) -> Mock:
    return Mock(id=schedule_id, organization_id=organization_id)


def _library_agent(organization_id: str | None) -> Mock:
    return Mock(id="la-1", organization_id=organization_id, graph_id="g1")


def _run(organization_id: str = ORG_A) -> GraphExecutionMeta:
    return GraphExecutionMeta.model_construct(
        id="run-1",
        user_id=USER_ID,
        graph_id="graph-1",
        graph_version=1,
        preset_id=None,
        status=ExecutionStatus.QUEUED,
        started_at=None,
        ended_at=None,
        inputs={},
        credential_inputs=None,
        is_shared=False,
        share_token=None,
        stats=None,
        organization_id=organization_id,
        team_id=TEAM_A,
    )
