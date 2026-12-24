"""Override session-scoped fixtures for org tests.

Org tests mock at the Prisma boundary and don't need the full test server
or its graph cleanup hook.
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock

import pytest
from autogpt_libs.auth.models import RequestContext


@pytest.fixture(autouse=True)
def org_collaboration_rollout_enabled(monkeypatch):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest.fixture(scope="session")
def server():
    """No-op — org tests don't need the full backend server."""
    yield None


@pytest.fixture(autouse=True)
def mock_live_tenancy_boundaries(mocker, request):
    live_ctx = RequestContext(
        user_id="user-owner-1",
        org_id="org-aaa",
        team_id=None,
        is_org_owner=True,
        is_org_admin=True,
        is_org_billing_manager=True,
        is_team_admin=True,
        is_team_billing_manager=True,
        seat_status="ACTIVE",
    )

    @asynccontextmanager
    async def allowed(*_args, **_kwargs):
        yield True

    @asynccontextmanager
    async def context(*_args, **_kwargs):
        yield live_ctx

    mocker.patch("backend.api.live_auth.live_org_permission_barrier", allowed)
    mocker.patch(
        "backend.api.features.orgs.routes.live_org_permission_barrier", allowed
    )
    mocker.patch("backend.api.features.orgs.routes.live_org_context_barrier", context)
    mocker.patch(
        "backend.api.features.orgs.grant_routes.live_org_context_barrier", context
    )
    mocker.patch(
        "backend.api.features.orgs.grant_db.agent_graph_attachment_mutation_barrier",
        allowed,
    )
    mocker.patch("backend.data.graph.agent_graph_attachment_barriers", allowed)
    mocker.patch(
        "backend.data.graph.validate_graph_execution_permissions",
        new=AsyncMock(),
    )
    mocker.patch("backend.data.execution.live_resource_access_barrier", allowed)
    mocker.patch("backend.data.execution.agent_graph_attachment_barrier", allowed)
    mocker.patch(
        "backend.api.features.library.db.live_resource_access_barrier", allowed
    )
    mocker.patch(
        "backend.api.features.library.db.agent_graph_attachment_barrier", allowed
    )
    mocker.patch("backend.api.features.library.db.agent_graph_view_barrier", allowed)
    mocker.patch(
        "backend.api.features.store.db.agent_graph_attachment_barriers", allowed
    )
    mocker.patch(
        "backend.api.features.store.db.live_agent_graph_access_barrier", allowed
    )

    cls_name = request.node.cls.__name__ if request.node.cls is not None else ""
    live_team_classes = {
        "TestTeamListVisibility",
        "TestTeamMembersVisibility",
    }
    if cls_name not in live_team_classes:
        mocker.patch(
            "backend.api.features.orgs.team_routes.live_org_context_barrier",
            context,
        )
        mocker.patch(
            "backend.api.features.orgs.team_db.lock_live_org_permission_scope",
            new=AsyncMock(return_value=live_ctx),
        )
        mocker.patch(
            "backend.api.features.orgs.team_db.lock_live_org_or_team_permission_scope",
            new=AsyncMock(return_value=live_ctx),
        )

    mocker.patch(
        "backend.api.features.orgs.db.lock_live_org_permission_scope",
        new=AsyncMock(return_value=live_ctx),
    )
    mocker.patch(
        "backend.api.features.orgs.db.lock_live_org_scope",
        new=AsyncMock(),
    )
    mocker.patch(
        "backend.api.features.orgs.invitation_routes.lock_live_org_permission_scope",
        new=AsyncMock(return_value=live_ctx),
    )


@pytest.fixture(autouse=True)
def seats_and_invitation_rates_unchecked(mocker, request):
    """Invitations aren't counted against seats or rate-limited unless a test
    asks (``real_seat_checks``): both read the database or Redis, which these
    Prisma-mocked tests don't have."""
    if request.node.get_closest_marker("real_seat_checks"):
        return
    mocker.patch(
        "backend.api.features.orgs.invitation_routes.assert_free_seat",
        new=AsyncMock(),
    )
    mocker.patch(
        "backend.api.features.orgs.invitation_routes.check_invitation_rate",
        new=AsyncMock(),
    )


@pytest.fixture(autouse=True)
def invitation_emails_not_sent(mocker):
    """Creating or resending an invitation emails it and refreshes the
    invitee's cached access, through the notification service and Redis,
    which these tests don't have. A test about the email patches the send
    itself."""
    mocker.patch(
        "backend.api.features.orgs.invitation_routes.send_invitation_email",
        new=AsyncMock(return_value=False),
    )
    mocker.patch(
        "backend.api.features.orgs.invitation_routes.forget_org_access_best_effort",
        new=AsyncMock(return_value=True),
    )
