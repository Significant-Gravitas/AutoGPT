"""What an organization action refused under its live check says: that access
was revoked when the caller's membership is gone, and that their role doesn't
allow it when they are still a member whose role lacks the action.

The live check reads the caller's membership once, under the organization's
locks (`tenancy.lock_live_org_permission_scope`, `live_org_context_barrier`);
these tests stand in for that read.
"""

import re
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction
from fastapi import HTTPException

from backend.api.features.orgs import db as org_db
from backend.api.features.orgs import invitation_routes, team_routes
from backend.data import tenancy
from backend.data.tenancy import ORG_ROLE_REFUSAL
from backend.util.exceptions import NotAuthorizedError


def _ctx(*, owner: bool = False) -> RequestContext:
    return RequestContext(
        user_id="user-1",
        org_id="org-1",
        team_id=None,
        is_org_owner=owner,
        is_org_admin=owner,
        is_org_billing_manager=False,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


@pytest.fixture
def live_membership(mocker) -> AsyncMock:
    """The real lock-and-check, with its locks and its one read of the
    caller's live membership stood in for: a plain member unless a test says
    otherwise."""
    for module in (org_db, invitation_routes):
        mocker.patch.object(
            module,
            "lock_live_org_permission_scope",
            tenancy.lock_live_org_permission_scope,
        )
    mocker.patch.object(tenancy, "lock_live_org_membership_scopes", AsyncMock())
    return mocker.patch.object(
        tenancy, "_get_live_context", AsyncMock(return_value=_ctx())
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "live_ctx, refusal",
    [(None, "Organization access was revoked"), (_ctx(), ORG_ROLE_REFUSAL)],
    ids=["membership-gone", "role-lacks-it"],
)
async def test_an_org_change_says_whether_access_or_the_role_refused(
    live_membership: AsyncMock, live_ctx: RequestContext | None, refusal: str
):
    live_membership.return_value = live_ctx

    with pytest.raises(NotAuthorizedError, match=f"^{re.escape(refusal)}$"):
        await org_db._lock_authorized_org_action(
            MagicMock(), "org-1", "user-1", OrgAction.RENAME_ORG
        )

    # One read of the membership answers both.
    live_membership.assert_awaited_once()


@pytest.mark.asyncio
async def test_an_org_change_by_a_role_that_allows_it_goes_ahead(
    live_membership: AsyncMock,
):
    live_membership.return_value = _ctx(owner=True)

    actor = await org_db._lock_authorized_org_action(
        MagicMock(), "org-1", "user-1", OrgAction.RENAME_ORG
    )

    assert actor == _ctx(owner=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "live_ctx, refusal",
    [(None, "Organization admin access was revoked"), (_ctx(), ORG_ROLE_REFUSAL)],
    ids=["membership-gone", "role-lacks-it"],
)
async def test_an_invitation_says_whether_access_or_the_role_refused(
    live_membership: AsyncMock, live_ctx: RequestContext | None, refusal: str
):
    """Inviting takes managing members, which a plain member lacks."""
    live_membership.return_value = live_ctx

    with pytest.raises((HTTPException, NotAuthorizedError)) as refused:
        await invitation_routes._lock_invitation_admin(MagicMock(), "org-1", "user-1")

    error = refused.value
    detail = error.detail if isinstance(error, HTTPException) else str(error)
    assert detail == refusal


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "live_ctx, refusal",
    [(None, "Organization access was revoked"), (_ctx(), ORG_ROLE_REFUSAL)],
    ids=["membership-gone", "role-lacks-it"],
)
async def test_a_team_route_says_whether_access_or_the_role_refused(
    mocker, live_ctx: RequestContext | None, refusal: str
):
    @asynccontextmanager
    async def barrier(*_args, **_kwargs):
        yield live_ctx

    mocker.patch.object(team_routes, "live_org_context_barrier", barrier)

    with pytest.raises(HTTPException) as refused:
        async with team_routes._live_org_view(
            _ctx(owner=True), "org-1", OrgAction.MANAGE_MEMBERS
        ):
            pass

    assert (refused.value.status_code, refused.value.detail) == (403, refusal)
