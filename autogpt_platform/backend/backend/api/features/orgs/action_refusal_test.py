"""What a team route refused under its live check says: that access was
revoked when the caller's membership is gone, and that their role doesn't
allow it when they are still a member whose role lacks the action.

The live check reads the caller's membership once, under the organization's
locks (`live_org_context_barrier`); this test stands in for that read. Only a
role without the organization's view actions reaches the role refusal here,
so no request can once every member holds them. The organization changes and
invitations, which a role taken away mid-request reaches, are tested end to
end in ``api/request_path/role_taken_mid_request_test.py``.
"""

from contextlib import asynccontextmanager

import pytest
from autogpt_libs.auth.models import RequestContext
from autogpt_libs.auth.permissions import OrgAction
from fastapi import HTTPException

from backend.api.features.orgs import team_routes
from backend.data.tenancy import ORG_ROLE_REFUSAL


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
