"""What the web app hears about the organization a browser had open the last
time, from an account that has organizations switched off.

Somebody removed from their only organization has them off, so the app asks
for that organization by name (``GET /api/orgs/{id}``) and tells the person
what the answer says. That rests on an order: whether they are in it is
answered before whether they may use organizations. The other way round,
somebody who was removed and somebody who is still in it would hear the same.
"""

import httpx
import pytest
from autogpt_libs.auth.dependencies import (
    NOT_AN_ACTIVE_MEMBER_DETAIL,
    ORGANIZATION_DELETED_DETAIL,
)

from backend.api.features.orgs import db as orgs_db
from backend.api.features.orgs.rollout import COLLABORATION_REFUSED
from backend.api.request_path.conftest import Accounts

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.mark.parametrize(
    "happened, says",
    [
        ("nothing", COLLABORATION_REFUSED),
        ("removed", NOT_AN_ACTIVE_MEMBER_DETAIL),
        ("deleted", ORGANIZATION_DELETED_DETAIL),
    ],
    ids=["still in it", "removed", "deleted"],
)
async def test_with_organizations_off_the_answer_says_whether_they_are_in_it(
    api: httpx.AsyncClient, accounts: Accounts, happened: str, says: str
):
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    if happened == "removed":
        await orgs_db.start_org_member_removal(org_id, member.user_id, owner.user_id)
        await orgs_db.finalize_org_member_removal(org_id, member.user_id, owner.user_id)
    if happened == "deleted":
        await orgs_db.delete_org(org_id, owner.user_id)

    # As the web app asks: naming the organization, and no team.
    answer = await api.get(
        f"/api/orgs/{org_id}",
        headers={**member.signed_in(), "X-Org-Id": org_id, "X-Team-Id": ""},
    )

    assert (answer.status_code, answer.json()["detail"]) == (403, says)
