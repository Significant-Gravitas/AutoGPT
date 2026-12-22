"""The request context is one read: the caller's membership with its org, and
the team the request names (else the org's default team) with the caller's
membership in it. A named team the caller can't act in is still refused, never
widened to the org's home; here against Postgres, where those rules are the
read's own filters."""

from datetime import datetime, timezone

import httpx
import pytest
from autogpt_libs.auth.dependencies import default_team_membership
from prisma.enums import OrgMemberStatus

from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

REFUSED = "User is not an active member of this workspace"


async def _archived_team(accounts: Accounts, me: Account) -> dict[str, str]:
    team_id = await accounts.team(me.org_id, me)
    await prisma.team.update(
        where={"id": team_id}, data={"archivedAt": "2026-12-01T00:00:00Z"}
    )
    return {"team_id": team_id}


async def _suspended_membership(accounts: Accounts, me: Account) -> dict[str, str]:
    team_id = await accounts.team(me.org_id, me)
    await prisma.teammember.update(
        where={"teamId_userId": {"teamId": team_id, "userId": me.user_id}},
        data={"status": OrgMemberStatus.SUSPENDED},
    )
    return {"team_id": team_id}


async def _another_orgs_team(accounts: Accounts, me: Account) -> dict[str, str]:
    owner = await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(me, org_id, team_id)
    return {"team_id": team_id}


@pytest.mark.parametrize(
    "named",
    [_archived_team, _suspended_membership, _another_orgs_team],
    ids=["an archived team", "a suspended membership", "another org's team"],
)
async def test_a_named_team_the_caller_cant_act_in_is_refused(
    api: httpx.AsyncClient, accounts: Accounts, named
):
    me = await accounts.personal()

    response = await api.get(
        "/api/library/agents", headers=me.headers(**await named(accounts, me))
    )

    assert response.status_code == 403, response.text
    assert response.json()["detail"] == REFUSED


async def test_a_named_team_the_caller_acts_in_is_served(
    api: httpx.AsyncClient, accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """With organizations on, so the rollout check lets a team other than
    the default one through. What is read is that team's, not the default
    team's."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    me = await accounts.personal()
    team_id = await accounts.team(me.org_id, me)
    in_the_team = await accounts.workflow(me, team_id=team_id)
    await accounts.workflow(me)

    response = await api.get("/api/library/agents", headers=me.headers(team_id=team_id))

    assert response.status_code == 200, response.text
    listed = [agent["graph_id"] for agent in response.json()["agents"]]
    assert listed == [in_the_team.graph_id]


async def test_both_default_team_pickers_take_the_team_made_first(
    api: httpx.AsyncClient, accounts: Accounts
):
    """The request context picks a personal org's default team from what it
    reads with the membership; the backend's hand-built contexts pick it with
    `default_team_membership`. With two live default teams, both take the one
    made first, as the database puts the org's rows there and
    `get_user_default_team` reads it: here the one added second, which the
    caller joined last."""
    me = await accounts.personal()
    made_first = await prisma.team.create(
        data={
            "name": "Made first",
            "orgId": me.org_id,
            "isDefault": True,
            "createdAt": datetime(2020, 1, 1, tzinfo=timezone.utc),
        }
    )
    await prisma.teammember.create(
        data={"teamId": made_first.id, "userId": me.user_id, "status": "ACTIVE"}
    )
    in_first = await accounts.workflow(me, team_id=made_first.id)
    await accounts.workflow(me)

    picked = await default_team_membership(me.user_id, me.org_id)
    response = await api.get(
        "/api/library/agents", headers={**me.signed_in(), "X-Org-Id": me.org_id}
    )

    assert picked is not None and picked.teamId == made_first.id
    assert response.status_code == 200, response.text
    listed = [agent["graph_id"] for agent in response.json()["agents"]]
    assert listed == [in_first.graph_id]
