"""A request that waited for the organization's locks is answered by the
membership the caller has now. Someone whose role was taken away meanwhile is
told their role doesn't allow it, since they are still a member; someone
removed from the organization meanwhile is told their access is gone; and
someone whose role changed but still allows the request gets their answer,
with only what the role they have now may see.
End to end through the real app and Postgres, for each kind of check a role
reaches under the locks: the organization's own (renaming it, inviting,
listing its invitations, its avatar), a team's manager's (renaming the team,
raising an expert for it, changing the library entry of a workflow its expert
has: hiding it, its version, its settings), and a member's, in a team or at the organization's home, where only the
organization's role counts (deleting a run, listing workflows).

The role change, or the removal, is a membership change: its trigger takes
the exclusive side of the caller's org-user lock, held here until the request
is waiting for it, so the request checked the role it had and reads, under
the locks, what it has now.
"""

import asyncio
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import httpx
import pytest
from prisma.enums import OrgMemberStatus, OwnerType, ResourceVisibility
from pydantic import BaseModel

from backend.api.features.experts.team_expert_writes import (
    JOIN_FIRST,
    ROLE_REFUSES,
    TEAM_NOT_FOUND,
)
from backend.api.features.library.shared_entries import EXPERT_HAS_IT
from backend.api.request_path.conftest import (
    LOCK_HOLD,
    LOCK_WAIT,
    Account,
    Accounts,
    waiting_on,
)
from backend.data import execution as execution_db
from backend.data import graph as graph_db
from backend.data.db import prisma
from backend.data.tenancy import (
    ORG_ROLE_REFUSAL,
    TEAM_ROLE_REFUSAL,
    lock_live_team_scope,
)
from backend.util import platform_payment
from backend.util.testing import cancel_left_running

pytestmark = pytest.mark.asyncio(loop_scope="session")

# The organization's admin, who isn't in Squad; Squad's admin, a plain member of
# the organization; or a member of Squad, while its members manage its experts.
Caller = Literal["org admin", "squad admin", "squad member"]
# The team the request names: General, Squad, or none, the organization's
# home.
Where = Literal["general", "squad", "home"]
# The membership changed meanwhile: the organization's, or Squad's; or Squad's
# setting that says who manages its experts.
Membership = Literal["org", "squad", "managers"]


class Request(BaseModel):
    """A request as the web app sends it, its ids named by their part."""

    method: str
    path: str
    where: Where = "general"
    body: dict[str, Any] | None = None
    image: bool = False


class Case(BaseModel):
    caller: Caller
    request: Request
    meanwhile: tuple[Membership, dict]
    status: int
    detail: str | None = None


RENAME_ORG = Request(
    method="PATCH", path="/api/orgs/{org_id}", body={"name": "Renamed"}
)
INVITE = Request(
    method="POST",
    path="/api/orgs/{org_id}/invitations",
    body={"email": "new@example.com"},
)
LIST_INVITATIONS = Request(method="GET", path="/api/orgs/{org_id}/invitations")
UPLOAD_AVATAR = Request(method="POST", path="/api/orgs/{org_id}/avatar", image=True)
RENAME_SQUAD = Request(
    method="PATCH",
    path="/api/orgs/{org_id}/workspaces/{squad}",
    body={"name": "Renamed squad"},
)
RAISE_EXPERT = Request(
    method="POST",
    path="/api/orgs/{org_id}/workspaces/{squad}/experts/raise",
    body={"name": "Ada"},
)
HIDE_WORKFLOW = Request(
    method="PATCH",
    path="/api/library/agents/{entry_id}",
    where="squad",
    body={"is_hidden": True},
)
CHANGE_ITS_VERSION = Request(
    method="PATCH",
    path="/api/library/agents/{entry_id}",
    where="squad",
    body={"graph_version": 2},
)
SETTINGS = {"human_in_the_loop_safe_mode": False}
CHANGE_ITS_SETTINGS = Request(
    method="PATCH",
    path="/api/library/agents/{entry_id}",
    where="squad",
    body={"settings": SETTINGS},
)
# The builder's own way to the same settings.
CHANGE_SETTINGS_IN_THE_BUILDER = Request(
    method="PATCH", path="/api/graphs/{graph_id}/settings", where="squad", body=SETTINGS
)
# What whoever may edit the workflow does: their version is what its expert runs.
ACTIVATE_A_VERSION = Request(
    method="PUT",
    path="/api/graphs/{graph_id}/versions/active",
    where="squad",
    body={"active_graph_version": 2},
)
DELETE_RUN = Request(method="DELETE", path="/api/executions/{run_id}", where="squad")
LIST_WORKFLOWS = Request(method="GET", path="/api/graphs", where="home")

DEMOTED = {"isAdmin": False}
GONE = {"status": OrgMemberStatus.SUSPENDED}
STILL_ADMIN = {"isBillingManager": True}
ADMINS = {"expertManagers": "ADMINS"}

CASES: dict[str, Case] = {
    "renaming the organization, demoted": Case(
        caller="org admin",
        request=RENAME_ORG,
        meanwhile=("org", DEMOTED),
        status=403,
        detail=ORG_ROLE_REFUSAL,
    ),
    "renaming the organization, removed": Case(
        caller="org admin",
        request=RENAME_ORG,
        meanwhile=("org", GONE),
        status=403,
        detail="Organization access was revoked",
    ),
    "renaming the organization, still an admin": Case(
        caller="org admin",
        request=RENAME_ORG,
        meanwhile=("org", STILL_ADMIN),
        status=200,
    ),
    "inviting someone, demoted": Case(
        caller="org admin",
        request=INVITE,
        meanwhile=("org", DEMOTED),
        status=403,
        detail=ORG_ROLE_REFUSAL,
    ),
    "inviting someone, removed": Case(
        caller="org admin",
        request=INVITE,
        meanwhile=("org", GONE),
        status=403,
        detail="Organization admin access was revoked",
    ),
    "listing invitations, demoted": Case(
        caller="org admin",
        request=LIST_INVITATIONS,
        meanwhile=("org", DEMOTED),
        status=403,
        detail=ORG_ROLE_REFUSAL,
    ),
    "listing invitations, removed": Case(
        caller="org admin",
        request=LIST_INVITATIONS,
        meanwhile=("org", GONE),
        status=403,
        detail="Organization access is inactive",
    ),
    "listing invitations, still an admin": Case(
        caller="org admin",
        request=LIST_INVITATIONS,
        meanwhile=("org", STILL_ADMIN),
        status=200,
    ),
    "uploading the organization's avatar, demoted": Case(
        caller="org admin",
        request=UPLOAD_AVATAR,
        meanwhile=("org", DEMOTED),
        status=403,
        detail=ORG_ROLE_REFUSAL,
    ),
    "uploading the organization's avatar, removed": Case(
        caller="org admin",
        request=UPLOAD_AVATAR,
        meanwhile=("org", GONE),
        status=403,
        detail="Organization access was revoked",
    ),
    "renaming Squad, demoted in Squad": Case(
        caller="squad admin",
        request=RENAME_SQUAD,
        meanwhile=("squad", DEMOTED),
        status=403,
        detail=TEAM_ROLE_REFUSAL,
    ),
    "renaming Squad, out of Squad": Case(
        caller="squad admin",
        request=RENAME_SQUAD,
        meanwhile=("squad", GONE),
        status=403,
        detail=ORG_ROLE_REFUSAL,
    ),
    "renaming Squad, removed": Case(
        caller="squad admin",
        request=RENAME_SQUAD,
        meanwhile=("org", GONE),
        status=403,
        detail="Workspace management access was revoked",
    ),
    "renaming Squad, still Squad's admin": Case(
        caller="squad admin",
        request=RENAME_SQUAD,
        meanwhile=("squad", STILL_ADMIN),
        status=200,
    ),
    "renaming Squad as the organization's admin, demoted": Case(
        caller="org admin",
        request=RENAME_SQUAD,
        meanwhile=("org", DEMOTED),
        status=403,
        detail=ORG_ROLE_REFUSAL,
    ),
    "raising an expert for Squad, demoted in Squad": Case(
        caller="squad admin",
        request=RAISE_EXPERT,
        meanwhile=("squad", DEMOTED),
        status=403,
        detail=ROLE_REFUSES,
    ),
    "raising an expert for Squad, out of Squad": Case(
        caller="squad admin",
        request=RAISE_EXPERT,
        meanwhile=("squad", GONE),
        status=403,
        detail=JOIN_FIRST,
    ),
    "raising an expert for Squad, removed": Case(
        caller="squad admin",
        request=RAISE_EXPERT,
        meanwhile=("org", GONE),
        status=404,
        detail=TEAM_NOT_FOUND,
    ),
    "raising an expert for Squad, still Squad's admin": Case(
        caller="squad admin",
        request=RAISE_EXPERT,
        meanwhile=("squad", STILL_ADMIN),
        status=200,
    ),
    "hiding a workflow Squad's expert has, demoted in Squad": Case(
        caller="squad admin",
        request=HIDE_WORKFLOW,
        meanwhile=("squad", DEMOTED),
        status=403,
        detail=EXPERT_HAS_IT,
    ),
    "hiding a workflow Squad's expert has, still Squad's admin": Case(
        caller="squad admin",
        request=HIDE_WORKFLOW,
        meanwhile=("squad", STILL_ADMIN),
        status=200,
    ),
    **{
        f"{what}, {who} {now}": Case(
            caller=caller,
            request=request,
            meanwhile=meanwhile,
            status=status,
            detail=EXPERT_HAS_IT if status == 403 else None,
        )
        for what, request in {
            "changing the version of a workflow Squad's expert has": CHANGE_ITS_VERSION,
            "changing its settings": CHANGE_ITS_SETTINGS,
            "changing its settings in the builder": CHANGE_SETTINGS_IN_THE_BUILDER,
        }.items()
        for who, caller, now, meanwhile, status in (
            ("an admin", "squad admin", "demoted", ("squad", DEMOTED), 403),
            ("an admin", "squad admin", "still one", ("squad", STILL_ADMIN), 200),
            ("a member", "squad member", "no manager now", ("managers", ADMINS), 403),
        )
    },
    "activating a version of the team's workflow, out of Squad": Case(
        caller="squad member",
        request=ACTIVATE_A_VERSION,
        meanwhile=("squad", GONE),
        status=403,
    ),
    "activating a version of the team's workflow, still in Squad": Case(
        caller="squad member",
        request=ACTIVATE_A_VERSION,
        meanwhile=("squad", STILL_ADMIN),
        status=200,
    ),
    "deleting their run in Squad, demoted in Squad": Case(
        caller="squad admin",
        request=DELETE_RUN,
        meanwhile=("squad", DEMOTED),
        status=403,
        detail=TEAM_ROLE_REFUSAL,
    ),
    "deleting their run in Squad, removed": Case(
        caller="squad admin",
        request=DELETE_RUN,
        meanwhile=("org", GONE),
        status=403,
        detail="Resource scope is inactive",
    ),
    "deleting their run in Squad, still Squad's admin": Case(
        caller="squad admin",
        request=DELETE_RUN,
        meanwhile=("squad", STILL_ADMIN),
        status=204,
    ),
    "listing workflows at the organization's home, demoted": Case(
        caller="org admin",
        request=LIST_WORKFLOWS,
        meanwhile=("org", DEMOTED),
        status=200,
    ),
    "listing workflows at the organization's home, removed": Case(
        caller="org admin",
        request=LIST_WORKFLOWS,
        meanwhile=("org", GONE),
        status=403,
        detail="Resource scope is inactive",
    ),
}

# Read by no check that refuses: the route checks the caller first.
_IMAGE = b"\x89PNG\r\n\x1a\n"


class Scene(BaseModel):
    """The caller, the organization, its teams and the caller's run."""

    caller: Account
    org_id: str
    general: str
    squad: str
    run_id: str = ""
    entry_id: str = ""
    graph_id: str = ""


@pytest.mark.parametrize("case", list(CASES))
async def test_a_request_that_waited_for_the_locks_is_answered_by_the_membership_now(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    expected = CASES[case]
    scene = await _scene(accounts, expected)

    response = await _answer_after(api, scene, expected.request, expected.meanwhile)

    assert response.status_code == expected.status, response.text
    if expected.detail is not None:
        assert response.json()["detail"] == expected.detail, response.text
    if scene.entry_id:
        entry = await prisma.libraryagent.find_unique_or_raise(
            where={"id": scene.entry_id}
        )
        if expected.request in (CHANGE_ITS_VERSION, ACTIVATE_A_VERSION):
            assert entry.agentGraphVersion == (2 if expected.status == 200 else 1)
        elif expected.request != HIDE_WORKFLOW:
            changed = "human_in_the_loop_safe_mode" in str(entry.settings)
            assert changed == (expected.status == 200)
    raised = await prisma.expert.count(where={"teamId": scene.squad, "name": "Ada"})
    assert raised == (expected.request == RAISE_EXPERT and expected.status == 200)


@pytest.mark.parametrize("meanwhile", ["demoted", "still an admin"])
async def test_the_plan_shows_what_the_role_the_caller_has_now_may_see(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    meanwhile: Literal["demoted", "still an admin"],
) -> None:
    """An admin made a plain member while their request waited still reads the
    plan, as members do, without the seats and coming last day an admin sees."""
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(
        platform_payment.settings.config, "enable_platform_payment", True
    )
    request = Request(method="GET", path="/api/orgs/{org_id}/plan")
    case = Case(
        caller="org admin",
        request=request,
        meanwhile=("org", DEMOTED if meanwhile == "demoted" else STILL_ADMIN),
        status=200,
    )
    scene = await _scene(accounts, case)
    ends_at = datetime.now(timezone.utc) + timedelta(days=60)
    await prisma.organizationsubscription.create(
        data={
            "organizationId": scene.org_id,
            "planTier": "BUSINESS",
            "status": "active",
            "seats": 6,
            "endsAt": ends_at,
        }
    )

    response = await _answer_after(api, scene, request, case.meanwhile)

    assert response.status_code == 200, response.text
    plan = response.json()
    assert (plan["state"], plan["tier"]) == ("active", "BUSINESS")
    # The owner and the caller.
    seats = (plan["can_renew"], plan["seats"], plan["seats_in_use"])
    dates = (plan["ends_at"] is None, plan["full_access_until"] is None)
    if meanwhile == "demoted":
        assert (seats, dates) == ((False, None, None), (True, True))
    else:
        assert (seats, dates) == ((True, 6, 2), (False, False))


async def _answer_after(
    api: httpx.AsyncClient,
    scene: Scene,
    request: Request,
    meanwhile: tuple[Membership, dict],
) -> httpx.Response:
    """The answer to *request*, whose caller's membership is changed as
    *meanwhile* says after their old role let it in and before its check under
    the locks."""
    kind, data = meanwhile
    changed, commit = asyncio.Event(), asyncio.Event()

    async def change_the_membership() -> None:
        async with prisma.tx(timeout=LOCK_HOLD) as tx:
            if kind == "org":
                await tx.orgmember.update(
                    where={
                        "orgId_userId": {
                            "orgId": scene.org_id,
                            "userId": scene.caller.user_id,
                        }
                    },
                    data=data,
                )
            elif kind == "managers":
                await lock_live_team_scope(tx, scene.squad)
                await tx.team.update(where={"id": scene.squad}, data=data)
            else:
                await tx.teammember.update(
                    where={
                        "teamId_userId": {
                            "teamId": scene.squad,
                            "userId": scene.caller.user_id,
                        }
                    },
                    data=data,
                )
            changed.set()
            await commit.wait()

    changing = asyncio.create_task(change_the_membership())
    sent: asyncio.Task[httpx.Response] | None = None
    try:
        async with asyncio.timeout(LOCK_WAIT):
            await changed.wait()
        sent = asyncio.create_task(_send(api, scene, request))
        await waiting_on(
            [
                f"tenancy:org-user:{scene.org_id}:{scene.caller.user_id}",
                f"tenancy:team:{scene.squad}",
            ]
        )
        commit.set()
        await changing
        async with asyncio.timeout(LOCK_WAIT):
            return await sent
    finally:
        commit.set()
        try:
            await changing
        finally:
            # A request the test stopped waiting for ends with the test.
            if sent is not None:
                await cancel_left_running(sent)


async def _scene(accounts: Accounts, case: Case) -> Scene:
    owner, caller = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(caller, org_id, general)
    squad = await accounts.team(org_id, owner)
    if case.caller == "org admin":
        await prisma.orgmember.update(
            where={"orgId_userId": {"orgId": org_id, "userId": caller.user_id}},
            data={"isAdmin": True},
        )
    else:
        await prisma.teammember.create(
            data={
                "teamId": squad,
                "userId": caller.user_id,
                "status": "ACTIVE",
                "isAdmin": case.caller == "squad admin",
            }
        )
    if case.caller == "squad member":
        await prisma.team.update(
            where={"id": squad}, data={"expertManagers": "MEMBERS"}
        )
    scene = Scene(caller=caller, org_id=org_id, general=general, squad=squad)
    if "{run_id}" in case.request.path:
        scene.run_id = await _run(accounts, caller, org_id, squad)
    if "{entry_id}" in case.request.path or "{graph_id}" in case.request.path:
        scene.entry_id, scene.graph_id = await _experts_workflow(
            accounts, owner, org_id, squad
        )
    return scene


async def _experts_workflow(
    accounts: Accounts, maker: Account, org_id: str, team_id: str
) -> tuple[str, str]:
    """The team's library entry for a workflow one of its experts has, on the
    first of its two versions, and the workflow."""
    workflow = await accounts.workflow(maker, org_id, team_id)
    # Saving a workflow in a team makes the team's entry only.
    await prisma.libraryagent.delete(where={"id": workflow.library_agent_id})
    newer = graph_db.Graph(
        id=workflow.graph_id,
        version=2,
        is_active=False,
        name="Request path",
        description="",
    )
    await graph_db.create_graph(
        graph_db.make_graph_model(newer, maker.user_id),
        maker.user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    place = {"organizationId": org_id, "teamId": team_id}
    entry = await prisma.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": workflow.graph_id,
            "agentGraphVersion": 1,
            **place,
        }
    )
    await prisma.expert.create(
        data={
            "name": "Bo",
            "role": "",
            "identity": "You are Bo.",
            "ownerType": OwnerType.TEAM,
            "visibility": ResourceVisibility.TEAM,
            "Workflows": {"create": [{"libraryAgentId": entry.id}]},
            **place,
        }
    )
    return entry.id, workflow.graph_id


async def _run(accounts: Accounts, caller: Account, org_id: str, team_id: str) -> str:
    """A run of *caller*'s, of a workflow of theirs in *team_id*."""
    workflow = await accounts.workflow(caller, org_id, team_id)
    run = await execution_db.create_graph_execution(
        graph_id=workflow.graph_id,
        graph_version=1,
        starting_nodes_input=[],
        inputs={},
        user_id=caller.user_id,
        organization_id=org_id,
        team_id=team_id,
    )
    return run.id


async def _send(
    api: httpx.AsyncClient, scene: Scene, request: Request
) -> httpx.Response:
    caller = scene.caller
    headers = {
        "general": caller.headers(scene.org_id, scene.general),
        "squad": caller.headers(scene.org_id, scene.squad),
        "home": {**caller.signed_in(), "X-Org-Id": scene.org_id},
    }[request.where]
    path = request.path.format(
        org_id=scene.org_id,
        squad=scene.squad,
        run_id=scene.run_id,
        entry_id=scene.entry_id,
        graph_id=scene.graph_id,
    )
    if request.image:
        return await api.request(
            request.method,
            path,
            files={"file": ("avatar.png", _IMAGE, "image/png")},
            headers=headers,
        )
    return await api.request(request.method, path, json=request.body, headers=headers)
