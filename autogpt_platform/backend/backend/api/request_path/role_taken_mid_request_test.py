"""An organization change refused under the organization's locks says why: an
admin whose role was taken away while their change waited for the locks is
told their role doesn't allow it, since they are still a member; one removed
from the organization meanwhile is told their access was revoked. End to end
through the real app and Postgres.

The role change, or the removal, is a membership change: its trigger takes
the exclusive side of the admin's org-user lock, held here until the request
is waiting for it, so the request checked the role it had and reads, under
the locks, what it has now.
"""

import asyncio

import httpx
import pytest
from prisma.enums import OrgMemberStatus

from backend.api.request_path.conftest import (
    LOCK_HOLD,
    LOCK_WAIT,
    Accounts,
    waiting_on,
)
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

CHANGES = {
    "renaming the organization": ("PATCH", "/api/orgs/{org_id}", {"name": "Renamed"}),
    "inviting someone": (
        "POST",
        "/api/orgs/{org_id}/invitations",
        {"email": "new@example.com"},
    ),
}


@pytest.mark.parametrize("change", list(CHANGES))
@pytest.mark.parametrize(
    "meanwhile, told",
    [
        ({"isAdmin": False}, "Your role in this organization doesn't allow this."),
        ({"status": OrgMemberStatus.SUSPENDED}, "access was revoked"),
    ],
    ids=["demoted", "removed"],
)
async def test_a_change_refused_under_the_locks_says_whether_the_role_or_access(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
    meanwhile: dict,
    told: str,
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, admin = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(admin, org_id, general)
    membership = {"orgId_userId": {"orgId": org_id, "userId": admin.user_id}}
    await prisma.orgmember.update(where=membership, data={"isAdmin": True})
    method, path, body = CHANGES[change]
    changed, commit = asyncio.Event(), asyncio.Event()

    async def take_away() -> None:
        async with prisma.tx(timeout=LOCK_HOLD) as tx:
            await tx.orgmember.update(where=membership, data=meanwhile)
            changed.set()
            await commit.wait()

    taking = asyncio.create_task(take_away())
    try:
        async with asyncio.timeout(LOCK_WAIT):
            await changed.wait()
        request = asyncio.create_task(
            api.request(
                method,
                path.format(org_id=org_id),
                json=body,
                headers=admin.headers(org_id, general),
            )
        )
        try:
            await waiting_on([f"tenancy:org-user:{org_id}:{admin.user_id}"])
        finally:
            commit.set()
            await taking
            async with asyncio.timeout(LOCK_WAIT):
                response = await request
    finally:
        commit.set()
        await taking

    assert response.status_code == 403, response.text
    assert told in response.json()["detail"], response.text
