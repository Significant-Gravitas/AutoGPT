"""Erasing an account ends the invitations it sent and nobody has answered, as removing
the member does, through the real routes and Postgres."""

from unittest.mock import AsyncMock

import httpx
import pytest

from backend.api.request_path.conftest import Account, Accounts
from backend.data.account_erasure import database
from backend.data.account_erasure.testing import erase_account_rows
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.mark.parametrize("way", ["erased", "removed"])
async def test_an_invitation_ends_with_its_sender(
    api: httpx.AsyncClient,
    accounts: Accounts,
    no_schedules: None,
    monkeypatch: pytest.MonkeyPatch,
    way: str,
) -> None:
    # Outside the database, and only for an id that is a UUID, as these aren't.
    monkeypatch.setattr(database, "delete_skills_cache", AsyncMock(return_value=0))
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner, admin, joined, asked, other = [await accounts.personal() for _ in range(5)]
    org_id, general = await accounts.team_org(owner)
    await accounts.join(admin, org_id, general)
    await prisma.orgmember.update_many(
        where={"orgId": org_id, "userId": admin.user_id}, data={"isAdmin": True}
    )
    path = f"/api/orgs/{org_id}/invitations"

    async def invite(sender: Account, guest: Account) -> str:
        """The token its link carries."""
        account = await prisma.user.find_unique_or_raise(where={"id": guest.user_id})
        sent = await api.post(
            path,
            json={"email": account.email},
            headers=sender.headers(org_id, general),
        )
        assert sent.status_code == 200, sent.text
        return sent.json()["token"]

    async def accept(token: str, guest: Account) -> int:
        answer = await api.post(
            f"/api/invitations/{token}/accept", headers=guest.signed_in()
        )
        return answer.status_code

    accepted = await invite(admin, joined)
    assert await accept(accepted, joined) == 200
    from_admin, from_owner = await invite(admin, asked), await invite(owner, other)

    if way == "erased":
        await erase_account_rows(admin.user_id)
    else:
        removed = await api.delete(
            f"/api/orgs/{org_id}/members/{admin.user_id}",
            headers=owner.headers(org_id, general),
        )
        assert removed.is_success, removed.text

    waiting = await api.get(path, headers=owner.headers(org_id, general))
    assert [row["team_ids"] for row in waiting.json()] == [[]]
    assert await accept(from_admin, asked) in (400, 404)
    assert await accept(from_owner, other) == 200
    members = await prisma.orgmember.find_many(where={"orgId": org_id})
    assert {member.userId for member in members} == {
        owner.user_id,
        joined.user_id,
        other.user_id,
    }
