"""Which member an organization's member list calls you, end to end through the
real app and Postgres: the person the request is for, also while staff act as
them, and nobody else.
"""

import httpx
import pytest
from autogpt_libs.auth.dependencies import (
    IMPERSONATION_HEADER_NAME,
    get_unbanned_jwt_payload,
)

from backend.api.request_path.conftest import Account, Accounts
from backend.api.rest_api import app

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


async def test_each_member_is_you_only_to_themselves(
    api: httpx.AsyncClient, accounts: Accounts
) -> None:
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(member, org_id, general)
    people = {owner.user_id, member.user_id}

    for reader in (owner, member):
        headers = reader.headers(org_id, general)
        assert await _you(api, org_id, headers) == (people, [reader.user_id])

    # Whoever changes a role is told of somebody else.
    changed = await api.patch(
        f"/api/orgs/{org_id}/members/{member.user_id}",
        json={"is_admin": True},
        headers=owner.headers(org_id, general),
    )
    assert changed.status_code == 200, changed.text
    assert (changed.json()["user_id"], changed.json()["is_you"]) == (
        member.user_id,
        False,
    )


async def test_staff_acting_as_a_member_read_that_member_as_you(
    api: httpx.AsyncClient, accounts: Accounts
) -> None:
    owner, member = await accounts.personal(), await accounts.personal()
    staff = await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    # Also in it themselves, and still not the one the request is for.
    for person in (member, staff):
        await accounts.join(person, org_id, general)
    # The `api` fixture puts the overrides back.
    app.dependency_overrides[get_unbanned_jwt_payload] = lambda: _admin(staff)

    acting = {
        **staff.headers(org_id, general),
        IMPERSONATION_HEADER_NAME: member.user_id,
    }

    _, you = await _you(api, org_id, acting)
    assert you == [member.user_id]


def _admin(person: Account) -> dict[str, str]:
    return {
        "sub": person.user_id,
        "role": "admin",
        "email": f"{person.user_id}@example.com",
    }


async def _you(
    api: httpx.AsyncClient, org_id: str, headers: dict[str, str]
) -> tuple[set[str], list[str]]:
    """Everybody in the list, and whom it calls you."""
    listed = await api.get(f"/api/orgs/{org_id}/members", headers=headers)
    assert listed.status_code == 200, listed.text
    members = listed.json()
    return (
        {member["user_id"] for member in members},
        [member["user_id"] for member in members if member["is_you"]],
    )
