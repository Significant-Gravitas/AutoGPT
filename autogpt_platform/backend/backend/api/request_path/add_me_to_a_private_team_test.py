"""An organization's owner and admins add themselves to a private team they look into,
end to end through the real app: as a plain member, on record, and for the team to
see. Nobody else does."""

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

RECORDED = "TEAM_JOINED_BY_ORGANIZATION_ADMIN"


class Scene(BaseModel):
    owner: Account
    admin: Account
    lead: Account
    member: Account
    billing_manager: Account
    outsider: Account
    org_id: str
    general: str
    private: str
    open: str

    def person(self, name: str) -> Account:
        return getattr(self, name)

    def headers(self, person: Account) -> dict[str, str]:
        return person.headers(self.org_id, self.general)

    def path(self, team: str, action: str) -> str:
        return f"/api/orgs/{self.org_id}/workspaces/{team}/{action}"


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts) -> Scene:
    owner, admin, lead, member, billing, outsider = [
        await accounts.personal() for _ in range(6)
    ]
    org_id, general = await accounts.team_org(owner)
    for person in (admin, lead, member, billing):
        await accounts.join(person, org_id, general)
    await prisma.orgmember.update_many(
        where={"orgId": org_id, "userId": admin.user_id}, data={"isAdmin": True}
    )
    await prisma.orgmember.update_many(
        where={"orgId": org_id, "userId": billing.user_id},
        data={"isBillingManager": True},
    )
    private, open_team = [await accounts.team(org_id, lead) for _ in range(2)]
    await prisma.team.update(where={"id": private}, data={"joinPolicy": "PRIVATE"})
    await prisma.teammember.update_many(
        where={"teamId": private, "userId": lead.user_id}, data={"isAdmin": True}
    )
    return Scene(
        owner=owner,
        admin=admin,
        lead=lead,
        member=member,
        billing_manager=billing,
        outsider=outsider,
        org_id=org_id,
        general=general,
        private=private,
        open=open_team,
    )


@pytest.mark.parametrize("name", ["owner", "admin"])
async def test_its_owner_and_admins_add_themselves_on_record_for_the_team_to_see(
    api: httpx.AsyncClient, scene: Scene, name: str
) -> None:
    person = scene.person(name)

    for _ in range(2):  # The second one changes nothing.
        joined = await _join(api, scene, scene.private, person)
        assert joined.status_code == 200, joined.text
        assert joined.json()["is_member"] is True

    assert await _members(api, scene, scene.private) == {
        scene.lead.user_id: (True, False),
        person.user_id: (False, True),
    }
    [row] = await prisma.auditlog.find_many(where={"organizationId": scene.org_id})
    assert (row.action, row.actorUserId, row.teamId, row.entityId) == (
        RECORDED,
        person.user_id,
        scene.private,
        scene.private,
    )


@pytest.mark.parametrize(
    "name, status",
    [("member", 400), ("billing_manager", 400), ("outsider", 403)],
)
async def test_nobody_else_does(
    api: httpx.AsyncClient, scene: Scene, name: str, status: int
) -> None:
    refused = await _join(api, scene, scene.private, scene.person(name))

    assert refused.status_code == status, refused.text
    assert list(await _members(api, scene, scene.private)) == [scene.lead.user_id]
    assert not await prisma.auditlog.count(where={"organizationId": scene.org_id})


async def test_an_admin_no_more_is_refused(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await prisma.orgmember.update_many(
        where={"orgId": scene.org_id, "userId": scene.admin.user_id},
        data={"isAdmin": False},
    )

    refused = await _join(api, scene, scene.private, scene.admin)

    assert refused.status_code == 400, refused.text


async def test_joining_an_open_team_is_nothing_special(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    for person in (scene.admin, scene.member):
        joined = await _join(api, scene, scene.open, person)
        assert joined.status_code == 200, joined.text

    assert await _members(api, scene, scene.open) == {
        scene.lead.user_id: (False, False),
        scene.admin.user_id: (False, False),
        scene.member.user_id: (False, False),
    }
    assert not await prisma.auditlog.count(where={"organizationId": scene.org_id})


async def test_whom_the_team_added_did_not_add_themselves(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    added = await api.post(
        scene.path(scene.private, "members"),
        json={"user_id": scene.admin.user_id},
        headers=scene.headers(scene.lead),
    )

    assert added.status_code == 200, added.text
    assert (await _members(api, scene, scene.private))[scene.admin.user_id] == (
        False,
        False,
    )


async def _join(
    api: httpx.AsyncClient, scene: Scene, team: str, person: Account
) -> httpx.Response:
    return await api.post(scene.path(team, "join"), headers=scene.headers(person))


async def _members(
    api: httpx.AsyncClient, scene: Scene, team: str
) -> dict[str, tuple[bool, bool]]:
    """Who is in it, as its lead reads: whether its admin, and added by themselves."""
    listed = await api.get(
        scene.path(team, "members"), headers=scene.headers(scene.lead)
    )
    assert listed.status_code == 200, listed.text
    return {
        one["user_id"]: (one["is_admin"], one["added_themselves"])
        for one in listed.json()
    }
