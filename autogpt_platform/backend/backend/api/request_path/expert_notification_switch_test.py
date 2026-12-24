"""The switch that turns off a person's notifications from an expert of theirs,
end to end through the real app: its owner reads and sets it in the
organization the expert is in. A teammate there, someone in another
organization and its owner asking from another organization are told the
expert isn't found, and the switch stays as it was. Once its owner is taken
out of the organization, their expert there goes, and its switch with it, and
a request made there is refused.
"""

from typing import Literal

import httpx
import pytest
import pytest_asyncio
from prisma.models import Expert, ExpertNotificationMute
from pydantic import BaseModel

from backend.api.features.experts import experts_db
from backend.api.request_path.conftest import Account, Accounts

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


class Scene(BaseModel):
    """Someone in a company organization with an expert of theirs there, their
    teammate, the organization's owner, and someone in another organization."""

    me: Account
    mate: Account
    boss: Account
    stranger: Account
    org_id: str
    general: str
    stranger_org: str
    stranger_general: str
    expert_id: str

    def headers(self, who: "Who") -> dict[str, str]:
        if who == "stranger":
            return self.stranger.headers(self.stranger_org, self.stranger_general)
        if who == "me at home":
            # Their own personal organization.
            return self.me.headers()
        return getattr(self, who).headers(self.org_id, self.general)

    async def muted(self) -> bool:
        rows = await ExpertNotificationMute.prisma().count(
            where={"expertId": self.expert_id}
        )
        return rows > 0


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts) -> Scene:
    boss, me, mate = (
        await accounts.personal(),
        await accounts.personal(),
        await accounts.personal(),
    )
    org_id, general = await accounts.team_org(boss)
    await accounts.join(me, org_id, general)
    await accounts.join(mate, org_id, general)
    stranger = await accounts.personal()
    stranger_org, stranger_general = await accounts.team_org(stranger)
    raised = await experts_db.create_raised_expert(
        me.user_id, "Ada", None, None, organization_id=org_id
    )
    return Scene(
        me=me,
        mate=mate,
        boss=boss,
        stranger=stranger,
        org_id=org_id,
        general=general,
        stranger_org=stranger_org,
        stranger_general=stranger_general,
        expert_id=raised.expert.id,
    )


Who = Literal["me", "me at home", "mate", "stranger"]


def _switch(
    api: httpx.AsyncClient, scene: Scene, who: Who, enabled: bool | None = None
):
    path = f"/api/experts/{scene.expert_id}/notifications"
    if enabled is None:
        return api.get(path, headers=scene.headers(who))
    return api.put(path, json={"enabled": enabled}, headers=scene.headers(who))


async def test_its_owner_reads_and_sets_the_switch(
    api: httpx.AsyncClient, scene: Scene
):
    before = await _switch(api, scene, "me")
    turned_off = await _switch(api, scene, "me", enabled=False)
    after = await _switch(api, scene, "me")

    assert [before.json(), turned_off.json(), after.json()] == [
        {"enabled": True},
        {"enabled": False},
        {"enabled": False},
    ]
    assert await scene.muted()


@pytest.mark.parametrize("who", ["mate", "stranger", "me at home"])
async def test_no_one_else_and_nowhere_else_reads_or_sets_it(
    api: httpx.AsyncClient, scene: Scene, who: Who
):
    read = await _switch(api, scene, who)
    set_ = await _switch(api, scene, who, enabled=False)

    assert (read.status_code, set_.status_code) == (404, 404), (read.text, set_.text)
    assert not await scene.muted()


async def test_its_owner_taken_out_of_the_organization_no_longer_reaches_it(
    server, api: httpx.AsyncClient, scene: Scene
):
    await _switch(api, scene, "me", enabled=False)
    # The removal goes through the database manager, which `server` runs.
    gone = await api.delete(
        f"/api/orgs/{scene.org_id}/members/{scene.me.user_id}",
        headers=scene.boss.headers(scene.org_id, scene.general),
    )
    assert gone.status_code == 204, gone.text

    read = await _switch(api, scene, "me")
    set_ = await _switch(api, scene, "me", enabled=True)

    assert (read.status_code, set_.status_code) == (403, 403), (read.text, set_.text)
    # Only its owner can open an expert, so the removal deletes theirs there.
    assert await Expert.prisma().find_unique(where={"id": scene.expert_id}) is None
    assert not await scene.muted()
