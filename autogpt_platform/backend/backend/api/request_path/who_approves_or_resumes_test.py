"""Who can approve more for a team's expert, or resume it, as everybody who sees the
expert reads it while it waits or is paused. Through the real app."""

from datetime import UTC, datetime
from typing import Any

import httpx
import pytest

from backend.api.features.experts import spend_approval
from backend.api.request_path.conftest import Account, Accounts
from backend.api.request_path.team_expert_runs_test import clock_mid_window
from backend.api.request_path.team_experts_test import (
    Scene,
    _hire,
    organizations_on,
    scene,
)
from backend.data.db import prisma
from backend.data.expert_access import manages_team_experts, who_manages_team_experts
from backend.data.expert_spend import add_weekly_spend

__all__ = ["clock_mid_window", "organizations_on", "scene"]

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture(autouse=True)
def billing(monkeypatch: pytest.MonkeyPatch) -> None:
    config = spend_approval.settings.config
    monkeypatch.setattr(config, "enable_credit", True)
    monkeypatch.setattr(config, "expert_spend_approval_threshold_default", 50)


async def test_everybody_who_sees_it_reads_that_it_waits_and_who_can_approve(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    await prisma.team.update(where={"id": scene.squad}, data={"joinPolicy": "OPEN"})
    await _named(scene.lead, "Ada Lead")
    sees = (scene.lead, scene.member, scene.owner, scene.outsider)
    for person in sees:
        seen = await _seen(api, scene, person, expert_id)
        assert (seen["waits_for_spend_approval"], seen["managed_by"]) == (False, None)

    await add_weekly_spend(expert_id, 60)

    for person in sees:
        seen = await _seen(api, scene, person, expert_id)
        assert seen["waits_for_spend_approval"] is True
        assert seen["managed_by"]["count"] == 2
        assert seen["managed_by"]["people"][0] == {
            "user_id": scene.lead.user_id,
            "name": "Ada Lead",
        }
    # Without the amounts for somebody who only looks at the team, as before.
    assert (await _seen(api, scene, scene.outsider, expert_id))["expert"][
        "budgets"
    ] is None

    approved = await api.post(
        scene.experts(f"/{expert_id}/spending/approve"),
        headers=scene.headers(scene.lead),
    )
    assert approved.status_code == 200, approved.text
    seen = await _seen(api, scene, scene.member, expert_id)
    assert (seen["waits_for_spend_approval"], seen["managed_by"]) == (False, None)


async def test_a_paused_one_says_who_can_resume_it(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    paused = await api.post(
        scene.experts(f"/{expert_id}/pause"), headers=scene.headers(scene.owner)
    )
    assert paused.status_code == 200, paused.text

    for person in (scene.member, scene.owner):
        seen = await _seen(api, scene, person, expert_id)
        assert seen["waits_for_spend_approval"] is False
        assert seen["managed_by"]["count"] == 2
    # The team is private: whoever may not see it sees none of this.
    hidden = await api.get(
        scene.experts(f"/{expert_id}"), headers=scene.headers(scene.outsider)
    )
    assert hidden.status_code == 404


async def test_the_people_named_are_those_who_may(
    api: httpx.AsyncClient, scene: Scene, accounts: Accounts
) -> None:
    async def agree() -> list[str]:
        named = await who_manages_team_experts(scene.org_id, scene.squad)
        for person in people:
            may = await manages_team_experts(person.user_id, scene.org_id, scene.squad)
            assert may is (person.user_id in named), person
        return named

    gone = await accounts.personal()
    await accounts.join(gone, scene.org_id, scene.general)
    people = [*scene.people().values(), gone]
    admins = await agree()
    assert (len(admins), scene.lead.user_id in admins) == (2, True)

    # The organization's owner once in the team, after its own admins.
    await prisma.teammember.create(
        data={"teamId": scene.squad, "userId": scene.owner.user_id}
    )
    assert await agree() == [*admins, scene.owner.user_id]

    # Everybody in the team, once it is set that way, but not who left either.
    await prisma.team.update(
        where={"id": scene.squad}, data={"expertManagers": "MEMBERS"}
    )
    await prisma.teammember.create(
        data={"teamId": scene.squad, "userId": gone.user_id, "status": "REMOVED"}
    )
    everyone = await agree()
    assert set(everyone) == {*admins, scene.owner.user_id, scene.member.user_id}
    assert everyone[:2] == admins

    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    await api.post(
        scene.experts(f"/{expert_id}/pause"), headers=scene.headers(scene.lead)
    )
    shown = (await _seen(api, scene, scene.member, expert_id))["managed_by"]
    assert [one["user_id"] for one in shown["people"]] == everyone[:3]
    assert shown["count"] == 4

    # Out of the organization, with a place in the team left behind.
    await prisma.orgmember.update_many(
        where={"orgId": scene.org_id, "userId": scene.member.user_id},
        data={"status": "REMOVED"},
    )
    assert scene.member.user_id not in await agree()

    # Nobody in a personal organization, or in one that is deleted.
    own = scene.lead
    assert await who_manages_team_experts(own.org_id, own.team_id) == []
    await prisma.organization.update(
        where={"id": scene.org_id}, data={"deletedAt": datetime.now(UTC)}
    )
    assert await agree() == []


async def _named(person: Account, name: str) -> None:
    await prisma.user.update(where={"id": person.user_id}, data={"name": name})


async def _seen(
    api: httpx.AsyncClient, scene: Scene, person: Account, expert_id: str
) -> dict[str, Any]:
    seen = await api.get(scene.experts(f"/{expert_id}"), headers=scene.headers(person))
    assert seen.status_code == 200, seen.text
    return seen.json()
