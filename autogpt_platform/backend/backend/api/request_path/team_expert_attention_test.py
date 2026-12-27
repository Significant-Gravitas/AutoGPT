"""What a team's expert needs from those who manage it, on the Home page of each of them,
and how it is gone for all once one has seen to it. Through the real app."""

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from backend.api.features.experts import spend_approval
from backend.api.features.experts.scheduling import WEEKLY_PAUSE_REASON_PREFIX
from backend.api.features.experts.team_routine_runs import (
    claim_due_team_routines,
    team_routine_to_run,
)
from backend.api.request_path.conftest import Account
from backend.api.request_path.team_routine_turns_test import (
    Scene,
    _due,
    _on,
    chats_on,
    organizations_on,
    scene,
)
from backend.data.db import prisma as db
from backend.data.expert_spend import add_weekly_spend

__all__ = ["chats_on", "organizations_on", "scene"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("chats_on"),
]


@pytest.fixture(autouse=True)
def billing(monkeypatch: pytest.MonkeyPatch) -> None:
    config = spend_approval.settings.config
    monkeypatch.setattr(config, "enable_credit", True)
    monkeypatch.setattr(config, "expert_spend_approval_threshold_default", 50)


async def test_a_routine_nobody_is_responsible_for_is_taken_over(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    await db.expertroutine.update(
        where={"id": routine.id}, data={"connectionIds": ["not-the-experts"]}
    )
    assert await _needs(api, scene, scene.lead) == []
    second = await _second_manager(scene)
    await _manages(scene, scene.lead, False)

    [item] = await _needs(api, scene, second)
    assert item["title"] == "“Digest” needs someone responsible"
    assert item["expert"]["id"] == expert_id
    assert "no longer manages" in item["description"]
    assert item["team_expert"] == {
        "action": "take_over",
        "organization_id": scene.org_id,
        "team_id": scene.squad,
        "expert_id": expert_id,
        "routine_id": routine.id,
    }
    # Not for whoever doesn't manage them: the one before, a member, the owner.
    for person in (scene.lead, scene.member, scene.owner):
        assert await _needs(api, scene, person) == []

    taken = await api.post(
        scene.experts(f"/{expert_id}/routines/{routine.id}/enable"),
        headers=scene.headers(second),
    )
    assert taken.status_code == 200, taken.text
    assert taken.json()["routine"]["responsible_user_id"] == second.user_id
    assert await _needs(api, scene, second) == []
    row = await db.expertroutine.find_unique_or_raise(where={"id": routine.id})
    assert row.nextRunAt == routine.nextRunAt


async def test_its_person_back_in_the_role_it_goes_on_and_makes_up_for_nothing(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    # Hours away, so that its next time can't pass meanwhile.
    later = datetime.now(UTC) + timedelta(hours=6)
    routine = await _on(api, scene, {"crons": [f"0 {later.hour} * * *"]})
    second = await _second_manager(scene)
    await _manages(scene, scene.lead, False)
    for _ in range(2):
        await _due(routine.id, minutes=1)
        assert routine.id in await claim_due_team_routines(1_000)
        assert (await team_routine_to_run(routine.id)).not_now == "not_a_manager"
    assert len(await _needs(api, scene, second)) == 1

    await _manages(scene, scene.lead, True)
    assert await _needs(api, scene, second) == []
    # Neither of the two it missed is run now: it waits for its next regular time.
    assert routine.id not in await claim_due_team_routines(1_000)
    row = await db.expertroutine.find_unique_or_raise(where={"id": routine.id})
    assert row.nextRunAt == routine.nextRunAt
    await _due(routine.id, minutes=1)
    assert await claim_due_team_routines(1_000) == [routine.id]
    assert (await team_routine_to_run(routine.id)).run is not None


async def test_so_is_one_whose_persons_account_is_gone(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    await db.expertroutine.update(
        where={"id": routine.id}, data={"responsibleUserId": None}
    )
    [item] = await _needs(api, scene, scene.lead)
    assert "has no account any more" in item["description"]
    # Off, or done with its only time, it needs nobody.
    for data in ({"enabledAt": None}, {"firedAt": routine.createdAt}):
        await db.expertroutine.update(
            where={"id": routine.id},
            data={"enabledAt": routine.enabledAt, "firedAt": None, **data},
        )
        assert await _needs(api, scene, scene.lead) == []


async def test_a_pause_is_told_with_its_reason_until_it_ends(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    second = await _second_manager(scene)
    await _post(api, scene, expert_id, "/pause")
    [item] = await _needs(api, scene, second)
    assert (item["title"], item["description"]) == (
        "Ada is paused",
        "Someone paused it.",
    )
    assert (item["priority"], item["team_expert"]["action"]) == ("normal", "resume")
    await _post(api, scene, expert_id, "/resume")
    assert await _needs(api, scene, second) == []

    await db.expert.update(
        where={"id": expert_id},
        data={"schedulesPausedAt": routine.createdAt, "weeklyBudget": 40},
    )
    await db.expertpauseevent.create(
        data={"expertId": expert_id, "reason": f"{WEEKLY_PAUSE_REASON_PREFIX} (60/40)"}
    )
    await add_weekly_spend(expert_id, 60)
    # One need at a time: resuming it counts the week from zero.
    [item] = await _needs(api, scene, second)
    assert item["description"] == "Weekly budget reached: 60 of 40 credits."
    assert item["priority"] == "high"
    await _post(api, scene, expert_id, "/resume")
    assert await _needs(api, scene, second) == []


async def test_managers_set_when_it_waits_for_approval(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    await add_weekly_spend(expert_id, 60)

    async def threshold(value: int | None) -> tuple[int | None, bool]:
        changed = await api.patch(
            scene.experts(f"/{expert_id}/budget"),
            json={"approval_threshold": value},
            headers=scene.headers(scene.lead),
        )
        assert changed.status_code == 200, changed.text
        detail = changed.json()
        needed = await spend_approval.spend_approval_required(
            scene.member.user_id, expert_id
        )
        waits = detail["waits_for_spend_approval"]
        assert (needed is not None) is waits
        assert bool(await _needs(api, scene, scene.lead)) is waits
        return detail["expert"]["budgets"]["approval_threshold"], waits

    [item] = await _needs(api, scene, scene.lead)
    assert item["title"] == "Ada needs approval to spend more"
    assert item["description"].startswith(
        "It has used 60 credits, and works on past 50"
    )
    assert (item["kind"], item["team_expert"]["action"]) == ("approval", "approve_more")
    assert await threshold(61) == (61, False)
    assert await threshold(60) == (60, True)
    # Never, and the platform's again.
    assert await threshold(0) == (None, False)
    assert await threshold(None) == (50, True)

    # Another limit is changed without touching it.
    await threshold(61)
    changed = await api.patch(
        scene.experts(f"/{expert_id}/budget"),
        json={"weekly_budget": 900},
        headers=scene.headers(scene.lead),
    )
    budgets = changed.json()["expert"]["budgets"]
    assert (budgets["weekly"], budgets["approval_threshold"]) == (900, 61)
    refused = await api.patch(
        scene.experts(f"/{expert_id}/budget"),
        json={"approval_threshold": 0},
        headers=scene.headers(scene.member),
    )
    assert refused.status_code == 403

    await threshold(60)
    await _post(api, scene, expert_id, "/spending/approve")
    assert await _needs(api, scene, scene.lead) == []


async def test_an_expert_of_a_persons_own_keeps_the_platforms_threshold(
    scene: Scene,
) -> None:
    own = await db.expert.create(
        data={
            "name": "Own",
            "role": "",
            "identity": "You are Own.",
            "ownerUserId": scene.lead.user_id,
            "spendApprovalThreshold": 0,
        }
    )
    await add_weekly_spend(own.id, 50)
    needed = await spend_approval.spend_approval_required(scene.lead.user_id, own.id)
    assert needed is not None and needed.threshold == 50


async def test_only_what_is_theirs_and_only_there(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """From any team of the organization, but not from their own workspace, and not of
    an archived expert."""
    routine = await _on(api, scene)
    await db.expertroutine.update(
        where={"id": routine.id}, data={"responsibleUserId": None}
    )
    assert len(await _needs(api, scene, scene.lead)) == 1
    from_squad = await api.get(
        "/api/home", headers=scene.lead.headers(scene.org_id, scene.squad)
    )
    assert len(_of_teams(from_squad)) == 1
    own = await api.get("/api/home", headers=scene.lead.headers())
    assert _of_teams(own) == []

    await db.expert.update(
        where={"id": str(routine.expertId)}, data={"isArchived": True}
    )
    assert await _needs(api, scene, scene.lead) == []


async def test_a_read_that_fails_costs_its_items_and_not_the_page(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    routine = await _on(api, scene)
    await _post(api, scene, str(routine.expertId), "/pause")

    async def fails(*_: Any) -> bool:
        raise RuntimeError("no")

    monkeypatch.setattr(
        "backend.api.features.experts.team_expert_attention.manages_team_experts", fails
    )
    assert await _needs(api, scene, scene.lead) == []


async def _second_manager(scene: Scene) -> Account:
    """The team's other admin."""
    row = await db.teammember.find_first_or_raise(
        where={
            "teamId": scene.squad,
            "isAdmin": True,
            "NOT": [{"userId": scene.lead.user_id}],
        }
    )
    return scene.lead.model_copy(update={"user_id": row.userId})


async def _manages(scene: Scene, person: Account, manages: bool) -> None:
    await db.teammember.update(
        where={"teamId_userId": {"teamId": scene.squad, "userId": person.user_id}},
        data={"isAdmin": manages},
    )


async def _needs(
    api: httpx.AsyncClient, scene: Scene, person: Account
) -> list[dict[str, Any]]:
    """What the teams' experts need, on *person*'s Home as seen from another team."""
    return _of_teams(await api.get("/api/home", headers=scene.headers(person)))


def _of_teams(home: httpx.Response) -> list[dict[str, Any]]:
    assert home.status_code == 200, home.text
    return [item for item in home.json()["attention"] if item["team_expert"]]


async def _post(
    api: httpx.AsyncClient, scene: Scene, expert_id: str, path: str
) -> None:
    done = await api.post(
        scene.experts(f"/{expert_id}{path}"), headers=scene.headers(scene.lead)
    )
    assert done.status_code == 200, done.text
