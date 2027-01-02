"""What a team's expert needs from those who manage it, on the Home page of each of them,
and how it is gone for all once one has seen to it. Through the real app."""

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.api.features.experts import (
    routine_responsibility,
    spend_approval,
    team_expert_routines,
    team_experts,
)
from backend.api.features.experts.scheduling import WEEKLY_PAUSE_REASON_PREFIX
from backend.api.features.experts.team_expert_attention import list_team_expert_needs
from backend.api.features.experts.team_expert_models import (
    ChangeTeamExpertRoutineRequest,
    TeamExpertRoutine,
)
from backend.api.features.experts.team_routine_runs import (
    ROUTINE_GOES_ON,
    ROUTINE_STOPPED,
    _wait_for_a_chat,
    claim_due_team_routines,
    start_team_routine_once,
    team_routine_not_started,
    team_routine_to_run,
)
from backend.api.request_path.conftest import Account
from backend.api.request_path.team_expert_routines_test import _add
from backend.api.request_path.team_expert_runs_test import clock_mid_window
from backend.api.request_path.team_experts_test import _team_row
from backend.api.request_path.team_routine_turns_test import (
    Scene,
    _due,
    _on,
    chats_on,
    organizations_on,
    scene,
)
from backend.data import expert_spend
from backend.data.db import prisma as db
from backend.data.expert_spend import add_weekly_spend
from backend.data.redis_client import get_redis_async

__all__ = ["chats_on", "clock_mid_window", "organizations_on", "scene"]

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
        "needs_a_new_time": False,
        "paused_by_a_person": False,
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


async def test_what_is_taken_over_is_what_was_shown(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene, {"prompt": "Read https://news.example.com/today."})
    path = scene.experts(f"/{routine.expertId}/routines")
    second = await _second_manager(scene)

    async def shown(person: Account) -> dict[str, Any]:
        listed = await api.get(path, headers=scene.headers(person))
        [seen] = listed.json()["routines"]
        return seen

    async def takes_over(version: str) -> httpx.Response:
        return await api.post(
            f"{path}/{routine.id}/enable",
            json={"version": version},
            headers=scene.headers(second),
        )

    first = await shown(second)
    assert "It runs on your usage in" in first["notice"]
    assert "It may use no connection." in first["notice"]
    assert "let it open https://news.example.com/today" in first["notice"]
    assert (await shown(scene.member))["notice"] is None

    changed = await api.patch(
        f"{path}/{routine.id}",
        json={"prompt": "Something else."},
        headers=scene.headers(scene.lead),
    )
    assert changed.status_code == 200, changed.text
    refused = await takes_over(first["version"])
    assert refused.status_code == 409, refused.text
    assert "Look at it again" in refused.json()["detail"]
    row = await db.expertroutine.find_unique_or_raise(where={"id": routine.id})
    assert row.responsibleUserId == scene.lead.user_id

    now = await shown(second)
    assert now["prompt"] == "Something else."
    taken = await takes_over(now["version"])
    assert taken.status_code == 200, taken.text
    assert taken.json()["routine"]["responsible_user_id"] == second.user_id
    # Whose it is belongs to it as well, and the accounts and times do.
    versions = {first["version"], now["version"], (await shown(second))["version"]}
    for data in ({"connectionIds": ["one"]}, {"crons": ["0 1 * * *"]}):
        await db.expertroutine.update(where={"id": routine.id}, data=data)
        versions.add((await shown(second))["version"])
    assert len(versions) == 5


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
    for _ in range(2):
        assert (await team_routine_to_run(routine.id)).run is not None
    # The organization's log says both, each once.
    rows = await db.auditlog.find_many(
        where={"entityId": str(routine.expertId)}, order={"createdAt": "asc"}
    )
    told = [r for r in rows if r.action in (ROUTINE_STOPPED, ROUTINE_GOES_ON)]
    assert [(r.action, r.actorUserId, r.teamId) for r in told] == [
        (ROUTINE_STOPPED, scene.lead.user_id, scene.squad),
        (ROUTINE_GOES_ON, scene.lead.user_id, scene.squad),
    ]


async def test_so_is_one_whose_persons_account_is_gone(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    await db.expertroutine.update(
        where={"id": routine.id}, data={"responsibleUserId": None}
    )
    [item] = await _needs(api, scene, scene.lead)
    assert "has no account any more" in item["description"]
    # One whose only time has passed as well, which takes a new time.
    now = datetime.now(UTC)
    for at, passed in ((now + timedelta(hours=1), False), (now - timedelta(1), True)):
        await db.expertroutine.update(where={"id": routine.id}, data={"runAt": at})
        [item] = await _needs(api, scene, scene.lead)
        assert item["team_expert"]["needs_a_new_time"] is passed
        assert ("with a new time" in item["why_it_matters"]) is passed
    await db.expertroutine.update(where={"id": routine.id}, data={"runAt": None})
    # Off, or done with its only time, it needs nobody.
    for data in ({"enabledAt": None}, {"firedAt": routine.createdAt}):
        await db.expertroutine.update(
            where={"id": routine.id},
            data={"enabledAt": routine.enabledAt, "firedAt": None, **data},
        )
        assert await _needs(api, scene, scene.lead) == []


async def test_one_whose_time_has_passed_is_taken_over_with_a_new_one(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    second = await _second_manager(scene)
    path = scene.experts(f"/{routine.expertId}/routines/{routine.id}/enable")
    # The database keeps milliseconds.
    now = datetime.now(UTC).replace(microsecond=0)
    later = (now + timedelta(days=1)).isoformat()

    async def takes_over(**asked: Any) -> httpx.Response:
        return await api.post(path, json=asked, headers=scene.headers(second))

    async def row() -> Any:
        return await db.expertroutine.find_unique_or_raise(where={"id": routine.id})

    # One that repeats has no single time to give.
    as_it_was = await row()
    repeats = await takes_over(run_at=later)
    assert (repeats.status_code, await row()) == (400, as_it_was)
    assert "repeats" in repeats.json()["detail"]

    passed = {"crons": [], "timezone": None, "runAt": now - timedelta(minutes=9)}
    await db.expertroutine.update(where={"id": routine.id}, data=passed)
    await _manages(scene, scene.lead, False)
    listed = await api.get(
        scene.experts(f"/{routine.expertId}/routines"), headers=scene.headers(second)
    )
    [seen] = listed.json()["routines"]
    assert seen["stopped_by"] == "not_a_manager"
    before = await row()
    for asked in ({}, {"run_at": (now - timedelta(minutes=1)).isoformat()}):
        refused = await takes_over(**asked)
        assert refused.status_code == 400
        assert "already passed" in refused.json()["detail"]
    # Only of what was agreed to.
    outdated = await takes_over(run_at=later, version="0" * 64)
    assert outdated.status_code == 409
    assert await row() == before

    taken = await takes_over(run_at=later, version=seen["version"])
    assert taken.status_code == 200, taken.text
    answer = taken.json()
    assert "It runs on your usage in" in answer["notice"]
    assert (answer["routine"]["enabled"], answer["routine"]["stopped_by"]) == (
        True,
        None,
    )
    after = await row()
    assert after.runAt == after.nextRunAt == datetime.fromisoformat(later)
    assert after.responsibleUserId == second.user_id
    assert await _needs(api, scene, second) == []


async def test_a_new_time_is_given_alone() -> None:
    """Not dropped, nor the changes that come with it."""
    with pytest.raises(ValueError, match="not both"):
        await team_expert_routines.switch_team_routine_on(
            "lead",
            "company",
            "design",
            "maria",
            "digest",
            ChangeTeamExpertRoutineRequest(title="Rankings"),
            run_at=datetime.now(UTC) + timedelta(days=1),
        )


async def test_a_new_time_is_not_lost_to_a_run_of_the_old_one(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    path = scene.experts(f"/{routine.expertId}/routines/{routine.id}/enable")
    now = datetime.now(UTC).replace(microsecond=0)
    later = now + timedelta(days=1)
    passed = now - timedelta(minutes=9)
    once = await db.expertroutine.update(
        where={"id": routine.id},
        data={"crons": [], "timezone": None, "runAt": passed, "nextRunAt": passed},
    )
    assert once is not None
    seen = TeamExpertRoutine.of(once).version

    async def takes_over(version: str) -> httpx.Response:
        asked = {"run_at": later.isoformat(), "version": version}
        return await api.post(path, json=asked, headers=scene.headers(scene.lead))

    async def row() -> Any:
        return await db.expertroutine.find_unique_or_raise(where={"id": routine.id})

    # It ran while somebody looked at it: they see that first.
    assert routine.id in await claim_due_team_routines(1_000)
    run = (await team_routine_to_run(routine.id)).run
    assert run is not None and run.run_at == passed
    claimed = await row()
    assert await start_team_routine_once(routine.id, passed)
    assert (await takes_over(seen)).status_code == 409
    done = await row()
    assert (done.firedAt is None, done.runAt) == (False, passed)
    # Knowing that, they may have it run again.
    assert (await takes_over(TeamExpertRoutine.of(done).version)).status_code == 200

    # A run of the old time, on its way as the new one is set, doesn't use it up, nor
    # when the new one is due by then.
    waits = await row()
    assert (waits.firedAt, waits.runAt, waits.nextRunAt) == (None, later, later)
    due = now - timedelta(minutes=1)
    for time in (later, due):
        await db.expertroutine.update(
            where={"id": routine.id}, data={"runAt": time, "nextRunAt": time}
        )
        waits = await row()
        assert (await team_routine_to_run(routine.id)).not_now == "has_a_new_time"
        assert not await start_team_routine_once(routine.id, passed)
        await team_routine_not_started(routine.id, passed)
        await _wait_for_a_chat(claimed)
        assert await row() == waits

    # Nor is it moved when it is the very moment the old one was to be tried again.
    again = claimed.nextRunAt
    await db.expertroutine.update(
        where={"id": routine.id}, data={"runAt": again, "nextRunAt": again}
    )
    await _wait_for_a_chat(claimed)
    assert (await row()).nextRunAt == again
    await db.expertroutine.update(
        where={"id": routine.id}, data={"runAt": due, "nextRunAt": due}
    )

    # Nor does one of a time it repeated at.
    assert not await start_team_routine_once(routine.id, None)
    await team_routine_not_started(routine.id, None)
    assert await row() == waits

    # Its own run does.
    assert routine.id in await claim_due_team_routines(1_000)
    run = (await team_routine_to_run(routine.id)).run
    assert run is not None and run.run_at == due
    assert await start_team_routine_once(routine.id, due)
    await team_routine_not_started(routine.id, due)
    again = await row()
    assert again.firedAt is None and again.nextRunAt > datetime.now(UTC)

    # Repeating now, it has nothing left of its single time to run.
    await db.expertroutine.update(
        where={"id": routine.id}, data={"runAt": None, "crons": ["0 9 * * 1"]}
    )
    assert not await start_team_routine_once(routine.id, due)


async def test_one_that_is_off_and_never_had_a_time_is_given_its_first(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    path = scene.experts(f"/{routine.expertId}/routines/{routine.id}/enable")
    await db.expertroutine.update(
        where={"id": routine.id},
        data={"crons": [], "timezone": None, "enabledAt": None, "nextRunAt": None},
    )
    later = datetime.now(UTC).replace(microsecond=0) + timedelta(days=1)

    async def switches_on(**asked: Any) -> httpx.Response:
        return await api.post(path, json=asked, headers=scene.headers(scene.lead))

    untimed = await switches_on()
    assert (untimed.status_code, untimed.json()["detail"]) == (
        400,
        "Say when it runs first.",
    )
    timed = await switches_on(run_at=later.isoformat())
    assert timed.status_code == 200, timed.text
    row = await db.expertroutine.find_unique_or_raise(where={"id": routine.id})
    assert row.enabledAt is not None
    assert row.runAt == row.nextRunAt == later


async def test_the_teams_experts_say_which_waits_for_someone_as_home_does(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    raised = await api.post(
        scene.experts("/raise"),
        json={"name": "Ada", "role": "Analyst"},
        headers=scene.headers(scene.lead),
    )
    assert raised.status_code in (200, 201), raised.text
    other = raised.json()["expert"]["id"]
    await _on(api, scene, expert_id=other)
    second = await _second_manager(scene)
    # Off, so nobody misses it.
    await _add(api, scene, expert_id)

    async def waits() -> bool:
        seen = await _marks(api, scene, second)
        assert seen[other] is False
        # Home asks somebody to take one over exactly when its expert says so.
        asked = {n["expert"]["id"] for n in await _needs(api, scene, second)}
        assert (expert_id in asked) is seen[expert_id]
        return bool(seen[expert_id])

    await db.expertroutine.update_many(
        where={"expertId": other}, data={"responsibleUserId": second.user_id}
    )
    assert not await waits()
    await _manages(scene, scene.lead, False)
    assert await waits()
    await _manages(scene, scene.lead, True)
    assert not await waits()

    await db.expertroutine.update(
        where={"id": routine.id}, data={"responsibleUserId": None}
    )
    assert await waits()
    now = datetime.now(UTC)
    for at in (now + timedelta(hours=1), now - timedelta(1)):
        await db.expertroutine.update(where={"id": routine.id}, data={"runAt": at})
        assert await waits()
    await db.expertroutine.update(where={"id": routine.id}, data={"runAt": None})
    for data in ({"enabledAt": None}, {"firedAt": routine.createdAt}):
        await db.expertroutine.update(
            where={"id": routine.id},
            data={"enabledAt": routine.enabledAt, "firedAt": None, **data},
        )
        assert not await waits()

    await db.expertroutine.update(where={"id": routine.id}, data={"firedAt": None})
    assert await waits()
    taken = await api.post(
        scene.experts(f"/{expert_id}/routines/{routine.id}/enable"),
        headers=scene.headers(second),
    )
    assert taken.status_code == 200, taken.text
    assert not await waits()


async def test_who_reads_that_an_expert_waits_for_someone(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Whoever may read its routines, which say the same."""
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    await db.team.update(where={"id": scene.squad}, data={"joinPolicy": "OPEN"})
    await db.expertroutine.update(
        where={"id": routine.id}, data={"responsibleUserId": None}
    )
    seen: dict[str, bool | None] = {}
    reads: dict[str, bool] = {}
    for name in ("lead", "member", "owner", "outsider"):
        person = scene.people()[name]
        seen[name] = (await _marks(api, scene, person))[expert_id]
        routines = await api.get(
            scene.experts(f"/{expert_id}/routines"), headers=scene.headers(person)
        )
        reads[name] = routines.status_code == 200
    assert seen == {"lead": True, "member": True, "owner": True, "outsider": None}
    assert reads == {"lead": True, "member": True, "owner": True, "outsider": False}


async def test_a_pause_is_told_with_its_reason_until_it_ends(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    routine = await _on(api, scene)
    expert_id = str(routine.expertId)
    second = await _second_manager(scene)
    for person, name, where in (
        (scene.lead, "Grace", ""),
        (scene.owner, "Linus", ", from outside the team"),
    ):
        await db.user.update(where={"id": person.user_id}, data={"name": name})
        paused = await api.post(
            scene.experts(f"/{expert_id}/pause"), headers=scene.headers(person)
        )
        assert paused.status_code == 200, paused.text
        [item] = await _needs(api, scene, second)
        assert (item["title"], item["description"]) == (
            "Ada is paused",
            f"{name} paused it{where}.",
        )
        assert item["priority"] == "normal"
        assert item["team_expert"]["action"] == "resume"
        assert item["team_expert"]["paused_by_a_person"] is True
        by_hand = {
            "why": "by_hand",
            "used": None,
            "weekly_budget": None,
            "paused_by_user_id": person.user_id,
            "paused_by_name": name,
            "from_outside_the_team": bool(where),
        }
        assert await _pauses(api, scene, expert_id) == dict.fromkeys(
            ("lead", "member", "owner"), by_hand
        ) | {"outsider": None}
        await _post(api, scene, expert_id, "/resume")
    assert await _needs(api, scene, second) == []
    assert set((await _pauses(api, scene, expert_id)).values()) == {None}

    # Somebody without a name, and a pause that the log doesn't know, though it still
    # knows of those before.
    await db.user.update(where={"id": scene.owner.user_id}, data={"name": None})
    paused = await api.post(
        scene.experts(f"/{expert_id}/pause"), headers=scene.headers(scene.owner)
    )
    assert paused.status_code == 200, paused.text
    [item] = await _needs(api, scene, second)
    assert item["description"] == "Someone paused it, from outside the team."
    await db.expertpauseevent.update_many(
        where={"expertId": expert_id}, data={"clearedAt": datetime.now(UTC)}
    )
    for _ in range(2):
        [item] = await _needs(api, scene, second)
        assert item["description"] == "Someone paused it."
        unknown = (await _pauses(api, scene, expert_id))["member"]
        assert (unknown["why"], unknown["paused_by_user_id"]) == ("by_hand", None)
        await db.expertpauseevent.create(
            data={"expertId": expert_id, "reason": "Paused by hand"}
        )
    await _post(api, scene, expert_id, "/resume")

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
    assert item["team_expert"]["paused_by_a_person"] is False
    by_its_budget = (await _pauses(api, scene, expert_id))["member"]
    assert by_its_budget == {
        "why": "weekly_budget",
        "used": 60,
        "weekly_budget": 40,
        "paused_by_user_id": None,
        "paused_by_name": None,
        "from_outside_the_team": False,
    }
    # What can't be read is left unsaid, not given as nothing.
    with monkeypatch.context() as unread:
        unread.setattr(expert_spend, "get_redis_async", AsyncMock(side_effect=OSError))
        [item] = await _needs(api, scene, second)
        assert item["description"] == "Weekly budget reached."
        pause = (await _pauses(api, scene, expert_id))["member"]
        assert pause == by_its_budget | {"used": None}
    await _post(api, scene, expert_id, "/resume")
    assert await _needs(api, scene, second) == []


async def test_a_pause_is_read_only_for_who_is_told(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    expert_id = str((await _on(api, scene)).expertId)
    paused = await api.post(
        scene.experts(f"/{expert_id}/pause"), headers=scene.headers(scene.lead)
    )
    assert paused.status_code == 200, paused.text
    read = AsyncMock(side_effect=team_experts.pauses_of)
    monkeypatch.setattr(team_experts, "pauses_of", read)

    told = await _pauses(api, scene, expert_id)

    assert told["outsider"] is None and told["owner"] is not None
    # The page and the list, for the three others.
    assert read.await_count == 6
    for call in read.await_args_list:
        assert expert_id in [row.id for row in call.args[0]]


async def test_of_several_open_pauses_the_newest_is_told(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """And of several records since it began, the newest too."""
    expert_id = str((await _on(api, scene)).expertId)
    began = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)
    await db.expert.update(
        where={"id": expert_id}, data={"schedulesPausedAt": began, "weeklyBudget": 40}
    )
    for minutes, reason in ((0, WEEKLY_PAUSE_REASON_PREFIX), (1, "Paused by hand")):
        await db.expertpauseevent.create(
            data={
                "expertId": expert_id,
                "reason": reason,
                "createdAt": began + timedelta(minutes=minutes),
            }
        )
    for minutes, person in ((2, scene.lead), (3, scene.owner)):
        name = {"name": f"Person {minutes}"}
        await db.user.update(where={"id": person.user_id}, data={**name})
        await db.auditlog.create(
            data={
                "organizationId": scene.org_id,
                "actorUserId": person.user_id,
                "entityType": "Expert",
                "entityId": expert_id,
                "action": "TEAM_EXPERT_PAUSED",
                "createdAt": began + timedelta(minutes=minutes),
            }
        )

    [item] = await _needs(api, scene, scene.lead)

    assert item["description"] == "Person 3 paused it."


async def test_with_credits_off_nothing_waits_for_approval(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    await add_weekly_spend(str((await _on(api, scene)).expertId), 60)
    assert len(await _needs(api, scene, scene.lead)) == 1

    monkeypatch.setattr(spend_approval.settings.config, "enable_credit", False)

    assert await _needs(api, scene, scene.lead) == []


async def test_many_experts_take_no_more_reads_than_a_few(
    api: httpx.AsyncClient,
    scene: Scene,
    round_trips: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """For Home and for the team's list, each expert with its own spend, and its own
    pause by whoever began it."""
    redis = await get_redis_async()
    kept = AsyncMock(side_effect=redis.mget_nonatomic)
    one = AsyncMock(side_effect=redis.get)
    monkeypatch.setattr(redis, "mget_nonatomic", kept)
    monkeypatch.setattr(redis, "get", one)
    managers = [(scene.lead, "Lee"), (scene.owner, "Olu")]
    for person, name in managers:
        await db.user.update(where={"id": person.user_id}, data={"name": name})

    async def of_each(count: int) -> tuple[dict[str, str], tuple[int, int, int]]:
        """What Home says of each expert, and the reads of the database, and of the
        spend kept in Redis, that it took."""
        expected = {}
        for n in range(count):
            person, name = managers[n % 2]
            expected |= await _one_of_each(scene, person, name)
        kept.reset_mock()
        one.reset_mock()
        with round_trips() as counted:
            needs = await list_team_expert_needs(scene.lead.user_id, scene.org_id)
            listed = await team_experts.list_team_experts(
                scene.lead.user_id, scene.org_id, scene.squad
            )
        said = {
            need.expert.id: f"{need.action} {need.paused_by} {need.spent}/{need.limit}"
            for need in needs
        }
        assert expected.items() <= said.items()
        # The list says the same of each that is paused, and nothing of the others.
        assert {
            expert.id: f"resume {expert.pause.paused_by_name} "
            f"{expert.pause.used}/{expert.pause.weekly_budget}"
            for expert in listed.experts
            if expert.pause is not None
        } == {id: what for id, what in said.items() if what.startswith("resume")}
        spends = [
            call for call in one.await_args_list if "expert-spend" in str(call.args[0])
        ]
        return said, (counted.total, kept.await_count, len(spends))

    few, reads = await of_each(1)
    many, more_reads = await of_each(4)

    assert len(many) == len(few) + 4 * 3
    assert more_reads == reads
    assert reads[2] == 0


async def test_what_cannot_be_read_of_one_expert_costs_the_others_nothing(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The part of Redis with one expert's spend is down, so reading them at once fails."""
    expected = await _one_of_each(scene, scene.lead, "Lee")
    await db.user.update(where={"id": scene.lead.user_id}, data={"name": "Lee"})
    lost = await _one_of_each(scene, scene.lead, "Lee")
    [lost_id] = [id for id, said in lost.items() if said.startswith("approve_more")]
    redis = await get_redis_async()
    get = redis.get

    async def unless_it_is_lost(key: str) -> Any:
        if lost_id in key:
            raise ConnectionError("down")
        return await get(key)

    monkeypatch.setattr(
        redis, "mget_nonatomic", AsyncMock(side_effect=ConnectionError("down"))
    )
    monkeypatch.setattr(redis, "get", unless_it_is_lost)

    needs = await list_team_expert_needs(scene.lead.user_id, scene.org_id)

    said = {
        need.expert.id: f"{need.action} {need.paused_by} {need.spent}/{need.limit}"
        for need in needs
    }
    del lost[lost_id]
    assert said == expected | lost


async def test_those_responsible_are_asked_about_at_once(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On Home and in the team's list, each once, however many routines they have."""
    second = await _second_manager(scene)
    people = {scene.member.user_id: "not_a_manager", second.user_id: None}
    waits: dict[str, str | None] = {}
    for person, why in people.items():
        for _ in range(2):
            routine = await _on(api, scene)
            await db.expertroutine.update(
                where={"id": routine.id}, data={"responsibleUserId": person}
            )
            waits[routine.id] = why
    manages = routine_responsibility.manages_team_experts
    asked: list[str] = []
    both = asyncio.Barrier(2)

    async def asked_together(user_id: str, *place: str) -> bool:
        if user_id in people:
            asked.append(user_id)
            await asyncio.wait_for(both.wait(), 30)
        return await manages(user_id, *place)

    monkeypatch.setattr(routine_responsibility, "manages_team_experts", asked_together)

    needs = await list_team_expert_needs(scene.lead.user_id, scene.org_id)
    said = {need.routine_id: need.why for need in needs}
    assert said == {id: why for id, why in waits.items() if why}
    assert sorted(asked) == sorted(people)

    await team_experts.list_team_experts(scene.lead.user_id, scene.org_id, scene.squad)
    assert sorted(asked) == sorted([*people, *people])


async def test_with_all_of_redis_down_nobody_waits_for_each_expert(
    api: httpx.AsyncClient,
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Nothing answers, the reads one by one either: they are given up together."""
    for _ in range(3):
        expected = await _one_of_each(scene, scene.lead, "Lee")
    redis = await get_redis_async()
    get = redis.get
    waiting: set[str] = set()
    most_at_once = 0

    async def never(key: str) -> Any:
        nonlocal most_at_once
        if "expert-spend" not in key:
            return await get(key)
        waiting.add(key)
        most_at_once = max(most_at_once, len(waiting))
        try:
            await asyncio.Event().wait()
        finally:
            waiting.discard(key)

    monkeypatch.setattr(
        redis, "mget_nonatomic", AsyncMock(side_effect=ConnectionError("down"))
    )
    monkeypatch.setattr(redis, "get", never)
    monkeypatch.setattr(expert_spend, "READ_ALONE_SECONDS", 0.05)
    caplog.set_level("WARNING", logger=expert_spend.__name__)

    needs = await asyncio.wait_for(
        list_team_expert_needs(scene.lead.user_id, scene.org_id), 30
    )

    # Both that are paused are told, with nothing spent, and nobody waits for approval.
    assert {need.expert.id for need in needs if need.action == "resume"} >= {
        id for id, what in expected.items() if what.startswith("resume")
    }
    assert not [need for need in needs if need.action == "approve_more"]
    # The spend and the approval of each that has a threshold, together.
    experts = await db.expert.count(where={"teamId": scene.squad, "isArchived": False})
    assert most_at_once >= 2 * experts and not waiting
    # Two lines for the weekly spend of those over their budget, and two for approvals.
    said = [
        record.getMessage()
        for record in caplog.records
        if record.name == expert_spend.__name__
    ]
    assert len(said) == 4
    assert f"Read alone, {2 * experts} of {2 * experts} gave no answer" in said


async def test_a_counter_that_is_no_number_costs_only_its_expert(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """On Home and in the team's list, whether it waits for approval or is paused."""
    expected = await _one_of_each(scene, scene.lead, "Lee")
    broken = await _one_of_each(scene, scene.lead, "Lee")
    await db.user.update(where={"id": scene.lead.user_id}, data={"name": "Lee"})
    redis = await get_redis_async()
    for id in broken:
        key = expert_spend.spend_key(id, "week")
        await redis.set(key, "torn", ex=600)

    needs = await list_team_expert_needs(scene.lead.user_id, scene.org_id)
    listed = await team_experts.list_team_experts(
        scene.lead.user_id, scene.org_id, scene.squad
    )

    said = {
        need.expert.id: f"{need.action} {need.paused_by} {need.spent}/{need.limit}"
        for need in needs
    }
    assert said == expected | {
        id: what if "Lee" in what else "resume None None/40"
        for id, what in broken.items()
        if what.startswith("resume")
    }
    assert {*expected, *broken} <= {expert.id for expert in listed.experts}


async def test_a_record_between_two_pauses_names_nobody_for_the_later(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """It is later than another expert's pause, so it is read along with that one's."""
    began = datetime.now(UTC).replace(microsecond=0) - timedelta(hours=1)
    names = {}
    for name, minutes in (("earlier", 0), ("later", 10)):
        expert = await db.expert.create(
            data=cast(Any, _team_row(scene, f"Expert {uuid.uuid4().hex[:6]}"))
            | {"schedulesPausedAt": began + timedelta(minutes=minutes)}
        )
        await db.expertpauseevent.create(
            data={
                "expertId": expert.id,
                "reason": "Paused by hand",
                "createdAt": began + timedelta(minutes=minutes),
            }
        )
        await db.auditlog.create(
            data={
                "organizationId": scene.org_id,
                "actorUserId": scene.lead.user_id,
                "entityType": "Expert",
                "entityId": expert.id,
                "action": "TEAM_EXPERT_PAUSED",
                "createdAt": began + timedelta(minutes=5),
            }
        )
        names[expert.id] = name
    await db.user.update(where={"id": scene.lead.user_id}, data={"name": "Lee"})

    needs = await list_team_expert_needs(scene.lead.user_id, scene.org_id)

    assert {names[need.expert.id]: need.paused_by for need in needs} == {
        "earlier": "Lee",
        "later": "Someone",
    }


async def _one_of_each(scene: Scene, person: Account, name: str) -> dict[str, str]:
    """An expert paused by *person*, one paused for its weekly budget, one that waits
    for approval, and one that needs nothing, each with a spend of its own; what each
    needs, by its id."""
    said = {}
    for state in ("by hand", "over budget", "past approval", "fine"):
        expert = await db.expert.create(
            data=cast(Any, _team_row(scene, f"Expert {uuid.uuid4().hex[:6]}"))
            | {"weeklyBudget": 40}
        )
        spent = 1 + uuid.uuid4().int % 40
        if state == "by hand":
            await team_experts.pause(
                person.user_id, scene.org_id, scene.squad, expert.id
            )
            said[expert.id] = f"resume {name} None/None"
        elif state == "over budget":
            await db.expert.update(
                where={"id": expert.id},
                data={"schedulesPausedAt": expert.createdAt},
            )
            reason = f"{WEEKLY_PAUSE_REASON_PREFIX} (60/40)"
            await db.expertpauseevent.create(
                data={"expertId": expert.id, "reason": reason}
            )
            spent += 100
            said[expert.id] = f"resume None {spent}/40"
        elif state == "past approval":
            spent += 200
            said[expert.id] = f"approve_more None {spent}/50"
        await add_weekly_spend(expert.id, spent)
    return said


async def _pauses(
    api: httpx.AsyncClient, scene: Scene, expert_id: str
) -> dict[str, Any]:
    """Why it is paused as each reads it, the same in the list as on its own page. The
    team is open meanwhile, so that the outsider reads it too, by looking at it."""
    team = {"id": scene.squad}
    await db.team.update(where=team, data={"joinPolicy": "OPEN"})
    told = {}
    for name in ("lead", "member", "owner", "outsider"):
        headers = scene.headers(scene.people()[name])
        page = await api.get(scene.experts(f"/{expert_id}"), headers=headers)
        listed = await api.get(scene.experts(), headers=headers)
        assert (page.status_code, listed.status_code) == (200, 200), page.text
        told[name] = page.json()["expert"]["pause"]
        [same] = [e for e in listed.json()["experts"] if e["id"] == expert_id]
        assert same["pause"] == told[name]
    await db.team.update(where=team, data={"joinPolicy": "PRIVATE"})
    return told


async def test_managers_set_when_it_waits_for_approval(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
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
        budgets = detail["expert"]["budgets"]
        assert budgets["approval_threshold_default"] == 50, "whatever its own is"
        return budgets["approval_threshold"], waits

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
    rows = await db.auditlog.find_many(
        where={"entityId": expert_id, "action": "TEAM_EXPERT_CHANGED"},
        order={"createdAt": "asc"},
    )
    assert [cast(dict[str, Any], row.afterJson) for row in rows] == [
        {"changed": ["approval_threshold"], "approvalThreshold": value}
        for value in (61, 60, 0, None)
    ]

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

    # An installation where nothing waits, unless somebody sets it.
    config = spend_approval.settings.config
    monkeypatch.setattr(config, "expert_spend_approval_threshold_default", 0)
    read = await api.get(
        scene.experts(f"/{expert_id}"), headers=scene.headers(scene.member)
    )
    budgets = read.json()["expert"]["budgets"]
    assert budgets["approval_threshold"] == 60
    assert budgets["approval_threshold_default"] is None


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
        "backend.api.features.experts.routine_responsibility.manages_team_experts",
        fails,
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


async def _marks(
    api: httpx.AsyncClient, scene: Scene, person: Account
) -> dict[str, bool | None]:
    """Per expert of the team, whether it needs someone responsible, to *person*."""
    headers = scene.headers(person)
    listed = await api.get(scene.experts(), headers=headers)
    assert listed.status_code == 200, listed.text
    experts = listed.json()["experts"]
    for expert in experts:
        one = await api.get(scene.experts(f"/{expert['id']}"), headers=headers)
        assert one.json()["expert"] == expert
    return {expert["id"]: expert["needs_someone_responsible"] for expert in experts}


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
