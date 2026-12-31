"""How much of each limit a team's expert has used, and when each counts from zero
again, as those who read its limits read it. Through the real app and Redis."""

from datetime import datetime, timedelta
from itertools import chain, repeat
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from backend.api.features.experts import spend_approval
from backend.api.request_path.conftest import Account
from backend.api.request_path.team_expert_runs_test import (
    MID_WINDOW,
    clock_mid_window,
)
from backend.api.request_path.team_experts_test import (
    Scene,
    _hire,
    organizations_on,
    scene,
)
from backend.data import expert_spend
from backend.data.db import prisma
from backend.data.expert_spend import add_weekly_spend, window_end

__all__ = ["clock_mid_window", "organizations_on", "scene"]

pytestmark = pytest.mark.asyncio(loop_scope="session")

NONE_USED = {"weekly": 0, "daily": 0, "five_hour": 0}


async def test_everybody_who_reads_its_limits_reads_what_is_used_of_them(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    other_id = (
        await api.post(
            scene.experts("/raise"),
            json={"name": "Bo"},
            headers=scene.headers(scene.lead),
        )
    ).json()["expert"]["id"]
    assert _used(await _read(api, scene, scene.member, expert_id)) == NONE_USED

    await add_weekly_spend(expert_id, 41.2)

    # The organization's owner and an admin of it aren't in the team.
    admin = await _an_admin(scene)
    everything = {"weekly": 42, "daily": 42, "five_hour": 42}
    for person in (scene.lead, scene.member, scene.owner, admin):
        used = await _read(api, scene, person, expert_id)
        assert _used(used) == everything
        assert _used(await _read(api, scene, person, other_id)) == NONE_USED
    now = MID_WINDOW
    members = await _read(api, scene, scene.member, expert_id)
    ends = {
        name: datetime.fromisoformat(one["from_zero_at"])
        for name, one in members.items()
    }
    assert ends == {
        "weekly": window_end("week", now),
        "daily": window_end("day", now),
        "five_hour": window_end("fivehour", now),
    }
    assert timedelta() < ends["five_hour"] - now <= timedelta(hours=5)

    # Somebody who only looks at an open team reads neither the limits nor this.
    await prisma.orgmember.update_many(
        where={"orgId": scene.org_id, "userId": admin.user_id}, data={"isAdmin": False}
    )
    await prisma.team.update(where={"id": scene.squad}, data={"joinPolicy": "OPEN"})
    looked = await _detail(api, scene, scene.outsider, expert_id)
    assert (looked["expert"]["budgets"], looked["limits_used"]) == (None, None)


async def test_what_cant_be_read_is_not_known_rather_than_nothing(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    _approval_from(monkeypatch, 50)
    await add_weekly_spend(expert_id, 60)
    monkeypatch.setattr(
        expert_spend, "get_redis_async", AsyncMock(side_effect=ConnectionError())
    )

    detail = await _detail(api, scene, scene.lead, expert_id)

    assert _used(detail["limits_used"]) == {
        "weekly": None,
        "daily": None,
        "five_hour": None,
    }
    assert detail["limits_used"]["daily"]["from_zero_at"]
    # Work isn't held up for it either.
    assert detail["waits_for_spend_approval"] is False


async def test_what_is_used_and_whether_it_waits_are_of_one_moment(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read as the day ends, they aren't of two days."""
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    _approval_from(monkeypatch, 50)
    await add_weekly_spend(expert_id, 60)
    next_day = MID_WINDOW + timedelta(days=1)

    async def read_as_the_day_ends() -> tuple[int, bool]:
        times = chain([MID_WINDOW], repeat(next_day))
        monkeypatch.setattr(expert_spend, "spend_now", lambda: next(times))
        detail = await _detail(api, scene, scene.lead, expert_id)
        monkeypatch.setattr(expert_spend, "spend_now", lambda: MID_WINDOW)
        used: int = detail["limits_used"]["daily"]["used"]
        return used, detail["waits_for_spend_approval"]

    assert await read_as_the_day_ends() == (60, True)
    # So is an approval, which holds for that day.
    assert await expert_spend.approve_spend(expert_id, "day")
    assert await read_as_the_day_ends() == (60, False)


@pytest.mark.parametrize(("window", "waits"), [("week", True), ("day", False)])
async def test_it_waits_by_the_window_that_approval_counts_in(
    api: httpx.AsyncClient,
    scene: Scene,
    monkeypatch: pytest.MonkeyPatch,
    window: str,
    waits: bool,
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    _approval_from(monkeypatch, 50, window)
    await add_weekly_spend(expert_id, 60)
    assert await expert_spend.reset_window_spend(expert_id, "day")

    detail = await _detail(api, scene, scene.lead, expert_id)

    assert detail["waits_for_spend_approval"] is waits


async def test_a_reset_begins_one_of_them_at_zero_and_a_resume_all(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    lead = scene.headers(scene.lead)
    await add_weekly_spend(expert_id, 40)

    reset = await api.post(
        scene.experts(f"/{expert_id}/budget/reset"),
        json={"window": "day"},
        headers=lead,
    )
    assert reset.status_code == 200, reset.text
    # The answer says so already.
    assert _used(reset.json()["limits_used"]) == {
        "weekly": 40,
        "daily": 0,
        "five_hour": 40,
    }

    for step in ("pause", "resume"):
        done = await api.post(scene.experts(f"/{expert_id}/{step}"), headers=lead)
        assert done.status_code == 200, done.text
    assert _used(done.json()["limits_used"]) == NONE_USED


def _approval_from(
    monkeypatch: pytest.MonkeyPatch, credits: int, window: str = "day"
) -> None:
    """Paid work waits for approval from *credits* in the *window* on."""
    config = spend_approval.settings.config
    monkeypatch.setattr(config, "enable_credit", True)
    monkeypatch.setattr(config, "expert_spend_approval_threshold_default", credits)
    monkeypatch.setattr(config, "expert_spend_approval_window", window)


async def _an_admin(scene: Scene) -> Account:
    """The outsider, once they are an admin of the organization."""
    await prisma.orgmember.update_many(
        where={"orgId": scene.org_id, "userId": scene.outsider.user_id},
        data={"isAdmin": True},
    )
    return scene.outsider


def _used(limits: dict[str, Any]) -> dict[str, int | None]:
    return {name: one["used"] for name, one in limits.items()}


async def _read(
    api: httpx.AsyncClient, scene: Scene, person: Account, expert_id: str
) -> dict[str, Any]:
    return (await _detail(api, scene, person, expert_id))["limits_used"]


async def _detail(
    api: httpx.AsyncClient, scene: Scene, person: Account, expert_id: str
) -> dict[str, Any]:
    read = await api.get(scene.experts(f"/{expert_id}"), headers=scene.headers(person))
    assert read.status_code == 200, read.text
    return read.json()
