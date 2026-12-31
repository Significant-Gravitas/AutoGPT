"""How much of each limit a team's expert has used, and when each counts from zero
again, as those who read its limits read it. Through the real app and Redis."""

from datetime import datetime, timedelta
from typing import Any

import httpx
import pytest

from backend.api.features.experts import team_experts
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
from backend.data.db import prisma
from backend.data.expert_spend import add_weekly_spend, window_end

__all__ = ["clock_mid_window", "organizations_on", "scene"]

pytestmark = pytest.mark.asyncio(loop_scope="session")

NONE_USED = {"weekly": 0, "daily": 0, "five_hour": 0}


@pytest.fixture(autouse=True)
def read_mid_window(monkeypatch: pytest.MonkeyPatch, clock_mid_window: None) -> None:
    monkeypatch.setattr(team_experts, "spend_now", lambda: MID_WINDOW)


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

    everything = {"weekly": 42, "daily": 42, "five_hour": 42}
    for person in (scene.lead, scene.member, scene.owner):
        used = await _read(api, scene, person, expert_id)
        assert _used(used) == everything
        assert _used(await _read(api, scene, person, other_id)) == NONE_USED
    now = MID_WINDOW
    ends = {
        name: datetime.fromisoformat(one["from_zero_at"]) for name, one in used.items()
    }
    assert ends == {
        "weekly": window_end("week", now),
        "daily": window_end("day", now),
        "five_hour": window_end("fivehour", now),
    }
    assert timedelta() < ends["five_hour"] - now <= timedelta(hours=5)

    # Somebody who only looks at an open team reads neither the limits nor this.
    await prisma.team.update(where={"id": scene.squad}, data={"joinPolicy": "OPEN"})
    looked = await _detail(api, scene, scene.outsider, expert_id)
    assert (looked["expert"]["budgets"], looked["limits_used"]) == (None, None)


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


def _used(limits: dict[str, Any]) -> dict[str, int]:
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
