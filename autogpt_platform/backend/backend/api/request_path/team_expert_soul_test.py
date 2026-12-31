"""Two people who manage a team's expert change its Soul: neither replaces what the other
saved without having seen it. Through the real routes and Postgres."""

import asyncio
import contextlib
from typing import Any

import httpx
import pytest

from backend.api.features.experts.avatar_catalog import DEFAULT_AVATAR_URL
from backend.api.features.experts.team_expert_writes import TeamExpertChange
from backend.api.request_path.conftest import Account
from backend.api.request_path.team_experts_test import (
    PROFILE,
    Scene,
    _hire,
    organizations_on,
    scene,
)
from backend.data.db import prisma

__all__ = ["organizations_on", "scene"]

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_a_soul_somebody_saved_meanwhile_is_not_replaced(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id, deputy = await _expert(api, scene), await _deputy(scene)
    read = await _soul(api, scene, expert_id)

    first = await _saves(api, scene, scene.lead, expert_id, read["soul_version"])
    assert first.status_code == 200, first.text
    saved = await _soul(api, scene, expert_id)
    assert first.json()["expert"]["soul_version"] == saved["soul_version"]
    others = {"identity": "You are Bo."}
    late = await _saves(api, scene, deputy, expert_id, read["soul_version"], **others)

    assert (late.status_code, late.json()["code"]) == (409, "soul_changed")
    assert late.json()["detail"] == (
        "This expert was changed since you opened it, so nothing was saved."
    )
    assert await _soul(api, scene, expert_id) == saved
    assert await _changes(expert_id) == [scene.lead.user_id]

    # Once they have seen it, it is theirs to replace.
    seen = await _saves(api, scene, deputy, expert_id, saved["soul_version"], **others)
    assert seen.status_code == 200, seen.text
    assert (await _soul(api, scene, expert_id))["identity"] == "You are Bo."


@pytest.mark.parametrize("version", [None, ""])
async def test_without_a_version_it_is_saved_as_before(
    api: httpx.AsyncClient, scene: Scene, version: str | None
) -> None:
    """An empty one says as little as none."""
    expert_id, deputy = await _expert(api, scene), await _deputy(scene)
    assert (await _saves(api, scene, scene.lead, expert_id, None)).status_code == 200

    late = await _saves(api, scene, deputy, expert_id, version, name="Bo")

    assert late.status_code == 200, late.text
    assert (await _soul(api, scene, expert_id))["name"] == "Bo"


async def test_the_same_save_sent_twice_is_not_somebody_elses(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Its answer was lost, or it was pressed twice. It leaves one line behind."""
    expert_id = await _expert(api, scene)
    version = (await _soul(api, scene, expert_id))["soul_version"]

    for _ in range(2):
        saved = await _saves(api, scene, scene.lead, expert_id, version)
        assert saved.status_code == 200, saved.text

    assert await _changes(expert_id) == [scene.lead.user_id]


async def test_a_save_that_changes_nothing_leaves_no_line(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = await _expert(api, scene)
    as_it_is = await _soul(api, scene, expert_id)

    for version in (as_it_is.pop("soul_version"), None, "old"):
        saved = await _saves(api, scene, scene.lead, expert_id, version, **as_it_is)
        assert saved.status_code == 200, saved.text

    assert await _changes(expert_id) == []


async def test_who_may_not_change_it_is_told_that_first(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = await _expert(api, scene)

    refused = await _saves(api, scene, scene.member, expert_id, "old")

    assert refused.status_code == 403, refused.text


async def test_the_version_changes_with_each_text_and_with_nothing_else(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = await _expert(api, scene)
    await _saves(api, scene, scene.lead, expert_id, None)
    versions = [(await _soul(api, scene, expert_id))["soul_version"]]
    anew: dict[str, str] = {}
    for text in PROFILE:
        # Only this one differs from the save before.
        anew[text] = "Anew"
        saved = await _saves(api, scene, scene.lead, expert_id, versions[-1], **anew)
        assert saved.status_code == 200, saved.text
        versions.append((await _soul(api, scene, expert_id))["soul_version"])
    assert len(set(versions)) == len(PROFILE) + 1

    for method, path, body in (
        ("PATCH", "/avatar", {"avatar_url": DEFAULT_AVATAR_URL}),
        ("PATCH", "/budget", {"daily_budget": 500}),
        ("POST", "/pause", None),
    ):
        answer = await api.request(
            method,
            scene.experts(f"/{expert_id}{path}"),
            json=body,
            headers=scene.headers(scene.lead),
        )
        assert answer.is_success, answer.text
        assert (await _soul(api, scene, expert_id))["soul_version"] == versions[-1]


async def test_of_two_saved_at_once_one_is_refused(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first waits until the second would write too: it may not get that far."""
    expert_id, deputy = await _expert(api, scene), await _deputy(scene)
    version = (await _soul(api, scene, expert_id))["soul_version"]
    update, both = TeamExpertChange.update, asyncio.Barrier(2)

    async def together(self: TeamExpertChange, *args: Any) -> Any:
        with contextlib.suppress(TimeoutError, asyncio.BrokenBarrierError):
            await asyncio.wait_for(both.wait(), 2)
        return await update(self, *args)

    monkeypatch.setattr(TeamExpertChange, "update", together)

    answers = await asyncio.gather(
        _saves(api, scene, scene.lead, expert_id, version, name="Ada"),
        _saves(api, scene, deputy, expert_id, version, name="Bo"),
    )

    assert sorted(answer.status_code for answer in answers) == [200, 409]
    [saved] = [answer.json()["expert"] for answer in answers if answer.is_success]
    assert (await _soul(api, scene, expert_id))["name"] == saved["name"]


async def _expert(api: httpx.AsyncClient, scene: Scene) -> str:
    return (await _hire(api, scene)).json()["expert"]["id"]


async def _deputy(scene: Scene) -> Account:
    """The team's other admin."""
    row = await prisma.teammember.find_first_or_raise(
        where={
            "teamId": scene.squad,
            "isAdmin": True,
            "NOT": [{"userId": scene.lead.user_id}],
        }
    )
    return scene.lead.model_copy(update={"user_id": row.userId})


async def _soul(api: httpx.AsyncClient, scene: Scene, expert_id: str) -> dict[str, str]:
    read = await api.get(
        scene.experts(f"/{expert_id}"), headers=scene.headers(scene.lead)
    )
    expert = read.json()["expert"]
    return {name: expert[name] for name in (*PROFILE, "soul_version")}


async def _saves(
    api: httpx.AsyncClient,
    scene: Scene,
    person: Account,
    expert_id: str,
    version: str | None,
    **texts: str,
) -> httpx.Response:
    sent = PROFILE | texts | ({} if version is None else {"soul_version": version})
    return await api.patch(
        scene.experts(f"/{expert_id}/profile"),
        json=sent,
        headers=scene.headers(person),
    )


async def _changes(expert_id: str) -> list[str]:
    rows = await prisma.auditlog.find_many(
        where={"entityId": expert_id, "action": "TEAM_EXPERT_CHANGED"}
    )
    return [str(row.actorUserId) for row in rows]
