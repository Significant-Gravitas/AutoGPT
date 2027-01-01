"""Taking a skill off one's own expert, end to end through the real app: it needs no
plan, as no other removal does. Whatever else the same request would do needs one."""

from collections.abc import AsyncIterator, Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel

from backend.api.features.experts import experts_db
from backend.api.request_path.conftest import Account, Accounts
from backend.copilot.tools.skills import store_user_skill
from backend.data.db import prisma
from backend.data.org_plan import forget_org_plan
from backend.util import workspace

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Scene(BaseModel):
    owner: Account
    org_id: str
    general: str
    expert_id: str

    def headers(self, person: Account | None = None) -> dict[str, str]:
        return (person or self.owner).headers(self.org_id, self.general)


@pytest.fixture(autouse=True)
def plans_count(
    monkeypatch: pytest.MonkeyPatch,
    no_schedules: None,
    real_entitlement: None,
    set_platform_payment: Callable[[bool], None],
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    set_platform_payment(True)
    monkeypatch.setattr(workspace, "scan_content_safe", AsyncMock())


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts, plans_count: None) -> AsyncIterator[Scene]:
    """An organization whose plan has ended, and its owner's own expert, which has the
    skills "first" and "second-one"."""
    owner = await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await _plan(org_id, days=30)
    expert = await prisma.expert.create(
        data={
            "name": "Maria",
            "role": "",
            "identity": "",
            "ownerUserId": owner.user_id,
            "organizationId": org_id,
            "teamId": general,
        }
    )
    for name in ("first", "second-one"):
        await store_user_skill(
            owner.user_id,
            name=name,
            description="What it does",
            body="Its steps.",
            expert_id=expert.id,
        )
    await _plan(org_id, days=-1)
    yield Scene(owner=owner, org_id=org_id, general=general, expert_id=expert.id)
    await prisma.expert.delete_many(where={"id": expert.id})
    await _plan(org_id, days=None)


@pytest.mark.parametrize("days", [-1, None], ids=["ended", "never had one"])
@pytest.mark.parametrize(
    "asked, left",
    [
        ({"remove": ["first"]}, ["second-one"]),
        ({"remove": ["First"], "skills": ["second-one"]}, ["second-one"]),
        ({"remove": ["first"], "skills": ["Second One"]}, ["second-one"]),
        ({"remove": ["first", "second-one"]}, []),
        ({"remove": ["long gone"]}, ["first", "second-one"]),
    ],
)
async def test_taking_one_off_needs_no_plan(
    api: httpx.AsyncClient,
    scene: Scene,
    asked: dict[str, Any],
    left: list[str],
    days: int | None,
) -> None:
    await _plan(scene.org_id, days=days)

    answer = await _update(api, scene, asked)

    assert answer.status_code == 200, answer.text
    assert answer.json()["skills"] == left
    # What its chats read.
    assert await _in_its_folder(api, scene) == left


@pytest.mark.parametrize(
    "asked",
    [
        {"remove": ["first"], "skills": ["second-one", "third"]},
        {"remove": ["first"], "marketplace_listing_ids": ["a-listing"]},
        {"skills": ["third"]},
        {"skills": ["first"]},
        {},
    ],
)
async def test_whatever_isnt_only_a_removal_needs_a_plan_and_does_nothing(
    api: httpx.AsyncClient, scene: Scene, asked: dict[str, Any]
) -> None:
    answer = await _update(api, scene, asked)

    assert answer.status_code == 402, answer.text
    assert "plan has ended" in answer.json()["detail"]
    assert await _on_it(scene) == ["first", "second-one"]
    assert await _in_its_folder(api, scene) == ["first", "second-one"]


async def test_with_a_plan_one_request_still_does_both(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _plan(scene.org_id, days=30)
    await store_user_skill(
        scene.owner.user_id,
        name="third",
        description="What it does",
        body="Its steps.",
        organization_id=scene.org_id,
    )

    answer = await _update(api, scene, {"remove": ["first"], "skills": ["third"]})

    assert answer.status_code == 200, answer.text
    assert answer.json()["skills"] == ["second-one", "third"]


async def test_one_that_went_meanwhile_isnt_put_back(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The request keeps "second-one". Another one takes it off after this one has looked
    at the expert, and before this one writes."""
    take_off = experts_db._take_off

    async def after_another(*args: Any) -> None:
        monkeypatch.setattr(experts_db, "_take_off", take_off)
        other = await _update(api, scene, {"remove": ["second-one"]})
        assert other.status_code == 200, other.text
        await take_off(*args)

    monkeypatch.setattr(experts_db, "_take_off", after_another)
    answer = await _update(api, scene, {"remove": ["first"], "skills": ["second-one"]})

    assert (answer.status_code, answer.json()["skills"]) == (200, [])
    assert await _in_its_folder(api, scene) == []


async def test_only_ones_own_expert_loses_one(
    api: httpx.AsyncClient, accounts: Accounts, scene: Scene
) -> None:
    colleague = await accounts.personal()
    await accounts.join(colleague, scene.org_id, scene.general)

    answer = await _update(api, scene, {"remove": ["first"]}, colleague)

    assert answer.status_code == 404, answer.text
    assert await _on_it(scene) == ["first", "second-one"]


async def _update(
    api: httpx.AsyncClient,
    scene: Scene,
    asked: dict[str, Any],
    person: Account | None = None,
) -> httpx.Response:
    return await api.put(
        f"/api/experts/{scene.expert_id}/skills",
        json=asked,
        headers=scene.headers(person),
    )


async def _on_it(scene: Scene) -> list[str]:
    row = await prisma.expert.find_unique_or_raise(where={"id": scene.expert_id})
    return row.skills


async def _in_its_folder(api: httpx.AsyncClient, scene: Scene) -> list[str]:
    listed = await api.get(
        "/api/skills", params={"expert_id": scene.expert_id}, headers=scene.headers()
    )
    assert listed.status_code == 200, listed.text
    return sorted(
        skill["name"]
        for skill in listed.json()
        if skill["name"] in ("first", "second-one")
    )


async def _plan(org_id: str, *, days: int | None) -> None:
    """Let the organization's plan end in *days*, or take it away."""
    await prisma.organizationsubscription.delete_many(where={"organizationId": org_id})
    if days is not None:
        await prisma.organizationsubscription.create(
            data={
                "organizationId": org_id,
                "planTier": "BUSINESS",
                "status": "active",
                "seats": 6,
                "endsAt": datetime.now(UTC) + timedelta(days=days),
            }
        )
    forget_org_plan(org_id)
