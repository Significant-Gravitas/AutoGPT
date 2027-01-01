"""What is reported of a team's limits on experts, end to end through the real app,
Postgres and Redis; only the sending of the event is replaced."""

import asyncio
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OwnerType, ResourceVisibility
from pydantic import BaseModel

from backend.api.features.experts import team_expert_hiring, team_expert_limits
from backend.api.features.experts.errors import TEAM_EXPERT_LIMITS
from backend.api.features.experts.team_expert_limits import near_limit_key
from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma
from backend.data.redis_client import get_redis_async
from backend.util.posthog_events import PostHogEvent

pytestmark = pytest.mark.asyncio(loop_scope="session")

Sent = list[tuple[str, str, dict[str, Any]]]


class Team(BaseModel):
    lead: Account
    org_id: str
    id: str

    async def has(self, count: int, **changed: Any) -> None:
        """*count* more experts it made."""
        await prisma.expert.create_many(
            data=[
                {
                    "name": f"Expert {n}",
                    "role": "Marketing",
                    "identity": "You are an expert.",
                    "ownerType": OwnerType.TEAM,
                    "visibility": ResourceVisibility.TEAM,
                    "organizationId": self.org_id,
                    "teamId": self.id,
                    **changed,
                }
                for n in range(count)
            ]
        )

    def reported(self, kind: str, count: int, limit: int) -> dict[str, Any]:
        """No names, of the team or of anybody."""
        return {
            "limit_kind": kind,
            "count": count,
            "limit": limit,
            "team_id": self.id,
            "organization_id": self.org_id,
        }


@pytest.fixture(autouse=True)
def limits(monkeypatch: pytest.MonkeyPatch, no_schedules: None) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setitem(TEAM_EXPERT_LIMITS, "at_work", 5)
    monkeypatch.setitem(TEAM_EXPERT_LIMITS, "made", 10)
    # So that a slow machine doesn't lose a report.
    monkeypatch.setattr(team_expert_limits, "REPORT_TIMEOUT_SECONDS", 60)


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> Sent:
    events: Sent = []

    def takes(user_id: str, event: PostHogEvent, data: dict[str, Any]) -> bool:
        events.append((user_id, event.value, data))
        return True

    monkeypatch.setattr(team_expert_limits, "emit_funnel_event", takes)
    return events


@pytest_asyncio.fixture(loop_scope="session")
async def team(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Team]:
    reported = set[str]()

    def key_of(*what: Any) -> str:
        reported.add(key := near_limit_key(*what))
        return key

    monkeypatch.setattr(team_expert_limits, "near_limit_key", key_of)
    lead = await accounts.personal()
    org_id, _ = await accounts.team_org(lead)
    made = Team(lead=lead, org_id=org_id, id=await accounts.team(org_id, lead))
    try:
        yield made
    finally:
        await prisma.expert.delete_many(where={"organizationId": org_id})
        redis = await get_redis_async()
        for key in reported:
            await redis.delete(key)


async def test_a_team_near_the_limit_at_work_is_reported_once(
    api: httpx.AsyncClient, team: Team, sent: Sent
) -> None:
    await team.has(2)
    assert (await _raise(api, team)).status_code == 200
    assert sent == []

    assert (await _raise(api, team)).status_code == 200
    near = (team.lead.user_id, "team_experts_near_limit")
    assert sent == [(*near, team.reported("at_work", 4, 5))]

    # Down and up again: it stays the one report.
    assert (await _raise(api, team)).status_code == 200
    await prisma.expert.delete_many(where={"teamId": team.id})
    await team.has(3)
    assert (await _raise(api, team)).status_code == 200
    assert len(sent) == 1


async def test_a_team_near_a_higher_limit_is_reported_again(
    api: httpx.AsyncClient, team: Team, sent: Sent, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(TEAM_EXPERT_LIMITS, "made", 100)
    await team.has(3)
    assert (await _raise(api, team)).status_code == 200
    monkeypatch.setitem(TEAM_EXPERT_LIMITS, "at_work", 10)
    assert (await _raise(api, team)).status_code == 200
    assert len(sent) == 1

    await team.has(2)
    assert (await _raise(api, team)).status_code == 200

    near = (team.lead.user_id, "team_experts_near_limit")
    assert sent == [
        (*near, team.reported("at_work", 4, 5)),
        (*near, team.reported("at_work", 8, 10)),
    ]


async def test_archived_ones_count_only_as_made(
    api: httpx.AsyncClient, team: Team, sent: Sent
) -> None:
    await team.has(7, isArchived=True)

    assert (await _raise(api, team)).status_code == 200

    near = (team.lead.user_id, "team_experts_near_limit")
    assert sent == [(*near, team.reported("made", 8, 10))]


async def test_a_team_near_both_limits_at_once_is_reported_for_each(
    api: httpx.AsyncClient, team: Team, sent: Sent
) -> None:
    await team.has(3)
    await team.has(4, isArchived=True)

    assert (await _raise(api, team)).status_code == 200

    assert [data for _, _, data in sent] == [
        team.reported("at_work", 4, 5),
        team.reported("made", 8, 10),
    ]


async def test_hires_from_the_roster_count_only_at_work(
    api: httpx.AsyncClient,
    team: Team,
    sent: Sent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    template = await prisma.expert.create(
        data={
            "name": "Maria",
            "role": "Marketing",
            "identity": "You are Maria.",
            "isTemplate": True,
        }
    )
    try:
        await team.has(2)
        await team.has(4, isArchived=True)

        async def hire() -> None:
            hired = await api.post(
                _experts(team, "/hire"),
                json={"template_id": template.id},
                headers=team.lead.headers(team.org_id, team.id),
            )
            assert hired.status_code == 200, hired.text

        await hire()
        await team.has(1)
        # It has that one already: nobody came.
        await hire()
        assert sent == []

        await prisma.expert.update_many(
            where={"teamId": team.id, "sourceTemplateId": template.id},
            data={"isArchived": True},
        )
        # Reported whatever becomes of its setup.
        with monkeypatch.context() as failing:
            failing.setattr(
                team_expert_hiring, "claim_setup", AsyncMock(side_effect=OSError("no"))
            )
            with pytest.raises(OSError):
                await hire()
        near = (team.lead.user_id, "team_experts_near_limit")
        assert sent == [(*near, team.reported("at_work", 4, 5))]
    finally:
        await prisma.expert.delete_many(where={"organizationId": team.org_id})
        await prisma.expert.delete_many(where={"id": template.id})


@pytest.mark.parametrize(
    "kind, count, archived", [("at_work", 5, False), ("made", 10, True)]
)
async def test_each_refusal_at_a_limit_is_reported(
    api: httpx.AsyncClient,
    team: Team,
    sent: Sent,
    kind: str,
    count: int,
    archived: bool,
) -> None:
    await team.has(count, isArchived=archived)

    refused = [await _raise(api, team) for _ in range(2)]

    assert [answer.status_code for answer in refused] == [409, 409]
    hit = (team.lead.user_id, "team_experts_limit_hit")
    assert sent == [(*hit, team.reported(kind, count, count))] * 2


@pytest.mark.parametrize("redis", ["down", "hanging"])
async def test_a_report_that_fails_costs_no_hire(
    api: httpx.AsyncClient,
    team: Team,
    sent: Sent,
    monkeypatch: pytest.MonkeyPatch,
    redis: str,
) -> None:
    async def fails() -> None:
        if redis == "down":
            raise ConnectionError(redis)
        await asyncio.Event().wait()

    await team.has(3)
    with monkeypatch.context() as down:
        down.setattr(team_expert_limits, "get_redis_async", fails)
        down.setattr(team_expert_limits, "REPORT_TIMEOUT_SECONDS", 0.5)
        assert (await _raise(api, team)).status_code == 200
    assert sent == []

    # The next one sends it.
    assert (await _raise(api, team)).status_code == 200
    assert [data["count"] for _, _, data in sent] == [5]


async def test_a_report_nobody_took_is_sent_by_the_next_hire(
    api: httpx.AsyncClient,
    team: Team,
    sent: Sent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PostHog is off, or its client let the event go."""
    await team.has(3)
    with monkeypatch.context() as off:
        off.setattr(team_expert_limits, "emit_funnel_event", lambda *_: False)
        assert (await _raise(api, team)).status_code == 200

    assert (await _raise(api, team)).status_code == 200
    assert [data["count"] for _, _, data in sent] == [5]


async def test_a_report_that_is_kept_without_an_answer_was_sent(
    api: httpx.AsyncClient,
    team: Team,
    sent: Sent,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Redis keeps that it was sent, and its answer doesn't come in time."""
    redis = await get_redis_async()

    class KeepsUnanswered:
        exists = redis.exists

        async def set(self, *args: Any, **kwargs: Any) -> None:
            await redis.set(*args, **kwargs)
            raise TimeoutError

    await team.has(3)
    with monkeypatch.context() as hanging:
        hanging.setattr(
            team_expert_limits,
            "get_redis_async",
            AsyncMock(return_value=KeepsUnanswered()),
        )
        assert (await _raise(api, team)).status_code == 200
    assert [data["count"] for _, _, data in sent] == [4]

    assert (await _raise(api, team)).status_code == 200
    assert len(sent) == 1


def _experts(team: Team, path: str) -> str:
    return f"/api/orgs/{team.org_id}/workspaces/{team.id}/experts{path}"


async def _raise(api: httpx.AsyncClient, team: Team) -> httpx.Response:
    return await api.post(
        _experts(team, "/raise"),
        json={"name": "Ada"},
        headers=team.lead.headers(team.org_id, team.id),
    )
