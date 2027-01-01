"""What an organization's owner and admins may do with a team's experts and
connections, end to end through the real app and Postgres.

In the team, whatever their role there, they manage its experts and add and give
its connections as its admins do. Outside it they pause and archive its experts
and remove its connections, and nothing else. An open team is no different from a
private one, and nobody else gains anything.
"""

import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal
from unittest.mock import AsyncMock

import httpx
import pytest
import pytest_asyncio
from pydantic import SecretStr

from backend.api.features.experts import team_expert_writes
from backend.api.features.experts.avatar_catalog import DEFAULT_AVATAR_URL
from backend.api.features.experts.team_routine_runs import team_routine_to_run
from backend.api.features.library import db as library_db
from backend.api.request_path.billing_manager_test import _team_workflow
from backend.api.request_path.conftest import Account, Accounts
from backend.api.request_path.team_expert_attention_test import _needs
from backend.api.request_path.team_expert_routines_test import DIGEST, chats_on
from backend.api.request_path.team_experts_test import (
    PROFILE,
    Scene,
    _state,
    organizations_on,
    scene,
)
from backend.data.db import prisma
from backend.data.model import APIKeyCredentials
from backend.data.user import set_user_credentials

__all__ = ["chats_on", "organizations_on", "scene"]

pytestmark = [
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("chats_on"),
]

Call = tuple[str, str, dict[str, Any] | None]
JoinPolicy = Literal["OPEN", "PRIVATE"]
# What leaves an expert with less to do, which takes no joining.
STOPPING = {"read", "routines", "switch routine off", "pause", "archive"}
MANAGING = {
    "hire": 200,
    "raise": 200,
    "profile": 200,
    "picture": 200,
    "mode": 200,
    "budget": 200,
    "reset limit": 200,
    "approve spending": 200,
    "add workflow": 200,
    "remove workflow": 204,
    "give connection": 200,
    "take connection": 204,
    "add routine": 200,
    "change routine": 200,
    "switch routine on": 200,
    "switch routine off": 200,
    "remove routine": 204,
    "routines": 200,
    "read": 200,
    "pause": 200,
    "resume": 200,
    "archive": 204,
}


class Company(Scene):
    """Squad's organization, with an admin and a billing manager of it. They
    are in General only, as its owner is."""

    admin: Account
    billing: Account

    def shared(self, path: str = "") -> str:
        return f"/api/integrations/shared-credentials{path}"


@pytest_asyncio.fixture(loop_scope="session")
async def company(accounts: Accounts, scene: Scene) -> AsyncIterator[Company]:
    admin, billing = await accounts.personal(), await accounts.personal()
    for person, role in ((admin, "isAdmin"), (billing, "isBillingManager")):
        await accounts.join(person, scene.org_id, scene.general)
        await prisma.orgmember.update_many(
            where={"orgId": scene.org_id, "userId": person.user_id},
            data={role: True},
        )
    try:
        yield Company(**scene.model_dump(), admin=admin, billing=billing)
    finally:
        await prisma.integrationcredential.delete_many(
            where={"organizationId": scene.org_id}
        )


@pytest.mark.parametrize("policy", ["OPEN", "PRIVATE"])
async def test_in_the_team_they_manage_its_experts_and_outside_it_only_stop_them(
    api: httpx.AsyncClient, company: Company, policy: JoinPolicy
) -> None:
    await _set_policy(company, policy)
    owner, admin = company.owner, company.admin

    only_stop = {
        call: status if call in STOPPING else 403 for call, status in MANAGING.items()
    }
    for person in (owner, admin):
        assert await _answers(api, company, person) == only_stop
        assert await _permissions(api, company, person) == ("view", False, True)
        await _joins(api, company, person)
        # In it as a plain member: the team's own role stays what it is.
        assert await _permissions(api, company, person) == ("team_member", True, True)
        assert await _answers(api, company, person) == MANAGING
    assert await _answers(api, company, company.lead) == MANAGING


@pytest.mark.parametrize("policy", ["OPEN", "PRIVATE"])
async def test_nobody_else_manages_a_teams_experts(
    api: httpx.AsyncClient, company: Company, policy: JoinPolicy
) -> None:
    """A plain member of the team, a billing manager in it and out of it, a
    member outside it, someone in another organization, and an admin who was
    in the team until a moment ago."""
    await _set_policy(company, policy)
    await _joins(api, company, company.admin)
    await _removed_from_the_organization(api, company, company.admin)

    in_team = {call: 200 if call in ("read", "routines") else 403 for call in MANAGING}
    looks = {call: 200 if call == "read" else 403 for call in MANAGING}
    outside = looks if policy == "OPEN" else dict.fromkeys(MANAGING, 404)
    refused = dict.fromkeys(MANAGING, 403)
    for person, expected in (
        (company.member, in_team),
        (company.outsider, outside),
        (company.billing, outside),
        (company.stranger, refused),
        (company.admin, refused),
    ):
        assert await _answers(api, company, person, changes=False) == expected
    await _joins(api, company, company.billing)
    assert await _answers(api, company, company.billing, changes=False) == in_team


async def test_the_refusal_says_whom_to_ask_or_to_join(
    api: httpx.AsyncClient, company: Company
) -> None:
    async def hired_by(person: Account) -> httpx.Response:
        return await api.post(
            company.experts("/hire"),
            json={"template_id": company.template_id},
            headers=company.headers(person),
        )

    refused, outside = await hired_by(company.member), await hired_by(company.owner)

    assert refused.json()["detail"] == team_expert_writes.ROLE_REFUSES
    assert "an owner or admin of your organization" in team_expert_writes.ROLE_REFUSES
    assert outside.json()["detail"] == team_expert_writes.JOIN_FIRST


async def test_an_admins_routine_and_home_go_by_their_role_as_it_is_now(
    api: httpx.AsyncClient, company: Company
) -> None:
    """The routine an admin switched on runs on their say. Once they are no
    admin it doesn't, and whoever manages the experts is told on Home."""
    admin = company.admin
    expert_id = await _raised(api, company)
    routine_id = await _routine(api, company, expert_id)
    switch_on = company.experts(f"/{expert_id}/routines/{routine_id}/enable")

    outside = await api.post(switch_on, headers=company.headers(admin))
    await _joins(api, company, admin)
    switched = await api.post(switch_on, headers=company.headers(admin))
    assert (outside.status_code, switched.status_code) == (403, 200), switched.text
    assert switched.json()["routine"]["responsible_user_id"] == admin.user_id
    assert (await team_routine_to_run(routine_id)).run is not None

    # A pause is theirs to end, so it is on their Home, and not on the Home of
    # the owner, who is outside the team.
    await api.post(
        company.experts(f"/{expert_id}/pause"), headers=company.headers(company.owner)
    )
    assert await _wanted(api, company, admin) == ["resume"]
    assert await _wanted(api, company, company.owner) == []
    resumed = await api.post(
        company.experts(f"/{expert_id}/resume"), headers=company.headers(admin)
    )
    assert resumed.status_code == 200, resumed.text

    demoted = await api.patch(
        f"/api/orgs/{company.org_id}/members/{admin.user_id}",
        json={"is_admin": False},
        headers=company.headers(company.owner),
    )
    assert demoted.status_code == 200, demoted.text
    assert (await team_routine_to_run(routine_id)).not_now == "not_a_manager"
    assert await _permissions(api, company, admin) == ("team_member", False, False)
    assert await _wanted(api, company, admin) == []
    assert await _wanted(api, company, company.lead) == ["take_over"]


@pytest.mark.parametrize("policy", ["OPEN", "PRIVATE"])
async def test_in_the_team_they_connect_accounts_for_it_and_outside_only_remove_them(
    api: httpx.AsyncClient, company: Company, policy: JoinPolicy
) -> None:
    await _set_policy(company, policy)
    for person in (company.owner, company.admin):
        outside = await _connection_answers(api, company, person)
        await _joins(api, company, person)
        inside = await _connection_answers(api, company, person)

        assert outside == {"add": 403, "give": 403, "uses": False, "remove": 200}
        assert inside == {"add": 201, "give": 200, "uses": True, "remove": 200}
        await _leaves(api, company, person)
        assert await _connection_answers(api, company, person) == outside
    assert await _connection_answers(api, company, company.lead) == inside


async def test_an_admin_no_more_connects_accounts_for_a_team_as_its_member_does(
    api: httpx.AsyncClient, company: Company
) -> None:
    await _joins(api, company, company.admin)
    demoted = await api.patch(
        f"/api/orgs/{company.org_id}/members/{company.admin.user_id}",
        json={"is_admin": False},
        headers=company.headers(company.owner),
    )
    assert demoted.status_code == 200, demoted.text

    answers = await _connection_answers(api, company, company.admin)

    assert answers == {"add": 403, "give": 403, "uses": True, "remove": 403}
    assert answers == await _connection_answers(api, company, company.member)


async def test_nobody_else_connects_accounts_for_a_team(
    api: httpx.AsyncClient, company: Company
) -> None:
    await _joins(api, company, company.admin)
    await _removed_from_the_organization(api, company, company.admin)
    await _joins(api, company, company.billing)

    in_team = {"add": 403, "give": 403, "uses": True, "remove": 403}
    unseen = {"add": 403, "give": 403, "uses": False, "remove": 404}
    unknown = {"add": 404, "give": 404, "uses": False, "remove": 404}
    refused = {"add": 403, "give": 403, "uses": False, "remove": 403}
    for person, expected in (
        (company.member, in_team),
        (company.billing, in_team),
        (company.outsider, unseen),
        # Asks from an organization of their own.
        (company.stranger, unknown),
        (company.admin, refused),
    ):
        assert await _connection_answers(api, company, person) == expected


async def test_the_teams_other_things_stay_its_admins_to_delete(
    api: httpx.AsyncClient, company: Company, monkeypatch: pytest.MonkeyPatch
) -> None:
    scheduler = AsyncMock()
    scheduler.get_graph_execution_schedules.return_value = []
    monkeypatch.setattr(library_db, "get_scheduler_client", lambda: scheduler)
    workflow = await _team_workflow(company.lead, company.org_id, company.squad)
    entry = f"/api/library/agents/{workflow.library_agent_id}"
    await _joins(api, company, company.owner)

    async def deletes(person: Account) -> int:
        in_squad = person.headers(company.org_id, company.squad)
        return (await api.delete(entry, headers=in_squad)).status_code

    assert await deletes(company.owner) == 403
    assert await deletes(company.lead) == 204


async def _answers(
    api: httpx.AsyncClient, company: Company, person: Account, *, changes: bool = True
) -> dict[str, int]:
    """What each call answers *person*, on an expert of its own that the team's
    admin raised with a workflow, a connection and a routine. Without
    *changes*, nothing they did changed anything."""
    expert_id = await _raised(api, company)
    calls = await _calls(api, company, expert_id)
    before = await _everything(company, expert_id)

    answers = {}
    for name, (method, path, body) in calls.items():
        answered = await api.request(
            method, company.experts(path), json=body, headers=company.headers(person)
        )
        answers[name] = answered.status_code

    if not changes:
        assert await _everything(company, expert_id) == before
    await prisma.expert.delete_many(where={"teamId": company.squad})
    return answers


async def _calls(
    api: httpx.AsyncClient, company: Company, expert_id: str
) -> dict[str, Call]:
    """Everything a team's admin does with an expert, archiving it last."""
    one = f"/{expert_id}"
    lead = company.headers(company.lead)
    given, other = [
        await _add_connection(api, company, company.lead, company.squad)
        for _ in range(2)
    ]
    connection_ids = [answered.json()["id"] for answered in (given, other)]
    granted = await api.post(
        company.experts(f"{one}/connections"),
        json={"credential_id": connection_ids[0]},
        headers=lead,
    )
    installed = await api.post(
        company.experts(f"{one}/workflows"),
        json={"store_listing_version_id": company.listing_id},
        headers=lead,
    )
    assert (granted.status_code, installed.status_code) == (200, 200), installed.text
    workflow_id = installed.json()["expert"]["workflows"][0]["id"]
    routine = f"{one}/routines/{await _routine(api, company, expert_id)}"
    return {
        "read": ("GET", one, None),
        "hire": ("POST", "/hire", {"template_id": company.template_id}),
        "raise": ("POST", "/raise", {"name": "Bo"}),
        "profile": ("PATCH", f"{one}/profile", PROFILE),
        "picture": ("PATCH", f"{one}/avatar", {"avatar_url": DEFAULT_AVATAR_URL}),
        "mode": ("PATCH", f"{one}/mode", {"autopilot_mode": "ask_first"}),
        "budget": ("PATCH", f"{one}/budget", {"daily_budget": 500}),
        "reset limit": ("POST", f"{one}/budget/reset", {"window": "day"}),
        "approve spending": ("POST", f"{one}/spending/approve", None),
        "add workflow": (
            "POST",
            f"{one}/workflows",
            {"store_listing_version_id": company.other_listing_id},
        ),
        "remove workflow": ("DELETE", f"{one}/workflows/{workflow_id}", None),
        "give connection": (
            "POST",
            f"{one}/connections",
            {"credential_id": connection_ids[1]},
        ),
        "take connection": ("DELETE", f"{one}/connections/{connection_ids[0]}", None),
        "routines": ("GET", f"{one}/routines", None),
        "add routine": ("POST", f"{one}/routines", {**DIGEST, "title": "Another"}),
        "change routine": ("PATCH", routine, {"title": "Other"}),
        "switch routine on": ("POST", f"{routine}/enable", None),
        "switch routine off": ("POST", f"{routine}/disable", None),
        "remove routine": ("DELETE", routine, None),
        "pause": ("POST", f"{one}/pause", None),
        "resume": ("POST", f"{one}/resume", None),
        "archive": ("DELETE", one, None),
    }


async def _everything(company: Company, expert_id: str) -> object:
    routines = await prisma.expertroutine.find_many(where={"expertId": expert_id})
    return await _state(company, expert_id), [row.model_dump() for row in routines]


async def _connection_answers(
    api: httpx.AsyncClient, company: Company, person: Account
) -> dict[str, int | bool]:
    """Adding a connection for Squad, giving it one of their own, whether
    Squad's are in their list, and removing one its admin added."""
    kept = await _add_connection(api, company, company.lead, company.squad)
    connection = f"/{kept.json()['id']}"
    headers = company.headers(person)

    before = await _saved_connections(company, person)
    added = await _add_connection(api, company, person, company.squad)
    new = await _saved_connections(company, person) - before
    # A refused one is saved nowhere: not for the team, nor as their own.
    assert new == ({added.json()["id"]} if added.status_code == 201 else set())
    own = APIKeyCredentials(provider="openai", api_key=SecretStr("sk-mine"))
    await set_user_credentials(person.user_id, [own], company.org_id)
    given = await _give(api, company, person, own.id)
    listed = await api.get(
        company.shared(), params={"team_id": company.squad}, headers=headers
    )
    uses = listed.status_code == 200 and kept.json()["id"] in [
        connection["id"] for connection in listed.json()
    ]
    removed = await api.delete(company.shared(connection), headers=headers)

    row = await prisma.integrationcredential.find_unique_or_raise(where={"id": own.id})
    moved = (str(row.ownerType), row.teamId) == ("TEAM", company.squad)
    assert moved is (given.status_code == 200)
    kept_row = await prisma.integrationcredential.find_unique_or_raise(
        where={"id": kept.json()["id"]}
    )
    assert (kept_row.status == "revoked") is (removed.status_code == 200)
    return {
        "add": added.status_code,
        "give": given.status_code,
        "uses": uses,
        "remove": removed.status_code,
    }


async def _saved_connections(company: Company, person: Account) -> set[str]:
    """Every one in the organization, and of theirs anywhere."""
    rows = await prisma.integrationcredential.find_many(
        where={
            "OR": [
                {"organizationId": company.org_id},
                {"ownerId": person.user_id},
                {"createdByUserId": person.user_id},
            ]
        }
    )
    return {row.id for row in rows}


async def _give(
    api: httpx.AsyncClient, company: Company, person: Account, credential_id: str
) -> httpx.Response:
    return await api.post(
        f"/api/integrations/credentials/{credential_id}/give",
        json={"team_id": company.squad},
        headers=company.headers(person),
    )


async def _add_connection(
    api: httpx.AsyncClient, company: Company, person: Account, team_id: str
) -> httpx.Response:
    return await api.post(
        "/api/integrations/openai/shared-credentials",
        json={
            "team_id": team_id,
            "credentials": {
                "type": "api_key",
                "provider": "openai",
                "title": "Shared",
                "api_key": f"sk-{uuid.uuid4().hex}",
            },
        },
        headers=company.headers(person),
    )


async def _raised(api: httpx.AsyncClient, company: Company) -> str:
    raised = await api.post(
        company.experts("/raise"),
        json={"name": "Ada"},
        headers=company.headers(company.lead),
    )
    assert raised.status_code == 200, raised.text
    return raised.json()["expert"]["id"]


async def _routine(api: httpx.AsyncClient, company: Company, expert_id: str) -> str:
    added = await api.post(
        company.experts(f"/{expert_id}/routines"),
        json=DIGEST,
        headers=company.headers(company.lead),
    )
    assert added.status_code == 200, added.text
    return added.json()["id"]


async def _set_policy(company: Company, policy: JoinPolicy) -> None:
    await prisma.team.update(where={"id": company.squad}, data={"joinPolicy": policy})


async def _joins(api: httpx.AsyncClient, company: Company, person: Account) -> None:
    """Squad's admin adds *person* as a plain member."""
    added = await api.post(
        f"/api/orgs/{company.org_id}/workspaces/{company.squad}/members",
        json={"user_id": person.user_id},
        headers=company.headers(company.lead),
    )
    assert added.status_code == 200, added.text
    assert added.json()["is_admin"] is False


async def _leaves(api: httpx.AsyncClient, company: Company, person: Account) -> None:
    left = await api.post(
        f"/api/orgs/{company.org_id}/workspaces/{company.squad}/leave",
        headers=company.headers(person),
    )
    assert left.status_code == 204, left.text


async def _removed_from_the_organization(
    api: httpx.AsyncClient, company: Company, person: Account
) -> None:
    removed = await api.delete(
        f"/api/orgs/{company.org_id}/members/{person.user_id}",
        headers=company.headers(company.owner),
    )
    assert removed.status_code == 204, removed.text


async def _permissions(
    api: httpx.AsyncClient, company: Company, person: Account
) -> tuple[str, bool, bool]:
    listed = await api.get(company.experts(), headers=company.headers(person))
    may = listed.json()["permissions"]
    return may["access"], may["can_manage"], may["can_stop"]


async def _wanted(
    api: httpx.AsyncClient, company: Company, person: Account
) -> list[str]:
    needs = await _needs(api, company, person)
    return [need["team_expert"]["action"] for need in needs]
