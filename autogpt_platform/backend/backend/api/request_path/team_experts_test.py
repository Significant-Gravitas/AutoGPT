"""An expert a team owns, end to end through the real app and Postgres.

Squad is a private team of the organization: its admins, the lead and a deputy,
hire for it and its member doesn't. The organization's owner is in General only, and so is the
outsider, a plain member; the stranger isn't in the organization.
"""

import asyncio
import uuid
from collections.abc import AsyncIterator, Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from prisma.enums import OwnerType, ResourceVisibility, SubmissionStatus
from prisma.errors import DataError, PrismaError
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.api.features.experts import (
    spend_approval,
    team_expert_hiring,
    team_expert_workflows,
    team_expert_writes,
)
from backend.api.features.experts.avatar_catalog import (
    DEFAULT_AVATAR_URL,
    IDENTITIES_BY_NAME,
)
from backend.api.features.experts.errors import TEAM_EXPERT_LIMITS
from backend.api.features.experts.tenancy import require_expert_request_scope
from backend.api.features.library import db as library_db
from backend.api.features.library import shared_entries
from backend.api.request_path.conftest import Account, Accounts
from backend.api.request_path.route_requests import BODY, request_for
from backend.api.request_path.route_sweep import Route, web_routes
from backend.api.rest_api import app
from backend.data.db import prisma
from backend.data.graph import assert_graph_deletable
from backend.data.org_plan import forget_org_plan
from backend.data.profile import ensure_profile
from backend.util.exceptions import GraphInUseError
from backend.util.json import SafeJson
from backend.util.posthog_events import PostHogEvent

pytestmark = pytest.mark.asyncio(loop_scope="session")

TOGETHER = 2
PROFILE = {
    "name": "Renamed",
    "identity": "You are Renamed.",
    "voice_preferences": "",
    "boundaries": "",
}


class Scene(BaseModel):
    owner: Account
    lead: Account
    member: Account
    outsider: Account
    stranger: Account
    org_id: str
    general: str
    squad: str
    template_id: str
    listing_id: str
    other_listing_id: str

    def people(self) -> dict[str, Account]:
        return {
            "lead": self.lead,
            "member": self.member,
            "owner": self.owner,
            "outsider": self.outsider,
            "stranger": self.stranger,
        }

    def experts(self, path: str = "") -> str:
        return f"/api/orgs/{self.org_id}/workspaces/{self.squad}/experts{path}"

    def headers(self, person: Account) -> dict[str, str]:
        """As the web app calls from General, which everyone but the stranger
        is in: the path names the team, not the headers."""
        if person == self.stranger:
            return person.headers()
        return person.headers(self.org_id, self.general)


@pytest.fixture(autouse=True)
def organizations_on(
    monkeypatch: pytest.MonkeyPatch, no_schedules: None, mocker: MockerFixture
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest_asyncio.fixture(loop_scope="session")
async def scene(accounts: Accounts) -> AsyncIterator[Scene]:
    owner, lead, deputy, member, outsider, stranger = [
        await accounts.personal() for _ in range(6)
    ]
    org_id, general = await accounts.team_org(owner)
    for person in (lead, deputy, member, outsider):
        await accounts.join(person, org_id, general)
    squad = await accounts.team(org_id, member)
    await prisma.team.update(where={"id": squad}, data={"joinPolicy": "PRIVATE"})
    for admin in (lead, deputy):
        await prisma.teammember.create(
            data={"teamId": squad, "userId": admin.user_id, "isAdmin": True}
        )
    await ensure_profile(stranger.user_id, f"{stranger.user_id}@example.com")
    listing_id = await _listing(accounts, stranger, "Weekly brief")
    other_listing_id = await _listing(accounts, stranger, "Inbox sort")
    template = await prisma.expert.create(
        data={
            "name": "Maria",
            "role": "Marketing",
            "identity": "You are Maria.",
            "isTemplate": True,
            "Workflows": {
                "create": [
                    {
                        "storeListingVersionId": listing_id,
                        "scheduleCron": "0 9 * * 1",
                    }
                ]
            },
        }
    )
    try:
        yield Scene(
            owner=owner,
            lead=lead,
            member=member,
            outsider=outsider,
            stranger=stranger,
            org_id=org_id,
            general=general,
            squad=squad,
            template_id=template.id,
            listing_id=listing_id,
            other_listing_id=other_listing_id,
        )
    finally:
        await prisma.expert.delete_many(where={"organizationId": org_id})
        await prisma.expert.delete_many(where={"id": template.id})
        await prisma.libraryagent.delete_many(where={"organizationId": org_id})
        await prisma.storelisting.delete_many(where={"owningUserId": stranger.user_id})


async def test_a_team_hires_an_expert_and_keeps_it_when_the_hirer_leaves(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    hired = await _hire(api, scene)
    assert hired.status_code == 200, hired.text
    expert = hired.json()["expert"]
    assert (expert["name"], expert["team_id"]) == ("Ada", scene.squad)
    assert expert["created_by_user_id"] == scene.lead.user_id
    assert [workflow["name"] for workflow in expert["workflows"]] == ["Weekly brief"]
    assert (expert["setup_status"], expert["setup_failures"]) == ("ready", [])

    assert await _seen(api, scene) == {
        "lead": ([expert["id"]], ("team_admin", True, True)),
        "member": ([expert["id"]], ("team_member", False, False)),
        "owner": ([expert["id"]], ("view", False, True)),
        "outsider": 404,
        "stranger": 403,
    }

    left = await api.delete(
        f"/api/orgs/{scene.org_id}/members/{scene.lead.user_id}",
        headers=scene.headers(scene.owner),
    )
    assert left.status_code == 204, left.text
    after = await _seen(api, scene)
    assert after["lead"] == 403
    assert after["member"] == ([expert["id"]], ("team_member", False, False))
    kept = await api.get(
        scene.experts(f"/{expert['id']}"), headers=scene.headers(scene.member)
    )
    # Its workflow is the team's too, so it didn't go with whoever hired it.
    assert kept.json()["expert"] == expert

    archived = await api.delete(
        scene.experts(f"/{expert['id']}"), headers=scene.headers(scene.owner)
    )
    assert archived.status_code == 204, archived.text
    assert (await _seen(api, scene))["member"] == (
        [],
        ("team_member", False, False),
    )
    assert await _audited(expert["id"]) == [
        ("TEAM_EXPERT_HIRED", scene.lead.user_id, False),
        ("TEAM_EXPERT_WORKFLOW_ADDED", scene.lead.user_id, False),
        ("TEAM_EXPERT_ARCHIVED", scene.owner.user_id, True),
    ]


async def test_what_each_person_may_do_with_a_teams_expert(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert = (await _hire(api, scene)).json()["expert"]
    one = f"/{expert['id']}"
    calls: dict[str, tuple[str, str, dict[str, Any] | None]] = {
        "read": ("GET", one, None),
        "hire": ("POST", "/hire", {"template_id": scene.template_id}),
        "raise": ("POST", "/raise", {"name": "Bo"}),
        "profile": ("PATCH", f"{one}/profile", PROFILE),
        "avatar": ("PATCH", f"{one}/avatar", {"avatar_url": DEFAULT_AVATAR_URL}),
        "budget": ("PATCH", f"{one}/budget", {"daily_budget": 500}),
        "add workflow": (
            "POST",
            f"{one}/workflows",
            {"store_listing_version_id": scene.other_listing_id},
        ),
        "remove workflow": (
            "DELETE",
            f"{one}/workflows/{expert['workflows'][0]['id']}",
            None,
        ),
        "pause": ("POST", f"{one}/pause", None),
        "resume": ("POST", f"{one}/resume", None),
        "archive": ("DELETE", one, None),
    }

    answers: dict[str, dict[str, int]] = {}
    # Whoever is refused goes first, so the expert is there for them all.
    for name in ("stranger", "outsider", "member", "owner", "lead"):
        person = scene.people()[name]
        before = await _state(scene, expert["id"])
        answers[name] = {}
        for call, (method, path, body) in calls.items():
            if (name, call) == ("owner", "archive"):
                continue
            answered = await api.request(
                method, scene.experts(path), json=body, headers=scene.headers(person)
            )
            answers[name][call] = answered.status_code
        if name in ("stranger", "outsider", "member"):
            assert await _state(scene, expert["id"]) == before

    refused = dict.fromkeys(calls, 403)
    owner = {**refused, "read": 200, "pause": 200}
    del owner["archive"]
    allowed = {
        **dict.fromkeys(calls, 200),
        "remove workflow": 204,
        "archive": 204,
    }
    assert answers == {
        "stranger": refused,
        "outsider": dict.fromkeys(calls, 404),
        "member": {**refused, "read": 200},
        "owner": owner,
        "lead": allowed,
    }


async def test_a_team_may_let_every_member_manage_its_experts(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    team = f"/api/orgs/{scene.org_id}/workspaces/{scene.squad}"
    everyone = {"expert_managers": "MEMBERS"}

    refused = await api.patch(team, json=everyone, headers=scene.headers(scene.member))
    before = await _hire(api, scene, scene.member)
    changed = await api.patch(team, json=everyone, headers=scene.headers(scene.lead))
    hired = await _hire(api, scene, scene.member)
    outside = await _hire(api, scene, scene.owner)

    assert (refused.status_code, before.status_code) == (403, 403)
    assert changed.json()["expert_managers"] == "MEMBERS"
    assert hired.status_code == 200, hired.text
    assert hired.json()["permissions"] == {
        "access": "team_member",
        "can_manage": True,
        "can_stop": True,
        "can_chat": False,
    }
    # The setting is about the team's members; joining is still the way in.
    assert (outside.status_code, outside.json()["detail"]) == (
        403,
        team_expert_writes.JOIN_FIRST,
    )


async def test_changing_who_manages_a_teams_experts_is_recorded_once(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    team = f"/api/orgs/{scene.org_id}/workspaces/{scene.squad}"
    for change in (
        {"expert_managers": "MEMBERS"},
        {"expert_managers": "MEMBERS"},
        {"description": "Ships things."},
    ):
        changed = await api.patch(team, json=change, headers=scene.headers(scene.owner))
        assert changed.status_code == 200, changed.text

    [row] = await prisma.auditlog.find_many(where={"entityId": scene.squad})
    assert (row.action, row.actorUserId, row.teamId, row.beforeJson, row.afterJson) == (
        "TEAM_EXPERT_MANAGERS_CHANGED",
        scene.owner.user_id,
        scene.squad,
        {"expertManagers": "ADMINS"},
        {"expertManagers": "MEMBERS"},
    )


async def test_the_organizations_plan_decides_what_adds_work(
    api: httpx.AsyncClient,
    scene: Scene,
    real_entitlement: None,
    set_platform_payment: Callable[[bool], None],
) -> None:
    """Without one a team still sees, changes and stops what it has. The
    person's own plan counts for nothing there."""
    expert = (await _hire(api, scene)).json()["expert"]
    one = f"/{expert['id']}"
    await prisma.user.update(
        where={"id": scene.lead.user_id}, data={"subscriptionTier": "BUSINESS"}
    )
    set_platform_payment(True)
    adds_work: list[tuple[str, str, dict[str, Any] | None]] = [
        ("POST", "/hire", {"template_id": scene.template_id}),
        ("POST", "/raise", {"name": "Bo"}),
        (
            "POST",
            f"{one}/workflows",
            {"store_listing_version_id": scene.other_listing_id},
        ),
        ("POST", f"{one}/resume", None),
    ]
    stays_open: list[tuple[str, str, dict[str, Any] | None]] = [
        ("GET", "", None),
        ("GET", one, None),
        ("PATCH", f"{one}/profile", PROFILE),
        ("PATCH", f"{one}/budget", {"daily_budget": 500}),
        ("POST", f"{one}/pause", None),
        ("DELETE", f"{one}/workflows/{expert['workflows'][0]['id']}", None),
        ("DELETE", one, None),
    ]

    async def answers(
        calls: list[tuple[str, str, dict[str, Any] | None]],
    ) -> list[int]:
        return [
            (
                await api.request(
                    method,
                    scene.experts(path),
                    json=body,
                    headers=scene.headers(scene.lead),
                )
            ).status_code
            for method, path, body in calls
        ]

    assert await answers(adds_work) == [402] * 4
    await prisma.organizationsubscription.create(
        data={
            "organizationId": scene.org_id,
            "planTier": "BUSINESS",
            "status": "active",
            "seats": 6,
        }
    )
    forget_org_plan(scene.org_id)
    assert await answers(adds_work) == [200] * 4
    await prisma.organizationsubscription.delete_many(
        where={"organizationId": scene.org_id}
    )
    forget_org_plan(scene.org_id)
    assert await answers(stays_open) == [200] * 5 + [204] * 2


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/a.png",
        "/api/store/submissions/media/somebody-else/images/a.png",
        "/api/store/media/somebody-else/images/a.png",
        f"{DEFAULT_AVATAR_URL}?x=1",
        f"{DEFAULT_AVATAR_URL}/../../a.png",
        "/api/auth/get-session",
        "/api/proxy/api/library/agents",
        "/autogpt-characters/anything.webp",
        "/a.png",
    ],
)
async def test_a_teams_expert_has_a_built_in_picture(
    api: httpx.AsyncClient, scene: Scene, url: str
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]

    async def wearing(picture: str | None) -> list[int]:
        body = {"avatar_url": picture}
        return [
            (
                await api.request(
                    method,
                    scene.experts(path),
                    json=json,
                    headers=scene.headers(scene.lead),
                )
            ).status_code
            for method, path, json in (
                ("PATCH", f"/{expert_id}/avatar", body),
                ("POST", "/raise", {"name": "Bo", **body}),
            )
        ]

    assert await wearing(url) == [422, 422]
    assert await wearing(IDENTITIES_BY_NAME["Maria"].url) == [200, 200]
    assert await wearing(None) == [200, 200]


@pytest.mark.parametrize(
    "drawn, worn",
    [
        ("https://example.com/a.png", None),
        ("/api/auth/get-session", None),
        (IDENTITIES_BY_NAME["Maria"].url, IDENTITIES_BY_NAME["Maria"].url),
    ],
)
async def test_a_hire_takes_only_a_built_in_picture_from_its_template(
    api: httpx.AsyncClient, scene: Scene, drawn: str, worn: str | None
) -> None:
    await prisma.expert.update(
        where={"id": scene.template_id}, data={"avatarUrl": drawn}
    )
    expert = (await _hire(api, scene)).json()["expert"]
    row = await prisma.expert.find_unique_or_raise(where={"id": expert["id"]})
    assert (expert["avatar_url"], row.avatarUrl) == (worn, worn)


async def test_the_limits_and_who_hired_it_are_for_the_team_and_the_organizations_admins(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The profile is everyone's who may see the team, its prompts included."""
    config = spend_approval.settings.config
    monkeypatch.setattr(config, "expert_spend_approval_window", "day")
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    await prisma.team.update(where={"id": scene.squad}, data={"joinPolicy": "OPEN"})
    await api.patch(
        scene.experts(f"/{expert_id}/budget"),
        json={"weekly_budget": 0, "daily_budget": 500},
        headers=scene.headers(scene.lead),
    )

    budgets, hirers = {}, {}
    for name in ("lead", "member", "owner", "outsider"):
        headers = scene.headers(scene.people()[name])
        one = await api.get(scene.experts(f"/{expert_id}"), headers=headers)
        [listed] = (await api.get(scene.experts(), headers=headers)).json()["experts"]
        assert listed == one.json()["expert"]
        assert listed["identity"] == "You are Maria."
        budgets[name] = listed["budgets"]
        hirers[name] = listed["created_by_user_id"]

    limits = {
        "weekly": None,
        "daily": 500,
        "five_hour": None,
        "approval_threshold": 250,
        "approval_window": "day",
    }
    assert budgets == {
        **dict.fromkeys(("lead", "member", "owner"), limits),
        "outsider": None,
    }
    assert hirers == {
        **dict.fromkeys(("lead", "member", "owner"), scene.lead.user_id),
        "outsider": None,
    }


@pytest.mark.parametrize("name, saved", [(" Ada ", "Ada"), ("  ", None)])
async def test_a_hires_name_is_trimmed_and_never_blank(
    api: httpx.AsyncClient, scene: Scene, name: str, saved: str | None
) -> None:
    hired = await api.post(
        scene.experts("/hire"),
        json={"template_id": scene.template_id, "name": name},
        headers=scene.headers(scene.lead),
    )
    if saved is None:
        assert hired.status_code == 422
    else:
        assert hired.status_code == 200, hired.text
        assert hired.json()["expert"]["name"] == saved


@pytest.mark.parametrize(
    ("wanted", "back"),
    [
        ({"is_hidden": True}, {"is_hidden": False}),
        ({"is_favorite": True}, {"is_favorite": False}),
        ({"is_archived": True}, {"is_archived": False}),
        ({"auto_update_version": True}, {"auto_update_version": False}),
        (
            {"settings": {"human_in_the_loop_safe_mode": False}},
            {"settings": {"human_in_the_loop_safe_mode": True}},
        ),
    ],
)
async def test_only_who_manages_the_experts_changes_their_workflows_entry(
    api: httpx.AsyncClient, scene: Scene, wanted: dict[str, Any], back: dict[str, Any]
) -> None:
    expert = (await _hire(api, scene)).json()["expert"]
    entry_id = expert["workflows"][0]["library_agent_id"]
    body = wanted

    async def patch(person: Account) -> httpx.Response:
        return await api.patch(
            f"/api/library/agents/{entry_id}",
            json=body,
            headers=person.headers(scene.org_id, scene.squad),
        )

    before = await prisma.libraryagent.find_unique_or_raise(where={"id": entry_id})
    refused = await patch(scene.member)
    newer = await api.patch(
        f"/api/library/agents/{entry_id}",
        json={"graph_version": before.agentGraphVersion + 1},
        headers=scene.member.headers(scene.org_id, scene.squad),
    )
    assert newer.status_code == 403, newer.text
    after = await prisma.libraryagent.find_unique_or_raise(where={"id": entry_id})
    assert refused.status_code == 403, refused.text
    assert "One of the team's experts has this workflow" in refused.text
    assert after == before

    changed = await patch(scene.lead)
    assert changed.status_code == 200, changed.text

    await prisma.team.update(
        where={"id": scene.squad}, data={"expertManagers": "MEMBERS"}
    )
    body = back
    assert (await patch(scene.member)).status_code == 200

    # No live expert has it any more.
    await prisma.team.update(
        where={"id": scene.squad}, data={"expertManagers": "ADMINS"}
    )
    await api.delete(
        scene.experts(f"/{expert['id']}"), headers=scene.headers(scene.lead)
    )
    body = wanted
    assert (await patch(scene.member)).status_code == 200


@pytest.mark.parametrize("asked", ["version", "settings"])
async def test_asking_for_what_the_entry_has_already_undoes_nobodys_change(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch, asked: str
) -> None:
    """A member's request that changes nothing isn't refused. A manager changes the
    entry right after it was compared."""
    expert = (await _hire(api, scene)).json()["expert"]
    entry_id = expert["workflows"][0]["library_agent_id"]
    before = await prisma.libraryagent.update(
        where={"id": entry_id},
        data={"settings": SafeJson({"human_in_the_loop_safe_mode": True})},
    )
    assert before is not None
    body = {
        "version": {"graph_version": before.agentGraphVersion},
        "settings": {"settings": {"human_in_the_loop_safe_mode": True}},
    }[asked]
    compared, read_entry = library_db._changes_settings, library_db.get_library_agent
    managers: list[asyncio.Task[Any]] = []

    async def manager() -> None:
        await prisma.libraryagent.update(
            where={"id": entry_id},
            data={
                "settings": SafeJson({"human_in_the_loop_safe_mode": False}),
                "updatedAt": before.createdAt,
            },
        )

    def then_a_manager(*args: Any) -> bool:
        differs = compared(*args)
        managers.append(asyncio.create_task(manager()))
        return differs

    async def after_the_manager(*args: Any, **kwargs: Any) -> Any:
        await asyncio.gather(*managers)
        return await read_entry(*args, **kwargs)

    monkeypatch.setattr(library_db, "_changes_settings", then_a_manager)
    monkeypatch.setattr(library_db, "get_library_agent", after_the_manager)
    answer = await api.patch(
        f"/api/library/agents/{entry_id}",
        json=body,
        headers=scene.member.headers(scene.org_id, scene.squad),
    )

    assert answer.status_code == 200, answer.text
    after = await prisma.libraryagent.find_unique_or_raise(where={"id": entry_id})
    assert after.settings == {"human_in_the_loop_safe_mode": False}
    # Nothing was written after the manager's change.
    assert after.updatedAt == before.createdAt


async def test_a_member_still_shows_and_hides_the_teams_other_workflows(
    api: httpx.AsyncClient, accounts: Accounts, scene: Scene
) -> None:
    made = await accounts.workflow(scene.member, scene.org_id, scene.squad)
    entry = await prisma.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": made.graph_id,
            "agentGraphVersion": 1,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
        }
    )
    answer = await api.patch(
        f"/api/library/agents/{entry.id}",
        json={"is_favorite": True},
        headers=scene.member.headers(scene.org_id, scene.squad),
    )
    assert answer.status_code == 200, answer.text


async def test_deleting_the_team_archives_its_experts(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    await _give(expert_id)
    mine = await prisma.expert.create(
        data={
            "ownerUserId": scene.lead.user_id,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
            "name": "Mine",
            "role": "",
            "identity": "x",
        }
    )

    deleted = await api.delete(
        f"/api/orgs/{scene.org_id}/workspaces/{scene.squad}",
        headers=scene.headers(scene.owner),
    )

    assert deleted.status_code == 204, deleted.text
    row = await prisma.expert.find_unique_or_raise(where={"id": expert_id})
    assert (row.isArchived, row.teamId) == (True, scene.squad)
    assert not await prisma.expertcredential.count(where={"expertId": expert_id})
    kept = await prisma.expert.find_unique_or_raise(where={"id": mine.id})
    assert not kept.isArchived
    [audit] = await prisma.auditlog.find_many(
        where={"entityId": expert_id, "action": "TEAM_EXPERT_ARCHIVED"}
    )
    assert (audit.actorUserId, audit.teamId, audit.afterJson) == (
        scene.owner.user_id,
        scene.squad,
        {"withItsTeam": True},
    )


async def test_a_workflow_the_team_removed_comes_back(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert = (await _hire(api, scene)).json()["expert"]
    entry_id = expert["workflows"][0]["library_agent_id"]
    await prisma.libraryagent.update(
        where={"id": entry_id},
        data={"isDeleted": True, "isHidden": True, "isArchived": True},
    )

    added = await api.post(
        scene.experts(f"/{expert['id']}/workflows"),
        json={"store_listing_version_id": scene.listing_id},
        headers=scene.headers(scene.lead),
    )

    assert [w["library_agent_id"] for w in added.json()["expert"]["workflows"]] == [
        entry_id
    ]
    entry = await prisma.libraryagent.find_unique_or_raise(where={"id": entry_id})
    assert not (entry.isDeleted or entry.isHidden or entry.isArchived)


async def test_an_open_teams_experts_are_read_by_the_organization(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    await _hire(api, scene)
    await prisma.team.update(where={"id": scene.squad}, data={"joinPolicy": "OPEN"})

    seen = await _seen(api, scene)
    hired = await _hire(api, scene, scene.outsider)

    found, permissions = seen["outsider"]
    assert (len(found), permissions) == (1, ("view", False, False))
    assert hired.status_code == 403


async def test_a_hirer_who_may_no_longer_manage_leaves_a_setup_an_admin_finishes(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The hire is committed; each workflow after it asks for the role again."""
    await prisma.team.update(
        where={"id": scene.squad}, data={"expertManagers": "MEMBERS"}
    )
    set_up = team_expert_hiring._set_up

    async def after_the_setting_changed(*args: Any) -> None:
        await prisma.team.update(
            where={"id": scene.squad}, data={"expertManagers": "ADMINS"}
        )
        await set_up(*args)

    with monkeypatch.context() as between:
        between.setattr(team_expert_hiring, "_set_up", after_the_setting_changed)
        hired = await _hire(api, scene, scene.member)

    assert hired.status_code == 200, hired.text
    left = hired.json()["expert"]
    assert (left["setup_status"], left["setup_failures"], left["workflows"]) == (
        "failed",
        ["Weekly brief"],
        [],
    )
    assert (await _hire(api, scene, scene.member)).status_code == 403
    finished = (await _hire(api, scene, scene.lead)).json()["expert"]
    assert (finished["id"], finished["setup_status"]) == (left["id"], "ready")
    assert [workflow["name"] for workflow in finished["workflows"]] == ["Weekly brief"]


async def test_an_expert_the_team_doesnt_have_is_not_named(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    for method, path, body in (
        ("GET", "", None),
        ("PATCH", "/avatar", {"avatar_url": None}),
        ("POST", "/pause", None),
        ("POST", "/resume", None),
        ("DELETE", "", None),
    ):
        answer = await api.request(
            method,
            scene.experts(f"/{uuid.uuid4()}{path}"),
            json=body,
            headers=scene.headers(scene.lead),
        )
        assert (answer.status_code, answer.json()["detail"]) == (
            404,
            "Expert not found",
        ), (method, path)


async def test_two_hires_at_once_make_one_expert(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both would go on to create it once neither had found it; the team's
    lock lets only one get that far."""
    reached = _meet_at_the_room_check(monkeypatch)

    first, second = await asyncio.gather(_hire(api, scene), _hire(api, scene))

    assert (first.status_code, second.status_code) == (200, 200), first.text
    assert first.json()["expert"]["id"] == second.json()["expert"]["id"]
    assert len(reached) == 1
    assert await prisma.expert.count(where={"teamId": scene.squad}) == 1


async def test_two_teams_first_installs_of_a_workflow_take_turns(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each writes its team's library entry and then the install, and holds the
    workflow from before the first: were both to hold it weakly in between,
    each would wait for the other at the second."""
    other = await prisma.team.create(
        data={
            "orgId": scene.org_id,
            "name": f"Other {uuid.uuid4().hex[:6]}",
            "createdByUserId": scene.lead.user_id,
            "Members": {"create": [{"userId": scene.lead.user_id, "isAdmin": True}]},
        }
    )
    meeting, between, together = asyncio.Barrier(2), [0], list[int]()
    write = shared_entries.keep_listing_for_team

    async def written(*args: Any, **kwargs: Any) -> Any:
        entry = await write(*args, **kwargs)
        between[0] += 1
        together.append(between[0])
        try:
            async with asyncio.timeout(TOGETHER):
                await meeting.wait()
        except (TimeoutError, asyncio.BrokenBarrierError):
            pass
        between[0] -= 1
        return entry

    monkeypatch.setattr(shared_entries, "keep_listing_for_team", written)
    theirs = scene.model_copy(update={"squad": other.id})

    hires = await asyncio.gather(_hire(api, scene), _hire(api, theirs))

    assert [hired.json()["expert"]["setup_status"] for hired in hires] == ["ready"] * 2
    assert together == [1, 1]


async def test_two_raises_at_once_take_one_last_place(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    await prisma.expert.create_many(
        data=[
            _team_row(scene, f"Expert {n}")
            for n in range(TEAM_EXPERT_LIMITS["at_work"] - 1)
        ]
    )
    _meet_at_the_room_check(monkeypatch)

    answers = await asyncio.gather(
        *(
            api.post(
                scene.experts("/raise"),
                json={"name": name},
                headers=scene.headers(scene.lead),
            )
            for name in ("Ada", "Bo")
        )
    )

    assert sorted(answer.status_code for answer in answers) == [200, 409]
    refused = next(answer for answer in answers if answer.status_code == 409)
    assert refused.json()["detail"] == {
        "code": "active_expert_limit",
        "limit": TEAM_EXPERT_LIMITS["at_work"],
    }
    assert (
        await prisma.expert.count(where={"teamId": scene.squad})
        == TEAM_EXPERT_LIMITS["at_work"]
    )
    # The team's cap, not the person's: the lead may still make their own.
    own = await api.post(
        "/api/experts/raise", json={"name": "Cy"}, headers=scene.headers(scene.lead)
    )
    assert own.status_code == 200, own.text


async def test_hiring_again_brings_the_archived_expert_back_at_work(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    in_squad = scene.headers(scene.lead)
    paused = await api.post(scene.experts(f"/{expert_id}/pause"), headers=in_squad)
    await prisma.expert.update(
        where={"id": expert_id}, data={"spendApprovalThreshold": 0, "dailyBudget": 7}
    )
    await api.delete(scene.experts(f"/{expert_id}"), headers=in_squad)

    # As an older server leaves it, which archives and takes nothing away.
    await _give(expert_id)
    again = await _hire(api, scene)

    assert paused.json()["expert"]["paused_at"] is not None
    assert again.json()["expert"]["id"] == expert_id
    assert not await prisma.expertcredential.count(where={"expertId": expert_id})
    assert again.json()["expert"]["paused_at"] is None
    # It asks for approval as a new one does, whatever was said of its last stay.
    row = await prisma.expert.find_unique_or_raise(where={"id": expert_id})
    assert (row.spendApprovalThreshold, row.dailyBudget) == (None, 7)
    assert len(again.json()["expert"]["workflows"]) == 1
    assert not await prisma.expertpauseevent.count(
        where={"expertId": expert_id, "clearedAt": None}
    )


async def test_a_workflow_that_fails_to_install_is_named_and_retried(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    resolve = team_expert_workflows.resolve_store_version_for_library
    monkeypatch.setattr(
        team_expert_workflows,
        "resolve_store_version_for_library",
        AsyncMock(side_effect=RuntimeError("the marketplace is down")),
    )
    failed = (await _hire(api, scene)).json()["expert"]
    monkeypatch.setattr(
        team_expert_workflows, "resolve_store_version_for_library", resolve
    )

    retried = (await _hire(api, scene)).json()["expert"]

    assert (failed["setup_status"], failed["setup_failures"]) == (
        "failed",
        ["Weekly brief"],
    )
    assert (retried["id"], retried["setup_status"]) == (failed["id"], "ready")
    assert [workflow["name"] for workflow in retried["workflows"]] == ["Weekly brief"]


async def test_a_teams_hire_is_counted_once_and_as_a_teams(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = MagicMock()
    monkeypatch.setattr(team_expert_hiring, "emit_funnel_event", sent)
    broken = AsyncMock(side_effect=RuntimeError("the marketplace is down"))
    with monkeypatch.context() as down:
        down.setattr(team_expert_workflows, "resolve_store_version_for_library", broken)
        expert_id = (await _hire(api, scene)).json()["expert"]["id"]

    # Finishing its setup, or hiring one the team has, is no other hire.
    for _ in range(2):
        assert (await _hire(api, scene)).status_code == 200
    archived = await api.delete(
        scene.experts(f"/{expert_id}"), headers=scene.headers(scene.lead)
    )
    assert archived.status_code == 204, archived.text
    assert (await _hire(api, scene)).status_code == 200

    hire = {"expert_id": expert_id, "template_id": scene.template_id, "for_team": True}
    lead = scene.lead.user_id
    assert [call.args for call in sent.call_args_list] == [
        (lead, PostHogEvent.EXPERT_HIRED, {**hire, "failed_preloads_count": 1}),
        (lead, PostHogEvent.EXPERT_HIRED, {**hire, "failed_preloads_count": 0}),
    ]


async def test_only_a_workflow_the_team_owns_goes_on_its_expert(
    api: httpx.AsyncClient, accounts: Accounts, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    leads_own = await accounts.workflow(scene.lead, scene.org_id, scene.squad)
    # Saved in the team, so the team's, with the entry a save makes for it.
    saved = await accounts.workflow(scene.member, scene.org_id, scene.squad)
    teams = await prisma.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": saved.graph_id,
            "agentGraphVersion": 1,
            "isCreatedByUser": True,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
        }
    )

    async def add(library_agent_id: str) -> httpx.Response:
        return await api.post(
            scene.experts(f"/{expert_id}/workflows"),
            json={"library_agent_id": library_agent_id},
            headers=scene.headers(scene.lead),
        )

    refused = await add(leads_own.library_agent_id)
    added = await add(teams.id)
    twice = await add(teams.id)

    assert refused.status_code == 404, refused.text
    assert added.status_code == 200, added.text
    entries = {w["library_agent_id"] for w in twice.json()["expert"]["workflows"]}
    assert len(entries) == len(twice.json()["expert"]["workflows"]) == 2
    assert teams.id in entries


async def test_whoever_made_a_workflow_a_team_keeps_cant_delete_it(
    accounts: Accounts, scene: Scene
) -> None:
    made = await accounts.workflow(scene.lead, scene.org_id, scene.squad)
    await assert_graph_deletable(made.graph_id, scene.lead.user_id)
    await prisma.libraryagent.create(
        data={
            "ownerType": OwnerType.TEAM,
            "agentGraphId": made.graph_id,
            "agentGraphVersion": 1,
            "organizationId": scene.org_id,
            "teamId": scene.squad,
        }
    )

    with pytest.raises(GraphInUseError):
        await assert_graph_deletable(made.graph_id, scene.lead.user_id)


async def test_a_hire_makes_nothing_of_the_hirers_own(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    """Its workflow's library entry is the team's, for its members to see;
    nothing is scheduled, granted or remembered."""
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]

    entry = await prisma.libraryagent.find_first_or_raise(
        where={"organizationId": scene.org_id}
    )
    installed = await prisma.expertworkflow.find_first_or_raise(
        where={"expertId": expert_id}
    )
    assert (entry.userId, entry.ownerType, entry.teamId, entry.isHidden) == (
        None,
        OwnerType.TEAM,
        scene.squad,
        False,
    )
    assert (installed.scheduleCron, installed.scheduleId) == ("0 9 * * 1", None)
    assert not await prisma.expertcredential.count(where={"expertId": expert_id})
    assert not await prisma.expertroutine.count(where={"expertId": expert_id})
    assert not await prisma.memoryscoperegistry.count(
        where={"organizationId": scene.org_id}
    )
    roster = await api.get("/api/experts", headers=scene.headers(scene.lead))
    assert roster.json() == []


async def test_nobody_chats_with_a_teams_expert_without_approvals(
    api: httpx.AsyncClient, scene: Scene
) -> None:
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]

    answers = {
        name: await api.post(
            "/api/chat/sessions",
            json={"expert_id": expert_id},
            headers=scene.headers(person),
        )
        for name, person in scene.people().items()
    }

    assert {name: answer.status_code for name, answer in answers.items()} == {
        "lead": 409,
        "member": 409,
        "owner": 409,
        "outsider": 404,
        "stranger": 404,
    }
    assert "Approvals aren't on for your account" in answers["lead"].json()["detail"]
    in_general = scene.headers(scene.lead)
    await api.delete(scene.experts(f"/{expert_id}"), headers=in_general)
    archived = await api.post(
        "/api/chat/sessions", json={"expert_id": expert_id}, headers=in_general
    )
    assert archived.status_code == 404
    assert not await prisma.chatsession.count(where={"expertId": expert_id})


async def test_every_route_of_a_persons_own_expert_refuses_a_teams(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each by its own check: the guard they share is taken away here, so none
    of them relies on it. The team's admin calls, who may manage the expert,
    but only through the team's routes."""
    expert_id = (await _hire(api, scene)).json()["expert"]["id"]
    before = await _state(scene, expert_id)
    routes = [
        route
        for route in web_routes()
        if route.path.startswith("/api/experts/{expert_id}")
    ]
    monkeypatch.setitem(
        app.dependency_overrides, require_expert_request_scope, lambda: None
    )
    values = {
        "expert_id": expert_id,
        "name": "Taken",
        "identity": "Taken",
        "credential_ids": [str(uuid.uuid4())],
        f"POST /api/experts/{{expert_id}}/workflows{BODY}": {
            "store_listing_version_id": scene.other_listing_id
        },
        # Needs a prompt or a workflow, or it is refused before the route runs.
        f"PUT /api/experts/{{expert_id}}/idle-instruction{BODY}": {"prompt": "Taken"},
    }

    answers = {route.key: await _call(api, route, scene, values) for route in routes}

    assert len(answers) > 20
    found = {key: status for key, status in answers.items() if status != 404}
    # Asks whether approval modes are on for the caller before anything else.
    found.pop("PATCH /api/experts/{expert_id}/mode", None)
    assert found == {}
    assert await _state(scene, expert_id) == before


async def test_organizations_off_or_personal_have_no_team_experts(
    api: httpx.AsyncClient, scene: Scene, monkeypatch: pytest.MonkeyPatch
) -> None:
    lead = scene.lead
    personal = f"/api/orgs/{lead.org_id}/workspaces/{lead.team_id}/experts"
    hire = {"template_id": scene.template_id}

    listed = await api.get(personal, headers=lead.headers())
    hired = await api.post(f"{personal}/hire", json=hire, headers=lead.headers())
    assert (listed.status_code, hired.status_code) == (404, 404)

    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "false")
    assert (await _hire(api, scene)).status_code == 403
    assert not await prisma.expert.count(
        where={"organizationId": {"in": [scene.org_id, lead.org_id]}}
    )


@pytest.mark.parametrize(
    "wrong",
    [
        {"ownerUserId": "lead"},
        {"teamId": None},
        {"visibility": ResourceVisibility.PRIVATE},
        {"isTemplate": True},
        {"ownerType": OwnerType.USER},
        {"ownerType": OwnerType.ORG},
    ],
    ids=lambda wrong: ",".join(wrong),
)
async def test_the_database_refuses_a_row_whose_owner_and_place_disagree(
    scene: Scene, wrong: dict[str, Any]
) -> None:
    if "ownerUserId" in wrong:
        wrong = {"ownerUserId": scene.lead.user_id}
    with pytest.raises(PrismaError, match="Expert_owner_matches_placement"):
        await prisma.expert.create(data={**_team_row(scene, "Ada"), **wrong})


async def test_the_database_keeps_one_hire_per_team_and_template(
    scene: Scene,
) -> None:
    row = {**_team_row(scene, "Ada"), "sourceTemplateId": scene.template_id}
    await prisma.expert.create(data=row)
    with pytest.raises((PrismaError, DataError)):
        await prisma.expert.create(data=row)
    # Another team's own.
    await prisma.expert.create(data={**row, "teamId": scene.general})


async def _hire(
    api: httpx.AsyncClient, scene: Scene, person: Account | None = None
) -> httpx.Response:
    return await api.post(
        scene.experts("/hire"),
        json={"template_id": scene.template_id, "name": "Ada"},
        headers=scene.headers(person or scene.lead),
    )


async def _seen(api: httpx.AsyncClient, scene: Scene) -> dict[str, Any]:
    """The team's experts each person sees, and what they may do with them, or
    the refusal's status."""
    seen: dict[str, Any] = {}
    for name, person in scene.people().items():
        listed = await api.get(scene.experts(), headers=scene.headers(person))
        if listed.status_code != 200:
            seen[name] = listed.status_code
            continue
        body = listed.json()
        may = body["permissions"]
        seen[name] = (
            [expert["id"] for expert in body["experts"]],
            (may["access"], may["can_manage"], may["can_stop"]),
        )
    return seen


async def _call(
    api: httpx.AsyncClient, route: Route, scene: Scene, values: dict[str, Any]
) -> int:
    answered = await api.request(
        **request_for(route.method, route.path, values),
        headers=scene.headers(scene.lead),
    )
    return answered.status_code


async def _state(scene: Scene, expert_id: str) -> object:
    """Everything a write to the team's experts would change."""
    row = await prisma.expert.find_unique_or_raise(
        where={"id": expert_id}, include={"Workflows": True, "Credentials": True}
    )
    experts = await prisma.expert.count(where={"teamId": scene.squad})
    return row.model_dump(), experts


async def _audited(expert_id: str) -> list[tuple[str, str, bool]]:
    rows = await prisma.auditlog.find_many(
        where={"entityId": expert_id}, order={"createdAt": "asc"}
    )
    return [
        (
            row.action,
            row.actorUserId,
            isinstance(row.afterJson, dict)
            and bool(row.afterJson.get("fromOutsideTheTeam")),
        )
        for row in rows
    ]


def _meet_at_the_room_check(monkeypatch: pytest.MonkeyPatch) -> list[None]:
    """Holds each hire that found no expert until a second one has too, or
    long enough that it won't."""
    meeting, reached = asyncio.Barrier(2), list[None]()
    check = team_expert_hiring._check_room

    async def checked(change: team_expert_writes.TeamExpertChange) -> None:
        await check(change)
        reached.append(None)
        try:
            async with asyncio.timeout(TOGETHER):
                await meeting.wait()
        except (TimeoutError, asyncio.BrokenBarrierError):
            pass

    monkeypatch.setattr(team_expert_hiring, "_check_room", checked)
    return reached


def _team_row(scene: Scene, name: str) -> dict[str, Any]:
    return {
        "name": name,
        "role": "",
        "identity": f"You are {name}.",
        "ownerType": OwnerType.TEAM,
        "visibility": ResourceVisibility.TEAM,
        "organizationId": scene.org_id,
        "teamId": scene.squad,
    }


async def _listing(accounts: Accounts, publisher: Account, name: str) -> str:
    """An approved marketplace version of a workflow of *publisher*'s."""
    workflow = await accounts.workflow(publisher)
    place = {"organizationId": publisher.org_id, "teamId": publisher.team_id}
    listing = await prisma.storelisting.create(
        data={
            "slug": f"brief-{uuid.uuid4().hex[:8]}",
            "agentGraphId": workflow.graph_id,
            "owningUserId": publisher.user_id,
            "owningOrgId": publisher.org_id,
            "hasApprovedVersion": True,
        }
    )
    version = await prisma.storelistingversion.create(
        data={
            "storeListingId": listing.id,
            "agentGraphId": workflow.graph_id,
            "agentGraphVersion": 1,
            "name": name,
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "submissionStatus": SubmissionStatus.APPROVED,
            **place,
        }
    )
    return version.id


async def _give(expert_id: str) -> None:
    await prisma.expertcredential.create(
        data={"expertId": expert_id, "credentialId": "any", "provider": "github"}
    )
