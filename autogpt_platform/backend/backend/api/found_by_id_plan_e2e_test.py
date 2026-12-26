"""Whose plan decides when a route acts on something it found by id, end to
end through the real app, with the test database, Redis, RabbitMQ and the
scheduler service, and payments on (ruling 12-20 on design call 12).

The plan of the organization the work runs in decides, and only that one,
whatever organization the request names: the workspace the person has open.
Here someone with no plan of their own belongs to a company whose plan covers
them, and what each route finds by id is made in the company's organization
and in their personal one:

- With their personal organization open, they are let through on a chat or a
  webhook in the company's organization, and on starting a chat with an
  expert hired there: the company's plan covers that work.
- With the company's organization open, they are refused (402) on one in their
  personal organization, which needs a plan of its own, and the refusal says
  so rather than pointing at the organization open.
- Experts and scheduled chats are found only in the organization the request
  names (the experts router's scope rule, the scheduler's listing), so from
  the other one they aren't found (404), never refused for a plan; in their
  own, its plan decides. A legacy scheduled chat with no organization runs in
  the personal one whatever is open, so their own plan decides there.
- Every chat has an organization (#16963 gave the last ones without one their
  owner's personal organization), so there is no chat with none to check.

Every route the paywall test lets off the request's check, because it checks
the plan after its lookup (``CHECKED_AFTER_THE_LOOKUP``), refuses in a row
here, so a route listed there that checks nothing fails.

Someone their company has suspended, as removing them does before anything
else, is refused (403) on the chats and webhooks they had there; an expert of
theirs there is no longer found at all. With the company's organization open,
the request is refused in the request context's words, which the web app reads
as losing the organization it has open, and leaves it. With another one open,
their personal organization or a second company's they still work in, the
refusal names the company instead, so the web app keeps the one open. A
company deleted since is named the same way.
"""

import uuid
from collections.abc import AsyncIterator
from typing import Any, Literal

import httpx
import pytest
import pytest_asyncio
from autogpt_libs.auth import get_user_id
from autogpt_libs.auth.dependencies import (
    NOT_AN_ACTIVE_MEMBER_DETAIL,
    ORGANIZATION_DELETED_DETAIL,
)
from autogpt_libs.auth.jwt_utils import get_jwt_payload
from pydantic import BaseModel

from backend.api.features.orgs.db import delete_org, start_org_member_removal
from backend.api.features.orgs.team_plan_test_support import (
    Account,
    Plan,
    clean_up,
    make_account,
    make_team_org,
)
from backend.api.paywall_routes_test import (
    CHECKED_AFTER_THE_LOOKUP,
    _routes_with_a_user,
)
from backend.api.rest_api import app
from backend.copilot import transports
from backend.copilot.model import create_chat_session
from backend.data.db import prisma
from backend.integrations.webhooks.compass import CompassWebhookManager
from backend.util.clients import get_scheduler_client
from backend.util.test import SpinTestServer

Place = Literal["company", "personal", "legacy"]
Open = Literal["company", "personal", "second company"]

# The copy of ruling 12-20: their personal organization's refusal, read with
# the company's open.
PERSONAL_FROM_THE_COMPANY = (
    "This is in your personal organization, where a subscription is required "
    "to use this feature. Upgrade to continue."
)
# The same refusal with their personal organization open, as ever.
PERSONAL_HERE = "A subscription is required to use this feature. Upgrade to continue."
EXPERT_NOT_FOUND = (404, "Expert not found")
NO_DESKTOP_HERE = (503, "E2B is not configured on this deployment.")


class Route(BaseModel):
    method: str
    path: str
    params: dict[str, str] = {}
    body: dict[str, Any] | None = None
    # What it finds by id, which "{id}" in its path or body names.
    finds: Literal["chat", "webhook", "expert", "scheduled chat"]
    # Its answer once the plan lets the person through, which is its own.
    let_through: tuple[int, Any]


ROUTES = {
    "at-reset": Route(
        method="POST",
        path="/api/chat/sessions/{id}/at-reset",
        body={"kind": "resume"},
        finds="chat",
        let_through=(409, "not_out_of_budget"),
    ),
    "chat desktop": Route(
        method="POST",
        path="/api/chat/sessions/{id}/desktop",
        finds="chat",
        let_through=NO_DESKTOP_HERE,
    ),
    "recording start": Route(
        method="POST",
        path="/api/copilot/sessions/{id}/executor/recording/start",
        body={},
        finds="chat",
        let_through=(409, "This session is not bound to a Local PC executor"),
    ),
    "webhook ping": Route(
        method="POST",
        path="/api/integrations/webhooks/{id}/ping",
        finds="webhook",
        # The webhook's provider has no ping: the route answers so.
        let_through=(200, False),
    ),
    "chat with an expert": Route(
        method="POST",
        path="/api/chat/sessions",
        body={"expert_id": "{id}"},
        finds="expert",
        let_through=(200, "a chat in the expert's organization"),
    ),
    "expert desktop": Route(
        method="POST",
        path="/api/experts/{id}/computer/desktop",
        finds="expert",
        let_through=NO_DESKTOP_HERE,
    ),
    "expert credentials": Route(
        method="POST",
        path="/api/experts/{id}/credentials",
        body={"credential_ids": ["no-such-credential"]},
        finds="expert",
        let_through=(400, "Not your credentials: no-such-credential"),
    ),
    "expert skills": Route(
        method="PUT",
        path="/api/experts/{id}/skills",
        body={"skills": []},
        finds="expert",
        let_through=(200, "the expert"),
    ),
    "expert workflows": Route(
        method="POST",
        path="/api/experts/{id}/workflows",
        body={"library_agent_id": "no-such-workflow"},
        finds="expert",
        let_through=(404, "Library agent #no-such-workflow not found"),
    ),
    "expert schedules resume": Route(
        method="POST",
        path="/api/experts/{id}/schedules/resume",
        finds="expert",
        let_through=(200, "the expert"),
    ),
    "expert workflow schedule resume": Route(
        method="POST",
        path="/api/experts/{id}/schedules/no-such-schedule/resume",
        params={"workflow_id": "no-such-workflow"},
        # The schedule the page showed, which is someone else's: the route
        # finds the expert and checks its plan before it looks at the schedule.
        body={
            "id": "no-such-schedule",
            "name": "Morning report",
            "user_id": "someone-else",
            "graph_id": "no-such-graph",
            "graph_version": 1,
            "cron": "0 9 * * *",
            "input_data": {},
            "next_run_time": "",
        },
        finds="expert",
        let_through=(404, "Schedule not found"),
    ),
    "expert budget reset": Route(
        method="POST",
        path="/api/experts/{id}/budget/reset",
        body={"window": "week"},
        finds="expert",
        let_through=(200, "the expert"),
    ),
    "expert routine enable": Route(
        method="POST",
        path="/api/experts/{id}/routines/no-such-routine/enable",
        finds="expert",
        let_through=(404, "Routine not found"),
    ),
    "scheduled chat resume": Route(
        method="POST",
        path="/api/schedules/followups/{id}/resume",
        finds="scheduled chat",
        # Nothing paused it, so there is nothing to resume.
        let_through=(404, "This scheduled chat is not paused."),
    ),
    "scheduled chat cadence": Route(
        method="POST",
        path="/api/schedules/followups/{id}/cadence",
        body={"cron": "0 0 1 1 *"},
        finds="scheduled chat",
        let_through=(400, "That cadence is not one this scheduled chat can switch to."),
    ),
}

# What a route answers for a scheduled chat the organization open doesn't
# list: the same as for one that doesn't exist.
SCHEDULED_CHAT_NOT_LISTED = {
    "scheduled chat resume": (404, "This scheduled chat is not paused."),
    "scheduled chat cadence": (404, "This scheduled chat has no cadence to change."),
}


class Row(BaseModel):
    route: str
    # Where what it acts on lives, and which organization is open.
    lives_in: Place
    open: Open
    expect: tuple[int, Any]

    @property
    def name(self) -> str:
        return f"{self.route}: {self.lives_in}'s, {self.open} open"


def _found_anywhere(route: str) -> list[Row]:
    """A route that finds what it acts on by owner, wherever that lives."""
    return [
        Row(route=route, lives_in="company", open="personal", expect=_let(route)),
        Row(
            route=route,
            lives_in="personal",
            open="company",
            expect=(402, PERSONAL_FROM_THE_COMPANY),
        ),
    ]


def _found_where_open(route: str) -> list[Row]:
    """A route that finds an expert only in the organization open."""
    return [
        Row(route=route, lives_in="company", open="personal", expect=EXPERT_NOT_FOUND),
        Row(route=route, lives_in="personal", open="company", expect=EXPERT_NOT_FOUND),
        Row(route=route, lives_in="company", open="company", expect=_let(route)),
        Row(
            route=route,
            lives_in="personal",
            open="personal",
            expect=(402, PERSONAL_HERE),
        ),
    ]


def _listed_where_open(route: str) -> list[Row]:
    """A route that finds a scheduled chat in the organization open's listing,
    which a legacy one with no organization is in from anywhere."""
    return [
        Row(
            route=route,
            lives_in="company",
            open="personal",
            expect=SCHEDULED_CHAT_NOT_LISTED[route],
        ),
        Row(route=route, lives_in="company", open="company", expect=_let(route)),
        Row(
            route=route,
            lives_in="legacy",
            open="company",
            expect=(402, PERSONAL_FROM_THE_COMPANY),
        ),
        Row(
            route=route, lives_in="legacy", open="personal", expect=(402, PERSONAL_HERE)
        ),
    ]


def _let(route: str) -> tuple[int, Any]:
    return ROUTES[route].let_through


# The routes that find what they act on by owner alone, wherever it lives:
# the chats and webhooks someone had in an organization.
FOUND_BY_OWNER = ("at-reset", "chat desktop", "recording start", "webhook ping")


def _refused_on_the_companys(here: str, elsewhere: str) -> list[Row]:
    """Each of those on the company's chat or webhook: refused (403) in the
    request context's words (*here*) with the company's organization open,
    and in words naming the company (*elsewhere*) with another one open."""
    return [
        Row(
            route=route,
            lives_in="company",
            open=open_,
            expect=(403, here if open_ == "company" else elsewhere),
        )
        for route in FOUND_BY_OWNER
        for open_ in ("company", "second company", "personal")
    ]


ROWS = [
    *_found_anywhere("at-reset"),
    *_found_anywhere("chat desktop"),
    *_found_anywhere("recording start"),
    *_found_anywhere("webhook ping"),
    *_found_anywhere("chat with an expert"),
    *_found_where_open("expert desktop"),
    *_found_where_open("expert credentials"),
    *_found_where_open("expert skills"),
    *_found_where_open("expert workflows"),
    *_found_where_open("expert schedules resume"),
    *_found_where_open("expert workflow schedule resume"),
    *_found_where_open("expert budget reset"),
    *_found_where_open("expert routine enable"),
    *_listed_where_open("scheduled chat resume"),
    *_listed_where_open("scheduled chat cadence"),
]


def _refused_on(listed: str) -> list[Row]:
    """The rows above in which the route *listed* ("METHOD /path", as the
    paywall test names it) refuses for a plan (402)."""
    method = listed.split(" ", 1)[0]
    served = dict(_routes_with_a_user())[listed]
    return [
        row
        for row in ROWS
        if row.expect[0] == 402
        and ROUTES[row.route].method == method
        and served.path_regex.match(ROUTES[row.route].path.replace("{id}", "x"))
    ]


class World(BaseModel):
    owner: Account
    member: Account
    orgs: dict[str, str]
    teams: dict[str, str]
    company_name: str
    chats: dict[str, str]
    experts: dict[str, str]
    webhooks: dict[str, str]
    scheduled_chats: dict[str, str]

    def open(self, place: Open) -> dict[str, str]:
        return {"X-Org-Id": self.orgs[place], "X-Team-Id": self.teams[place]}

    def found(self, route: Route, place: Place) -> str:
        return {
            "chat": self.chats,
            "webhook": self.webhooks,
            "expert": self.experts,
            "scheduled chat": self.scheduled_chats,
        }[route.finds][place]


@pytest.fixture(autouse=True)
def organizations_on(monkeypatch: pytest.MonkeyPatch, set_platform_payment):
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    # The stack has no cloud computers, as CI has none: a desktop the plan
    # lets through says so rather than open one.
    monkeypatch.setenv("CHAT_USE_E2B_SANDBOX", "false")
    # The deployment offers chats on its own model route, as the hosted
    # platform does; this stack has no model key, so its dummy engine stands
    # in. Without a route, a chat with an expert is refused before its plan.
    monkeypatch.setattr(transports.config, "test_mode", True)
    set_platform_payment(True)


@pytest_asyncio.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    previous = dict(app.dependency_overrides)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as c:
        yield c
    app.dependency_overrides.clear()
    app.dependency_overrides.update(previous)


@pytest_asyncio.fixture
async def world(server: SpinTestServer) -> AsyncIterator[World]:
    """A member with no plan of their own in a company on Business, with a
    chat, an expert and a webhook of theirs in each of the company's
    organization and their personal one, and a scheduled chat in the
    company's and a legacy one in none. They work in a
    second company too, where they have nothing."""
    accounts: list[Account] = []
    scheduled: list[str] = []
    try:
        owner = await make_account("by-id-owner", "PRO")
        accounts.append(owner)
        member = await make_account("by-id-member", "NO_TIER")
        accounts.append(member)
        company, company_team = await make_team_org(
            owner, Plan(tier="BUSINESS"), member
        )
        second, second_team = await make_team_org(owner, Plan(tier="BUSINESS"), member)
        personal_team = await prisma.team.find_first_or_raise(
            where={"orgId": member.personal_org_id, "isDefault": True}
        )
        orgs = {
            "company": company,
            "personal": member.personal_org_id,
            "second company": second,
        }
        teams = {
            "company": company_team,
            "personal": personal_team.id,
            "second company": second_team,
        }
        company_org = await prisma.organization.find_unique_or_raise(
            where={"id": company}
        )
        chats, experts, webhooks = {}, {}, {}
        for place in ("company", "personal"):
            chat = await create_chat_session(
                member.user_id,
                dry_run=False,
                organization_id=orgs[place],
                team_id=teams[place],
            )
            chats[place] = chat.session_id
            experts[place] = await _expert(member, orgs[place], teams[place])
            webhooks[place] = await _webhook(member, orgs[place], teams[place])
        scheduler = get_scheduler_client()
        for place, org_id, team_id in (
            ("company", company, company_team),
            ("legacy", None, None),
        ):
            job = await scheduler.add_copilot_turn_schedule(
                user_id=member.user_id,
                message="Check the weekly numbers.",
                cron="0 9 * * 1",
                user_timezone="UTC",
                organization_id=org_id,
                team_id=team_id,
            )
            scheduled.append(job.id)
        yield World(
            owner=owner,
            member=member,
            orgs=orgs,
            teams=teams,
            company_name=company_org.name,
            chats=chats,
            experts=experts,
            webhooks=webhooks,
            scheduled_chats=dict(zip(("company", "legacy"), scheduled)),
        )
    finally:
        try:
            for job_id in scheduled:
                await get_scheduler_client().delete_schedule(
                    job_id, user_id=accounts[1].user_id
                )
            users = [account.user_id for account in accounts]
            await prisma.integrationwebhook.delete_many(where={"userId": {"in": users}})
        finally:
            await clean_up(accounts)


async def test_the_plan_of_the_organization_the_work_is_in_decides(
    world: World, client: httpx.AsyncClient, real_entitlement: None
):
    """Ruling 12-20, T1: with their personal organization open, a covered
    member is let through on a chat, webhook or expert chat that lives in the
    company's organization; with the company's open, they are refused (402)
    on one in their personal organization. Every route, both ways, and every
    route the paywall test lists as checking after its lookup refuses in at
    least one row."""
    unrefused = sorted(
        listed for listed in CHECKED_AFTER_THE_LOOKUP if not _refused_on(listed)
    )
    assert not unrefused, f"Give these routes a refusal row here: {unrefused}"
    _signed_in(world.member)

    answers = {row.name: await _ask(client, world, row) for row in ROWS}

    wrong = {
        row.name: {"expected": row.expect, "answered": answers[row.name]}
        for row in ROWS
        if answers[row.name] != row.expect
    }
    assert not wrong, wrong


async def test_someone_their_company_suspended_is_refused_on_what_they_had_there(
    world: World, client: httpx.AsyncClient, real_entitlement: None
):
    """Ruling 12-20, T3: someone the company has suspended, as removing them
    does first, is refused (403, not a member) on a chat or webhook they had
    there, though the company's plan is still live. With the company's
    organization open, in the request context's words, which tell the web app
    it has lost the organization it has open. With a second company's open,
    where they still work, or their personal one, in words naming the company,
    so the web app keeps the one open, even when the company's name can't be
    read. An expert they hired there isn't found any more."""
    await start_org_member_removal(
        world.orgs["company"], world.member.user_id, world.owner.user_id
    )
    _signed_in(world.member)
    rows = _refused_on_the_companys(
        here=NOT_AN_ACTIVE_MEMBER_DETAIL,
        elsewhere=(
            f"This is in {world.company_name}, where you're not an active member, "
            "so you can't use this feature."
        ),
    ) + [
        Row(
            route="chat with an expert",
            lives_in="company",
            open="personal",
            expect=EXPERT_NOT_FOUND,
        )
    ]

    answers = {row.name: await _ask(client, world, row) for row in rows}
    # A company whose name can't be read: one left blank.
    await prisma.organization.update(
        where={"id": world.orgs["company"]}, data={"name": " "}
    )
    unnamed = Row(
        route="at-reset",
        lives_in="company",
        open="second company",
        expect=(
            403,
            "This is in another organization, where you're not an active member, "
            "so you can't use this feature.",
        ),
    )
    answers[f"{unnamed.name}, its name blank"] = await _ask(client, world, unnamed)

    expected = {row.name: row.expect for row in rows}
    expected[f"{unnamed.name}, its name blank"] = unnamed.expect
    wrong = {
        name: {"expected": expect, "answered": answers[name]}
        for name, expect in expected.items()
        if answers[name] != expect
    }
    assert not wrong, wrong


async def test_a_company_deleted_since_is_named_from_another_organization(
    world: World, client: httpx.AsyncClient, real_entitlement: None
):
    """A company deleted since refuses (403) a chat or webhook someone had
    there: with its own organization open, in the request context's words,
    which tell the web app it has lost the organization it has open; with
    another one open, in words naming the company, so the web app keeps the
    one open."""
    await delete_org(world.orgs["company"], world.owner.user_id)
    _signed_in(world.member)
    rows = _refused_on_the_companys(
        here=ORGANIZATION_DELETED_DETAIL,
        elsewhere=(
            f"This is in {world.company_name}, which has been deleted, so you "
            "can't use this feature."
        ),
    )

    answers = {row.name: await _ask(client, world, row) for row in rows}

    wrong = {
        row.name: {"expected": row.expect, "answered": answers[row.name]}
        for row in rows
        if answers[row.name] != row.expect
    }
    assert not wrong, wrong


async def test_their_own_plan_does_not_reach_an_expert_in_a_company_whose_plan_ended(
    server: SpinTestServer, client: httpx.AsyncClient, real_entitlement: None
):
    """Someone on a plan of their own, with their company's organization open,
    is refused (402) on resetting or resuming an expert they hired there once
    the company's plan has ended: the plan of the organization the expert is
    in decides, never theirs."""
    accounts: list[Account] = []
    try:
        owner = await make_account("ended-plan-owner", "PRO")
        accounts.append(owner)
        company, company_team = await make_team_org(
            owner, Plan(tier="BUSINESS", ended=True)
        )
        expert = await _expert(owner, company, company_team)
        _signed_in(owner)
        answers = {}
        for name in ("expert budget reset", "expert schedules resume"):
            route = ROUTES[name]
            response = await client.request(
                route.method,
                route.path.replace("{id}", expert),
                headers={"X-Org-Id": company, "X-Team-Id": company_team},
                json=route.body,
            )
            answers[name] = response.status_code
        assert answers == {"expert budget reset": 402, "expert schedules resume": 402}
    finally:
        await clean_up(accounts)


async def _ask(client: httpx.AsyncClient, world: World, row: Row) -> tuple[int, Any]:
    """The route's answer for the row: its status, and its detail (or body)
    put as the row puts it."""
    route = ROUTES[row.route]
    found = world.found(route, row.lives_in)
    body = route.body and {
        key: found if value == "{id}" else value for key, value in route.body.items()
    }
    response = await client.request(
        route.method,
        route.path.replace("{id}", found),
        headers=world.open(row.open),
        params=route.params,
        json=body,
    )
    return response.status_code, _said(response, world)


def _said(response: httpx.Response, world: World) -> Any:
    """What the answer says, in the words a row expects: a refusal's detail,
    or, for an answer that let the person through, what it gave them."""
    body = response.json()
    if response.status_code == 200 and isinstance(body, dict):
        if "skills" in body:
            return "the expert"
        if body.get("organization_id") == world.orgs["company"]:
            return "a chat in the expert's organization"
        return body
    if isinstance(body, dict) and "detail" in body:
        return body["detail"]
    return body


async def _expert(member: Account, org_id: str, team_id: str) -> str:
    """An expert *member* hired into the organization, as hiring leaves one."""
    expert = await prisma.expert.create(
        data={
            "ownerUserId": member.user_id,
            "name": f"Nova {uuid.uuid4().hex[:6]}",
            "role": "Analyst",
            "identity": "You are Nova, an analyst.",
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    return expert.id


async def _webhook(member: Account, org_id: str, team_id: str) -> str:
    """A webhook *member* made in the organization, on a provider that has no
    ping, so a ping the plan lets through answers that it sent none."""
    webhook = await prisma.integrationwebhook.create(
        data={
            "userId": member.user_id,
            "provider": CompassWebhookManager.PROVIDER_NAME.value,
            "credentialsId": "",
            "webhookType": "transcription",
            "resource": "",
            "events": ["transcription"],
            "config": "{}",
            "secret": uuid.uuid4().hex,
            "providerWebhookId": "",
            "organizationId": org_id,
            "teamId": team_id,
        }
    )
    return webhook.id


def _signed_in(account: Account) -> None:
    app.dependency_overrides[get_jwt_payload] = account.payload
    app.dependency_overrides[get_user_id] = lambda: account.user_id
