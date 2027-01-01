"""The team list's fields for the person asking, and the record of their use
of a team, through the real app and database (``orgs/team_db.list_teams``,
``orgs/team_details``, ``orgs/team_use``).

The sidebar lists a member's teams by when they last used each; a team they
only look at never gets a time. All teams (``?detail=full``) adds each team's
workflow count, where the caller may view its workflows, and, for owners and
admins, its admins.
"""

import asyncio
from collections.abc import AsyncIterator
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
import pytest_asyncio
from pydantic import BaseModel
from pytest_mock import MockerFixture

from backend.api.request_path.conftest import (
    Account,
    Accounts,
    held_shared,
    waiting_on,
)
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")


class Company(BaseModel):
    """A team org and its people. General is the default team. Design is open,
    with the member in it; Ops is open, with only the owner in it; Secret is
    private, with the team admin as its admin."""

    org_id: str
    general: str
    design: str
    ops: str
    secret: str
    owner: Account
    admin: Account
    member: Account
    team_admin: Account

    def as_(self, person: Account) -> dict[str, str]:
        """*person*'s headers in the company, at its home."""
        return {**person.signed_in(), "X-Org-Id": self.org_id}

    def teams_url(self) -> str:
        return f"/api/orgs/{self.org_id}/workspaces"

    def used_url(self, team_id: str) -> str:
        return f"/api/orgs/{self.org_id}/workspaces/{team_id}/used"


@pytest_asyncio.fixture(loop_scope="session")
async def company(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[Company]:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    owner = await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    people = {
        "admin": await _in_company(accounts, org_id, general, is_admin=True),
        "member": await _in_company(accounts, org_id, general),
        "team_admin": await _in_company(accounts, org_id, general),
    }
    design = await accounts.team(org_id, people["member"])
    ops = await accounts.team(org_id, owner)
    secret = await prisma.team.create(
        data={"name": "Secret", "orgId": org_id, "joinPolicy": "PRIVATE"}
    )
    await prisma.teammember.create(
        data={
            "teamId": secret.id,
            "userId": people["team_admin"].user_id,
            "isAdmin": True,
            "status": "ACTIVE",
        }
    )
    yield Company(
        org_id=org_id,
        general=general,
        design=design,
        ops=ops,
        secret=secret.id,
        owner=owner,
        **people,
    )


async def _in_company(
    accounts: Accounts,
    org_id: str,
    general: str,
    *,
    is_admin: bool = False,
) -> Account:
    """A new person in the company and its default team, with the same role in
    both, as accepting an invitation makes them."""
    person = await accounts.personal()
    roles = {"isAdmin": is_admin}
    await prisma.orgmember.create(
        data={"orgId": org_id, "userId": person.user_id, "status": "ACTIVE", **roles}
    )
    await prisma.teammember.create(
        data={
            "teamId": general,
            "userId": person.user_id,
            "status": "ACTIVE",
            **roles,
        }
    )
    return person


async def _teams(
    api: httpx.AsyncClient, company: Company, person: Account, detail: bool = False
) -> dict[str, dict]:
    response = await api.get(
        company.teams_url(),
        params={"detail": "full"} if detail else None,
        headers=company.as_(person),
    )
    assert response.status_code == 200, response.text
    return {team["id"]: team for team in response.json()}


async def _team(
    api: httpx.AsyncClient, company: Company, person: Account, team_id: str
) -> dict:
    response = await api.get(
        f"{company.teams_url()}/{team_id}", headers=company.as_(person)
    )
    assert response.status_code == 200, response.text
    return response.json()


async def _use(team_id: str, person: Account) -> datetime | None:
    row = await prisma.teammemberuse.find_unique(
        where={"teamId_userId": {"teamId": team_id, "userId": person.user_id}}
    )
    return row.lastUsedAt if row else None


async def _joined_at(team_id: str, person: Account) -> datetime:
    membership = await prisma.teammember.find_unique_or_raise(
        where={"teamId_userId": {"teamId": team_id, "userId": person.user_id}}
    )
    return membership.joinedAt


def _when(value: str | None) -> datetime | None:
    return datetime.fromisoformat(value) if value is not None else None


# --- The list, per person ---------------------------------------------------


@pytest.mark.parametrize("detail", [False, True])
async def test_a_plain_member_sees_their_teams_and_the_open_ones_and_no_admins(
    api: httpx.AsyncClient, company: Company, detail: bool
) -> None:
    teams = await _teams(api, company, company.member, detail=detail)

    assert set(teams) == {company.general, company.design, company.ops}
    assert all(team["admins"] is None for team in teams.values())
    assert teams[company.design]["is_member"] is True
    assert teams[company.design]["is_team_admin"] is False
    assert teams[company.ops]["is_member"] is False


@pytest.mark.parametrize("who", ["owner", "admin"])
async def test_an_owner_or_admin_sees_every_team_and_each_teams_admins(
    api: httpx.AsyncClient, company: Company, who: str
) -> None:
    person = getattr(company, who)
    teams = await _teams(api, company, person, detail=True)

    assert set(teams) == {
        company.general,
        company.design,
        company.ops,
        company.secret,
    }
    # A private team they aren't in: its admins are named; its description
    # stays hidden, as it was.
    secret = teams[company.secret]
    assert secret["is_member"] is False
    assert secret["description"] is None
    assert [admin["user_id"] for admin in secret["admins"]] == [
        company.team_admin.user_id
    ]
    assert secret["admins"][0]["email"] == f"{company.team_admin.user_id}@example.com"
    assert person.user_id in {
        admin["user_id"] for admin in teams[company.general]["admins"]
    }
    assert teams[company.general]["is_team_admin"] is True
    assert teams[company.design]["admins"] == []
    assert all(team["workflow_count"] == 0 for team in teams.values())


async def test_without_detail_the_list_carries_no_counts_or_admins(
    api: httpx.AsyncClient, company: Company
) -> None:
    teams = await _teams(api, company, company.owner)

    assert len(teams) == 4
    for team in teams.values():
        assert team["workflow_count"] is None
        assert team["admins"] is None


@pytest.mark.parametrize(
    "who, place, maker",
    [
        ("owner", "secret", "team_admin"),
        ("admin", "design", "member"),
        ("member", "ops", "owner"),
    ],
)
async def test_a_count_follows_the_row_rule_for_someone_looking_from_outside(
    api: httpx.AsyncClient,
    accounts: Accounts,
    company: Company,
    who: str,
    place: str,
    maker: str,
) -> None:
    """Someone who may look at a team they aren't in reads its workflow count,
    as the row rule lets them: the owner a private team's, an org admin and a
    plain member an open one's. The library doesn't list them its workflows
    yet, refusing them the team's ``X-Team-Id``, until view-only team
    contexts land."""
    person, team_id = getattr(company, who), getattr(company, place)
    kept, _ = [
        await accounts.workflow(getattr(company, maker), company.org_id, team_id)
        for _ in range(2)
    ]
    # One the team keeps, and one its member added for themselves, which isn't counted.
    await prisma.libraryagent.update(
        where={"id": kept.library_agent_id},
        data={"userId": None, "ownerType": "TEAM"},
    )

    teams = await _teams(api, company, person, detail=True)
    one = await _team(api, company, person, team_id)
    library = await api.get(
        "/api/library/agents", headers=person.headers(company.org_id, team_id)
    )

    assert teams[team_id]["is_member"] is False
    assert teams[team_id]["workflow_count"] == 1
    assert one["workflow_count"] == 1
    assert library.status_code == 403, library.text


async def test_a_teams_workflow_count_is_the_length_of_its_library_list(
    api: httpx.AsyncClient, accounts: Accounts, company: Company
) -> None:
    kept, deleted, archived, hidden = [
        await accounts.workflow(company.member, company.org_id, company.design)
        for _ in range(4)
    ]
    for workflow, change in (
        (deleted, {"isDeleted": True}),
        (archived, {"isArchived": True}),
        (hidden, {"isHidden": True}),
    ):
        await prisma.libraryagent.update(
            where={"id": workflow.library_agent_id}, data=change
        )

    teams = await _teams(api, company, company.member, detail=True)
    one = await _team(api, company, company.member, company.design)
    listed = await api.get(
        "/api/library/agents",
        params={"is_hidden": "false", "page_size": 50},
        headers=company.member.headers(company.org_id, company.design),
    )

    assert listed.status_code == 200, listed.text
    library = listed.json()
    assert [agent["id"] for agent in library["agents"]] == [kept.library_agent_id]
    assert library["pagination"]["total_items"] == 1
    assert teams[company.design]["workflow_count"] == 1
    assert one["workflow_count"] == 1


async def test_a_single_team_says_what_the_list_says_of_it(
    api: httpx.AsyncClient, accounts: Accounts, company: Company
) -> None:
    """Its admins stay the list's to say, and a team out of sight isn't found."""
    has = {company.general: 0, company.design: 1, company.ops: 2, company.secret: 3}
    makers = {company.design: company.member, company.secret: company.team_admin}
    for team_id, workflows in has.items():
        for _ in range(workflows):
            maker = makers.get(team_id, company.owner)
            made = await accounts.workflow(maker, company.org_id, team_id)
            # One that the team keeps, which everybody who sees the team counts.
            await prisma.libraryagent.update(
                where={"id": made.library_agent_id},
                data={"userId": None, "ownerType": "TEAM"},
            )
    for person in (company.owner, company.admin, company.member, company.team_admin):
        teams = await _teams(api, company, person, detail=True)
        for team_id in (company.general, company.design, company.ops, company.secret):
            if team_id in teams:
                one = await _team(api, company, person, team_id)
                assert one == {**teams[team_id], "admins": None}
                assert one["workflow_count"] == has[team_id]
            else:
                answer = await api.get(
                    f"{company.teams_url()}/{team_id}", headers=company.as_(person)
                )
                assert answer.status_code == 404, answer.text


async def test_no_count_where_the_caller_may_not_view_the_workflows(
    api: httpx.AsyncClient, accounts: Accounts, company: Company
) -> None:
    """A workspace of one's personal organization, once one has left it."""
    me = company.member
    workspace = await accounts.team(me.org_id, me)
    await prisma.teammember.delete_many(where={"teamId": workspace})
    url, headers = f"/api/orgs/{me.org_id}/workspaces", me.headers()

    listed = await api.get(url, params={"detail": "full"}, headers=headers)
    one = await api.get(f"{url}/{workspace}", headers=headers)

    assert one.status_code == 200, one.text
    assert one.json()["workflow_count"] is None
    [same] = [team for team in listed.json() if team["id"] == workspace]
    assert same["workflow_count"] is None


# --- Recording a use --------------------------------------------------------


async def test_using_a_team_records_when_and_orders_by_it(
    api: httpx.AsyncClient, company: Company
) -> None:
    before = await _teams(api, company, company.member)
    joined = await _joined_at(company.design, company.member)
    assert _when(before[company.design]["last_used_at"]) == joined

    first = await api.post(
        company.used_url(company.design), headers=company.as_(company.member)
    )
    assert first.status_code == 204, first.text
    used = await _use(company.design, company.member)
    after = await _teams(api, company, company.member)

    assert used is not None and used >= joined
    assert _when(after[company.design]["last_used_at"]) == used
    # Only the team used moves: General still reads its joining time.
    assert _when(after[company.general]["last_used_at"]) == await _joined_at(
        company.general, company.member
    )

    # Using it again moves the time. Back-dated first, the move shows even
    # within the millisecond the column keeps.
    long_ago = datetime(2000, 1, 1, tzinfo=timezone.utc)
    await prisma.teammemberuse.update(
        where={
            "teamId_userId": {
                "teamId": company.design,
                "userId": company.member.user_id,
            }
        },
        data={"lastUsedAt": long_ago},
    )
    again = await api.post(
        company.used_url(company.design), headers=company.as_(company.member)
    )
    assert again.status_code == 204, again.text
    later = await _use(company.design, company.member)
    listed = await _teams(api, company, company.member)
    assert later is not None and later > long_ago
    assert _when(listed[company.design]["last_used_at"]) == later


@pytest.mark.parametrize("who", ["owner", "admin", "team_admin", "removing"])
async def test_using_a_team_is_refused_to_anyone_not_an_active_member(
    api: httpx.AsyncClient, company: Company, who: str
) -> None:
    """The owner, an org admin and a plain member who aren't in Design, and its
    member once their removal has started: 404, and nothing written."""
    person = company.member if who == "removing" else getattr(company, who)
    if who == "removing":
        await prisma.teammember.update(
            where={
                "teamId_userId": {
                    "teamId": company.design,
                    "userId": company.member.user_id,
                }
            },
            data={"status": "SUSPENDED"},
        )

    response = await api.post(
        company.used_url(company.design), headers=company.as_(person)
    )

    assert response.status_code == 404, response.text
    assert await _use(company.design, person) is None


async def test_using_a_team_from_another_organization_says_to_switch_to_it(
    api: httpx.AsyncClient, company: Company
) -> None:
    """Design's member, asking from their personal organization: 403, saying
    to switch to the company, and nothing written."""
    response = await api.post(
        company.used_url(company.design),
        headers={**company.member.signed_in(), "X-Org-Id": company.member.org_id},
    )

    assert response.status_code == 403, response.text
    assert response.json()["detail"] == (
        "Switch to this organization to record team use"
    )
    assert await _use(company.design, company.member) is None


async def test_a_team_someone_only_looks_at_never_gets_a_use_time(
    api: httpx.AsyncClient, company: Company
) -> None:
    """Design's member uses it; the owner, who isn't in it, lists it with no
    time, before and after trying to use it and to open its workflows."""
    used = await api.post(
        company.used_url(company.design), headers=company.as_(company.member)
    )
    assert used.status_code == 204, used.text

    before = await _teams(api, company, company.owner, detail=True)
    refused = await api.post(
        company.used_url(company.design), headers=company.as_(company.owner)
    )
    looked = await api.get(
        "/api/library/agents",
        headers=company.owner.headers(company.org_id, company.design),
    )
    after = await _teams(api, company, company.owner, detail=True)

    assert refused.status_code == 404
    # The owner isn't in Design, and the library refuses them its workflows.
    assert looked.status_code == 403, looked.text
    for teams in (before, after):
        assert teams[company.design]["is_member"] is False
        assert teams[company.design]["last_used_at"] is None
    assert await _use(company.design, company.owner) is None


async def test_leaving_a_team_deletes_its_use_and_rejoining_starts_from_joining(
    api: httpx.AsyncClient, company: Company, mocker: MockerFixture
) -> None:
    # Leaving lists the member's schedules there, over the scheduler's RPC.
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[])
    for where in (
        "backend.api.features.account_deletion.scheduled_work.get_scheduler_client",
        "backend.util.clients.get_scheduler_client",
    ):
        mocker.patch(where, return_value=scheduler)
    member, ops = company.member, company.ops
    team_url = f"{company.teams_url()}/{ops}"

    joined = await api.post(f"{team_url}/join", headers=company.as_(member))
    assert joined.status_code == 200, joined.text
    used = await api.post(company.used_url(ops), headers=company.as_(member))
    assert used.status_code == 204, used.text
    assert await _use(ops, member) is not None

    left = await api.post(f"{team_url}/leave", headers=company.as_(member))
    assert left.status_code == 204, left.text
    assert await _use(ops, member) is None

    rejoined = await api.post(f"{team_url}/join", headers=company.as_(member))
    assert rejoined.status_code == 200, rejoined.text
    teams = await _teams(api, company, member)
    assert _when(teams[ops]["last_used_at"]) == await _joined_at(ops, member)


# --- Writes -----------------------------------------------------------------


async def test_a_write_answers_with_the_team_as_the_writers_list_shows_it(
    api: httpx.AsyncClient, company: Company
) -> None:
    """Creating, joining and renaming a team, and saving it with nothing to
    change, each answer with it as the list then shows it to whoever wrote:
    the creator as its admin, and each person's time, here when they joined."""
    owner, member = company.owner, company.member

    created = await api.post(
        company.teams_url(), json={"name": "Launch"}, headers=company.as_(owner)
    )
    assert created.status_code == 200, created.text
    launch = created.json()["id"]
    assert created.json()["is_team_admin"] is True
    assert _when(created.json()["last_used_at"]) == await _joined_at(launch, owner)
    assert created.json() == (await _teams(api, company, owner))[launch]

    joined = await api.post(
        f"{company.teams_url()}/{launch}/join", headers=company.as_(member)
    )
    assert joined.status_code == 200, joined.text
    assert _when(joined.json()["last_used_at"]) == await _joined_at(launch, member)
    assert joined.json() == (await _teams(api, company, member))[launch]

    renamed = await api.patch(
        f"{company.teams_url()}/{launch}",
        json={"name": "Launch week"},
        headers=company.as_(owner),
    )
    assert renamed.status_code == 200, renamed.text
    assert renamed.json()["name"] == "Launch week"
    assert renamed.json() == (await _teams(api, company, owner))[launch]

    unchanged = await api.patch(
        f"{company.teams_url()}/{launch}", json={}, headers=company.as_(owner)
    )
    assert unchanged.status_code == 200, unchanged.text
    assert unchanged.json() == (await _teams(api, company, owner))[launch]


# --- Locks ------------------------------------------------------------------


async def test_recording_a_use_does_not_wait_for_the_companys_lock(
    api: httpx.AsyncClient, company: Company
) -> None:
    """A use is written while an open live check holds the shared side of the
    company's tenancy lock. A change to the same membership row waits for it:
    the row's trigger takes the exclusive side, which is why a use isn't kept
    there."""
    org_lock = f"tenancy:org:{company.org_id}"
    membership = {
        "teamId_userId": {"teamId": company.design, "userId": company.member.user_id}
    }
    async with held_shared(org_lock) as commit:
        use = asyncio.create_task(
            api.post(
                company.used_url(company.design), headers=company.as_(company.member)
            )
        )
        started = [use]
        try:
            assert not await _waits(use, [org_lock])
            assert (await use).status_code == 204

            change = asyncio.create_task(
                prisma.teammember.update(where=membership, data={"isAdmin": True})
            )
            started.append(change)
            assert await _waits(change, [org_lock])
        finally:
            # Let go of the lock first: the change waits on it. Then nothing
            # this test started outlives it, whatever failed above.
            await commit()
            await asyncio.gather(*started, return_exceptions=True)
        assert change.result() is not None
    assert await _use(company.design, company.member) is not None


async def test_the_membership_trigger_still_locks_on_every_update(
    accounts: Accounts,
) -> None:
    """The lock test's control relies on it, and so does every membership
    change: the trigger has no column list. (``accounts`` connects Prisma.)"""
    rows = await prisma.query_raw(
        """
        SELECT pg_get_triggerdef(t.oid) AS definition
        FROM pg_trigger t
        WHERE t.tgname = 'a_lock_live_tenancy_change'
          AND t.tgrelid = to_regclass('"TeamMember"')
        """
    )

    assert len(rows) == 1, rows
    assert "BEFORE INSERT OR DELETE OR UPDATE ON" in rows[0]["definition"]
    assert "UPDATE OF" not in rows[0]["definition"]


async def _waits(change: asyncio.Task, keys: list[str]) -> bool:
    """Whether *change* waits for one of *keys*, read from ``pg_locks``, rather
    than finishing first. *change* is never cancelled: a task stuck on a
    database lock is let go by whoever holds it."""
    waiting = asyncio.create_task(waiting_on(keys))
    try:
        done, _ = await asyncio.wait(
            {change, waiting}, return_when=asyncio.FIRST_COMPLETED
        )
        if change in done:
            return False
        waiting.result()
        return True
    finally:
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)


# --- Organizations off ------------------------------------------------------


async def test_with_organizations_off_the_list_is_as_before_and_use_is_refused(
    api: httpx.AsyncClient, accounts: Accounts
) -> None:
    """Organizations are off by default here: an account lists its personal
    org's default team only, without the All teams fields even when it asks,
    and can't record a use."""
    me = await accounts.personal()
    headers = {**me.signed_in(), "X-Org-Id": me.org_id}

    response = await api.get(
        f"/api/orgs/{me.org_id}/workspaces",
        params={"detail": "full"},
        headers=headers,
    )
    used = await api.post(
        f"/api/orgs/{me.org_id}/workspaces/{me.team_id}/used", headers=headers
    )

    assert response.status_code == 200, response.text
    [team] = response.json()
    assert team["id"] == me.team_id
    assert team["workflow_count"] is None
    assert team["admins"] is None
    assert used.status_code == 403
    assert await prisma.teammemberuse.count(where={"userId": me.user_id}) == 0
