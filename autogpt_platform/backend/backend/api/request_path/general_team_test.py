"""A company's default team is General, through the real app and database
(`orgs/general_team.py`): what a new company and a converted personal
organization call it, the migration that renames existing companies' teams,
and the guards that keep everyone in it with their organization role. A
personal organization's default team keeps its name."""

from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from pytest_mock import MockerFixture

from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

MIGRATION = (
    Path(__file__).parents[3]
    / "migrations"
    / "20261214130000_general_team_name"
    / "migration.sql"
)


async def _name(team_id: str) -> str:
    return (await prisma.team.find_unique_or_raise(where={"id": team_id})).name


async def _rename(team_id: str, name: str) -> None:
    await prisma.team.update(where={"id": team_id}, data={"name": name})


async def _run_the_migration_on(org_ids: list[str]) -> None:
    """The migration's rename, confined to *org_ids*: other tests share the
    database."""
    sql = MIGRATION.read_text(encoding="utf-8")
    start = sql.index('UPDATE "Team"')
    rename = sql[start : sql.index(";", start)]
    for org_id in org_ids:
        await prisma.execute_raw(f'{rename} AND t."orgId" = $1', org_id)


def _in(account: Account, org_id: str) -> dict[str, str]:
    return {**account.signed_in(), "X-Org-Id": org_id}


@pytest.fixture
def organizations_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")


@pytest.fixture
def no_schedules(mocker: MockerFixture) -> None:
    """A removal lists the member's schedules on the scheduler, a service
    these tests don't start."""
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[])
    for where in (
        "backend.api.features.account_deletion.scheduled_work.get_scheduler_client",
        "backend.util.clients.get_scheduler_client",
    ):
        mocker.patch(where, return_value=scheduler)


# --- The name ---------------------------------------------------------------


async def test_a_new_company_calls_its_default_team_general(
    accounts: Accounts,
) -> None:
    owner = await accounts.personal()

    _, general = await accounts.team_org(owner)

    assert await _name(general) == "General"


async def test_converting_a_personal_org_renames_its_default_team(
    accounts: Accounts,
) -> None:
    owner = await accounts.personal()
    assert await _name(owner.team_id) == "Default"

    await accounts.convert(owner)

    assert await _name(owner.team_id) == "General"
    membership = await prisma.teammember.find_unique_or_raise(
        where={"teamId_userId": {"teamId": owner.team_id, "userId": owner.user_id}}
    )
    assert (membership.status, membership.isAdmin) == ("ACTIVE", True)


async def test_converting_keeps_a_default_team_someone_renamed(
    accounts: Accounts,
) -> None:
    owner = await accounts.personal()
    await _rename(owner.team_id, "Mine")

    await accounts.convert(owner)

    assert await _name(owner.team_id) == "Mine"


async def test_converting_keeps_default_beside_a_team_called_general(
    accounts: Accounts,
) -> None:
    """Team names are unique in an organization, so the conversion goes
    through and the default team keeps its name."""
    owner = await accounts.personal()
    await prisma.team.create(data={"name": "General", "orgId": owner.org_id})

    await accounts.convert(owner)

    assert await _name(owner.team_id) == "Default"


async def test_the_migration_renames_only_default_teams_still_called_default(
    accounts: Accounts,
) -> None:
    """A company still on "Default" gets General. One an admin renamed keeps
    its name, and so does one whose company has another team called General.
    A personal organization keeps "Default"."""
    owner = await accounts.personal()
    untouched_org, untouched = await accounts.team_org(owner)
    renamed_org, renamed = await accounts.team_org(owner)
    clash_org, clash = await accounts.team_org(owner)
    await _rename(untouched, "Default")
    await _rename(renamed, "Everyone at Acme")
    await _rename(clash, "Default")
    await prisma.team.create(data={"name": "General", "orgId": clash_org})

    await _run_the_migration_on([untouched_org, renamed_org, clash_org, owner.org_id])

    assert [
        await _name(team) for team in (untouched, renamed, clash, owner.team_id)
    ] == ["General", "Everyone at Acme", "Default", "Default"]


@pytest.mark.parametrize("organizations", ["false", "true"])
async def test_a_personal_orgs_default_team_keeps_its_name(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    organizations: str,
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", organizations)
    me = await accounts.personal()

    response = await api.get("/api/orgs/default", headers=me.signed_in())

    assert response.status_code == 200, response.text
    assert response.json()["default_team"]["name"] == "Default"


# --- The guards: refused on General, allowed on another team ----------------


async def _company(accounts: Accounts) -> tuple[Account, Account, str, str, str]:
    """An owner, a member, the company, its General, and another team the
    member is in."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(member, org_id, general)
    return owner, member, org_id, general, await accounts.team(org_id, member)


async def _is_member(team_id: str, user_id: str) -> bool:
    membership = await prisma.teammember.find_unique(
        where={"teamId_userId": {"teamId": team_id, "userId": user_id}}
    )
    return membership is not None and membership.status == "ACTIVE"


async def test_nobody_is_removed_from_general(
    api: httpx.AsyncClient,
    accounts: Accounts,
    organizations_on: None,
    no_schedules: None,
) -> None:
    owner, member, org_id, general, other = await _company(accounts)
    teams = f"/api/orgs/{org_id}/workspaces"

    refused = await api.delete(
        f"{teams}/{general}/members/{member.user_id}", headers=_in(owner, org_id)
    )
    removed = await api.delete(
        f"{teams}/{other}/members/{member.user_id}", headers=_in(owner, org_id)
    )

    assert refused.status_code == 400
    assert refused.json()["detail"] == (
        "Everyone in the organization is in General. To remove this person, "
        "remove them from the organization."
    )
    assert await _is_member(general, member.user_id)
    assert removed.status_code == 204, removed.text
    assert not await _is_member(other, member.user_id)


async def test_nobody_leaves_general_on_its_own(
    api: httpx.AsyncClient,
    accounts: Accounts,
    organizations_on: None,
    no_schedules: None,
) -> None:
    _, member, org_id, general, other = await _company(accounts)
    teams = f"/api/orgs/{org_id}/workspaces"

    refused = await api.post(f"{teams}/{general}/leave", headers=_in(member, org_id))
    left = await api.post(f"{teams}/{other}/leave", headers=_in(member, org_id))

    assert refused.status_code == 400
    assert refused.json()["detail"] == (
        "Everyone in the organization is in General, so it can't be left on its "
        "own. Leave the organization instead."
    )
    assert await _is_member(general, member.user_id)
    assert left.status_code == 204, left.text


async def test_generals_roles_follow_the_organization(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    owner, member, org_id, general, other = await _company(accounts)
    teams = f"/api/orgs/{org_id}/workspaces"

    refused = await api.patch(
        f"{teams}/{general}/members/{member.user_id}",
        json={"is_admin": True},
        headers=_in(owner, org_id),
    )
    promoted = await api.patch(
        f"{teams}/{other}/members/{member.user_id}",
        json={"is_admin": True},
        headers=_in(owner, org_id),
    )

    assert refused.status_code == 400
    assert refused.json()["detail"] == (
        "General's roles follow the organization's. Change the person's "
        "organization role instead."
    )
    in_general = await prisma.teammember.find_unique_or_raise(
        where={"teamId_userId": {"teamId": general, "userId": member.user_id}}
    )
    assert in_general.isAdmin is False
    assert promoted.status_code == 200, promoted.text
    assert promoted.json()["is_admin"] is True


async def test_nobody_is_added_to_general_with_a_role_of_its_own(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    """Joining the organization puts a person in General with their
    organization role. Someone in the organization but somehow not in General
    still isn't added through the team, where an admin could pick a role."""
    owner, _, org_id, general, other = await _company(accounts)
    newcomer = await accounts.personal()
    await prisma.orgmember.create(
        data={"orgId": org_id, "userId": newcomer.user_id, "status": "ACTIVE"}
    )
    teams = f"/api/orgs/{org_id}/workspaces"

    refused = await api.post(
        f"{teams}/{general}/members",
        json={"user_id": newcomer.user_id, "is_admin": True},
        headers=_in(owner, org_id),
    )
    added = await api.post(
        f"{teams}/{other}/members",
        json={"user_id": newcomer.user_id},
        headers=_in(owner, org_id),
    )

    assert refused.status_code == 400
    assert refused.json()["detail"] == (
        "Everyone in the organization is in General already, with their "
        "organization role."
    )
    assert not await _is_member(general, newcomer.user_id)
    assert added.status_code == 200, added.text


async def test_general_stays_open_and_unarchived(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    owner, _, org_id, general, other = await _company(accounts)
    teams = f"/api/orgs/{org_id}/workspaces"
    headers = _in(owner, org_id)

    private_general = await api.patch(
        f"{teams}/{general}", json={"join_policy": "PRIVATE"}, headers=headers
    )
    archived_general = await api.delete(f"{teams}/{general}", headers=headers)
    private_other = await api.patch(
        f"{teams}/{other}", json={"join_policy": "PRIVATE"}, headers=headers
    )

    assert private_general.status_code == 400
    assert archived_general.status_code == 400
    team = await prisma.team.find_unique_or_raise(where={"id": general})
    assert (team.joinPolicy, team.archivedAt) == ("OPEN", None)
    assert private_other.status_code == 200, private_other.text
    assert private_other.json()["join_policy"] == "PRIVATE"
