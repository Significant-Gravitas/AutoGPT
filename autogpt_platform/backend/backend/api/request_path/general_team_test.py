"""A company's default team is General, through the real app and database
(`orgs/general_team.py`): what a new company and a converted personal
organization call it, the migration that brings existing companies' teams in
line, and the guards and writes that keep everyone in it with their
organization role. A personal organization's default team keeps its name."""

from collections.abc import Awaitable, Callable
from datetime import timedelta
from pathlib import Path
from typing import TypeVar
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from prisma import Prisma
from prisma.enums import OrgMemberStatus
from prisma.types import TeamMemberUpdateInput
from pytest_mock import MockerFixture

from backend.api.features.orgs import db as org_db
from backend.api.features.orgs import general_team
from backend.api.request_path.conftest import Account, Accounts
from backend.data.db import prisma

pytestmark = pytest.mark.asyncio(loop_scope="session")

MIGRATION = (
    Path(__file__).parents[3]
    / "migrations"
    / "20261214130000_general_team_name"
    / "migration.sql"
)

Found = TypeVar("Found")


class _RolledBack(Exception):
    """Ends the transaction a migration test opens only to look inside it."""


async def _after_the_migration(read: Callable[[Prisma], Awaitable[Found]]) -> Found:
    """What *read* finds once the migration has run. It runs in a transaction
    that is then rolled back, since it reaches every organization in the
    database, which the run's other tests share, one at a time."""
    found: list[Found] = []
    with pytest.raises(_RolledBack):
        async with prisma.tx(timeout=timedelta(seconds=60)) as tx:
            await tx.execute_raw(MIGRATION.read_text(encoding="utf-8"))
            found.append(await read(tx))
            raise _RolledBack
    return found[0]


async def _name(team_id: str, client: Prisma = prisma) -> str:
    return (await client.team.find_unique_or_raise(where={"id": team_id})).name


async def _rename(team_id: str, name: str) -> None:
    await prisma.team.update(where={"id": team_id}, data={"name": name})


async def _roles(
    team_id: str, user_id: str, client: Prisma = prisma
) -> tuple[str, bool, bool] | None:
    """A person's membership of a team: its status, and whether they are an
    admin and a billing manager there; None when they have none."""
    membership = await client.teammember.find_unique(
        where={"teamId_userId": {"teamId": team_id, "userId": user_id}}
    )
    if membership is None:
        return None
    return (membership.status, membership.isAdmin, membership.isBillingManager)


async def _set_roles(
    team_id: str,
    user_id: str,
    *,
    is_admin: bool | None = None,
    is_billing_manager: bool | None = None,
) -> None:
    """Set a membership's roles directly, as no write in the app does."""
    data: TeamMemberUpdateInput = {}
    if is_admin is not None:
        data["isAdmin"] = is_admin
    if is_billing_manager is not None:
        data["isBillingManager"] = is_billing_manager
    await prisma.teammember.update(
        where={"teamId_userId": {"teamId": team_id, "userId": user_id}}, data=data
    )


async def _in_org(
    accounts: Accounts,
    org_id: str,
    *,
    is_admin: bool = False,
    is_billing_manager: bool = False,
    status: OrgMemberStatus = OrgMemberStatus.ACTIVE,
) -> Account:
    """A new person in *org_id*, in none of its teams."""
    person = await accounts.personal()
    await prisma.orgmember.create(
        data={
            "orgId": org_id,
            "userId": person.user_id,
            "status": status,
            "isAdmin": is_admin,
            "isBillingManager": is_billing_manager,
        }
    )
    return person


def _in(account: Account, org_id: str) -> dict[str, str]:
    return {**account.signed_in(), "X-Org-Id": org_id}


async def _company(accounts: Accounts) -> tuple[Account, Account, str, str, str]:
    """An owner, a member, the company, its General, and another team the
    member is in."""
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, general = await accounts.team_org(owner)
    await accounts.join(member, org_id, general)
    return owner, member, org_id, general, await accounts.team(org_id, member)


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
    assert await _roles(owner.team_id, owner.user_id) == ("ACTIVE", True, False)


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
    _, untouched = await accounts.team_org(owner)
    _, renamed = await accounts.team_org(owner)
    clash_org, clash = await accounts.team_org(owner)
    await _rename(untouched, "Default")
    await _rename(renamed, "Everyone at Acme")
    await _rename(clash, "Default")
    await prisma.team.create(data={"name": "General", "orgId": clash_org})

    async def names(tx: Prisma) -> list[str]:
        teams = (untouched, renamed, clash, owner.team_id)
        return [await _name(team, tx) for team in teams]

    assert await _after_the_migration(names) == [
        "General",
        "Everyone at Acme",
        "Default",
        "Default",
    ]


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


async def test_general_keeps_its_name_and_no_other_team_takes_it(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    owner, _, org_id, general, other = await _company(accounts)
    other_name = await _name(other)
    teams = f"/api/orgs/{org_id}/workspaces"
    headers = _in(owner, org_id)

    renamed = await api.patch(
        f"{teams}/{general}", json={"name": "Everyone"}, headers=headers
    )
    created = await api.post(teams, json={"name": "General"}, headers=headers)
    taken = await api.patch(
        f"{teams}/{other}", json={"name": " general "}, headers=headers
    )
    # Saving General's settings sends its name back unchanged, which is fine.
    described = await api.patch(
        f"{teams}/{general}",
        json={"name": "General", "description": "Everyone at Northwind"},
        headers=headers,
    )

    assert renamed.status_code == 400
    assert renamed.json()["detail"] == general_team.rename_refusal("General")
    assert created.status_code == 400
    assert created.json()["detail"] == general_team.RESERVED_NAME_REFUSAL
    assert taken.status_code == 400
    assert taken.json()["detail"] == general_team.RESERVED_NAME_REFUSAL
    assert described.status_code == 200, described.text
    assert described.json()["description"] == "Everyone at Northwind"
    assert (await _name(general), await _name(other)) == ("General", other_name)


# --- The roles --------------------------------------------------------------


async def test_the_migration_gives_everyone_in_general_their_organization_role(
    accounts: Accounts,
) -> None:
    """Roles in General that differ from the organization's become the
    organization's: its owner and admins are General's admins, and its
    billing managers its billing managers."""
    owner, member, org_id, general, _ = await _company(accounts)
    admin = await _in_org(accounts, org_id, is_admin=True)
    billing = await _in_org(accounts, org_id, is_billing_manager=True)
    for person in (admin, billing):
        await prisma.teammember.create(
            data={"teamId": general, "userId": person.user_id, "status": "ACTIVE"}
        )
    await _set_roles(general, owner.user_id, is_admin=False)
    await _set_roles(general, member.user_id, is_admin=True, is_billing_manager=True)

    async def roles(tx: Prisma) -> list[tuple[str, bool, bool] | None]:
        people = (owner, member, admin, billing)
        return [await _roles(general, person.user_id, tx) for person in people]

    assert await _after_the_migration(roles) == [
        ("ACTIVE", True, False),
        ("ACTIVE", False, False),
        ("ACTIVE", True, False),
        ("ACTIVE", False, True),
    ]


async def test_the_migration_puts_back_anyone_missing_from_general(
    accounts: Accounts,
) -> None:
    """Someone active in a company but missing from General is put back with
    their role, a billing manager included. Someone whose removal from the
    company has started isn't, nor is a personal organization's member."""
    _, _, org_id, general, _ = await _company(accounts)
    billing = await _in_org(accounts, org_id, is_billing_manager=True)
    leaving = await _in_org(accounts, org_id, status=OrgMemberStatus.SUSPENDED)
    host = await accounts.personal()
    guest = await _in_org(accounts, host.org_id)

    async def roles(tx: Prisma) -> list[tuple[str, bool, bool] | None]:
        return [
            await _roles(general, billing.user_id, tx),
            await _roles(general, leaving.user_id, tx),
            await _roles(host.team_id, guest.user_id, tx),
        ]

    assert await _after_the_migration(roles) == [("ACTIVE", False, True), None, None]


async def test_someone_who_joins_general_holds_their_organization_role(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    """An organization admin who is also a billing manager joins General as
    both, and the join answers with General as their list shows it."""
    _, _, org_id, general, _ = await _company(accounts)
    admin = await _in_org(accounts, org_id, is_admin=True, is_billing_manager=True)

    joined = await api.post(
        f"/api/orgs/{org_id}/workspaces/{general}/join", headers=_in(admin, org_id)
    )

    assert joined.status_code == 200, joined.text
    assert await _roles(general, admin.user_id) == ("ACTIVE", True, True)
    assert (joined.json()["is_member"], joined.json()["is_team_admin"]) == (True, True)


async def test_a_transfer_gives_both_owners_their_roles_in_general(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    """The new owner is General's admin, and the old owner, an admin of the
    organization now, holds that role there."""
    owner, member, org_id, general, _ = await _company(accounts)
    await _set_roles(general, owner.user_id, is_billing_manager=True)

    transferred = await api.post(
        f"/api/orgs/{org_id}/transfer-ownership",
        json={"new_owner_id": member.user_id},
        headers=_in(owner, org_id),
    )

    assert transferred.status_code == 200, transferred.text
    assert await _roles(general, member.user_id) == ("ACTIVE", True, False)
    assert await _roles(general, owner.user_id) == ("ACTIVE", True, False)


async def test_a_role_reaches_every_live_default_team(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    """With two live default teams, changing someone's role, or adding
    someone to the organization, reaches both."""
    owner, member, org_id, general, _ = await _company(accounts)
    second = await prisma.team.create(
        data={"name": "Everyone", "orgId": org_id, "isDefault": True}
    )
    await prisma.teammember.create(
        data={"teamId": second.id, "userId": member.user_id, "status": "ACTIVE"}
    )
    newcomer = await accounts.personal()

    promoted = await api.patch(
        f"/api/orgs/{org_id}/members/{member.user_id}",
        json={"is_admin": True},
        headers=_in(owner, org_id),
    )
    await org_db.add_org_member(
        org_id, newcomer.user_id, is_billing_manager=True, invited_by=owner.user_id
    )

    assert promoted.status_code == 200, promoted.text
    for team in (general, second.id):
        assert await _roles(team, member.user_id) == ("ACTIVE", True, False)
        assert await _roles(team, newcomer.user_id) == ("ACTIVE", False, True)


# --- The guards: refused on General, allowed on another team ----------------


async def _is_member(team_id: str, user_id: str) -> bool:
    membership = await _roles(team_id, user_id)
    return membership is not None and membership[0] == "ACTIVE"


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
    assert not await _is_member(other, member.user_id)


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
    assert await _roles(general, member.user_id) == ("ACTIVE", False, False)
    assert promoted.status_code == 200, promoted.text
    assert promoted.json()["is_admin"] is True


async def test_nobody_is_added_to_general_with_a_role_of_its_own(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    """Joining the organization puts a person in General with their
    organization role. Someone in the organization but somehow not in General
    still isn't added through the team, where an admin could pick a role."""
    owner, _, org_id, general, other = await _company(accounts)
    newcomer = await _in_org(accounts, org_id)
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


async def test_removing_an_org_admin_never_waits_on_generals_admins(
    api: httpx.AsyncClient,
    accounts: Accounts,
    organizations_on: None,
    no_schedules: None,
) -> None:
    """General's admins are the organization's, so the check that a team
    keeps an admin leaves it out: removing an admin from the organization goes
    through even when their row is General's only admin row."""
    owner, _, org_id, general, _ = await _company(accounts)
    admin = await _in_org(accounts, org_id, is_admin=True)
    await prisma.teammember.create(
        data={
            "teamId": general,
            "userId": admin.user_id,
            "status": "ACTIVE",
            "isAdmin": True,
        }
    )
    await _set_roles(general, owner.user_id, is_admin=False)

    removed = await api.delete(
        f"/api/orgs/{org_id}/members/{admin.user_id}", headers=_in(owner, org_id)
    )

    assert removed.status_code == 204, removed.text
