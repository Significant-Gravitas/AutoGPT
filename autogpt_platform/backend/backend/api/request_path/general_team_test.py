"""A company's default team is General, through the real app and database
(`orgs/general_team.py`): what a new company and a converted personal
organization call it, the migration that brings existing companies' teams in
line, and the guards and writes that keep everyone in it with their
organization role. A personal organization's default team keeps its name."""

import asyncio
import logging
import re
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
from typing import TypeVar
from unittest.mock import AsyncMock

import httpx
import pytest
from prisma import Prisma
from prisma.enums import OrgMemberStatus
from prisma.models import Team
from prisma.types import TeamMemberUpdateInput
from pytest_mock import MockerFixture

from backend.api.features.orgs import db as org_db
from backend.api.features.orgs import (
    general_team,
    invitation_routes,
    member_removal,
    team_db,
)
from backend.api.features.orgs.team_model import TeamResponse
from backend.api.request_path.conftest import (
    LOCK_WAIT,
    Account,
    Accounts,
    held_shared,
    waiting_on,
)
from backend.data import tenancy
from backend.data.db import prisma
from backend.util.exceptions import ConflictError
from backend.util.testing import cancel_left_running, moved_migration_sql

pytestmark = pytest.mark.asyncio(loop_scope="session")

# The migration that brings existing companies' teams in line.
MIGRATION = moved_migration_sql(
    "20261214130000_general_team_name", "20261222120201_general_team"
)

# Names that are General's, compared as `general_team.is_reserved_name` does:
# another case, spaces around it, full-width letters, an invisible formatting
# character inside, a no-break space and a paragraph separator around it, a
# default-ignorable combining grapheme joiner inside, a Hangul filler in
# front, which NFKC turns into another default-ignorable one, a control
# character inside, and the delete character and a C1 control around it.
GENERAL_VARIANTS = [
    "General",
    "general",
    " General ",
    "".join(chr(ord(letter) + 0xFEE0) for letter in "GENERAL"),
    f"Gen{chr(0x200B)}eral",
    f"{chr(0xA0)}General{chr(0x2029)}",
    f"Gen{chr(0x034F)}eral",
    f"{chr(0x3164)}General",
    f"Gen{chr(0x01)}eral",
    f"{chr(0x7F)}General{chr(0x9F)}",
]

# A migration test's transaction, and the lock order test's wait for a lock:
# far past any stall of a slow runner.
MIGRATION_TEST_TIMEOUT = timedelta(seconds=60)
# How the migration bounds its own wait for a lock.
MIGRATION_LOCK_WAIT = "set_config('lock_timeout', '10s', true)"

Found = TypeVar("Found")


class _RolledBack(Exception):
    """Ends the transaction a migration test opens only to look inside it."""


async def _after_the_migration(
    read: Callable[[Prisma], Awaitable[Found]], *, wait_for_locks: bool = False
) -> Found:
    """What *read* finds once the migration has run. It runs in a transaction
    that is then rolled back, since it reaches every organization in the
    database, which the run's other tests share, one at a time. With
    *wait_for_locks* it waits for a lock as long as the transaction lasts, not
    its own 10 s, which a slow runner could use up in a test holding one."""
    sql = MIGRATION
    if wait_for_locks:
        assert sql.count(MIGRATION_LOCK_WAIT) == 1
        longer = MIGRATION_LOCK_WAIT.replace(
            "'10s'", f"'{MIGRATION_TEST_TIMEOUT.total_seconds():g}s'"
        )
        sql = sql.replace(MIGRATION_LOCK_WAIT, longer)
    found: list[Found] = []
    with pytest.raises(_RolledBack):
        async with prisma.tx(timeout=MIGRATION_TEST_TIMEOUT) as tx:
            await tx.execute_raw(sql)
            found.append(await read(tx))
            raise _RolledBack
    return found[0]


async def _lock_wait(tx: Prisma) -> str:
    """The transaction's wait for a lock, in milliseconds."""
    rows = await tx.query_raw(
        "SELECT setting FROM pg_settings WHERE name = 'lock_timeout'"
    )
    return rows[0]["setting"]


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


async def _archived_default_team(org_id: str) -> str:
    """A default team of *org_id* that was archived, as an old one would be."""
    team = await prisma.team.create(
        data={
            "name": "Everyone before",
            "orgId": org_id,
            "isDefault": True,
            "archivedAt": datetime.now(timezone.utc),
        }
    )
    return team.id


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


@pytest.mark.parametrize(
    "other_team, default_team",
    [
        *((name, "Default") for name in GENERAL_VARIANTS),
        ("Generals", "General"),
        ("Gen eral", "General"),
    ],
)
async def test_converting_keeps_default_beside_a_team_called_general(
    accounts: Accounts, other_team: str, default_team: str
) -> None:
    """Another team is called General, compared as `is_reserved_name`
    compares: the conversion goes through and the default team keeps its
    name, so no two teams' names differ only so. Beside a team with another
    name, it becomes General. Either way, everyone is in it with their
    organization role."""
    owner = await accounts.personal()
    billing = await _in_org(accounts, owner.org_id, is_billing_manager=True)
    await _set_roles(owner.team_id, owner.user_id, is_admin=False)
    await prisma.team.create(data={"name": other_team, "orgId": owner.org_id})

    await accounts.convert(owner)

    assert await _name(owner.team_id) == default_team
    assert await _roles(owner.team_id, owner.user_id) == ("ACTIVE", True, False)
    assert await _roles(owner.team_id, billing.user_id) == ("ACTIVE", False, True)


async def test_the_migration_renames_only_default_teams_still_called_default(
    accounts: Accounts,
) -> None:
    """A company still on "Default" gets General. One an admin renamed keeps
    its name, and so does one whose company has another team called General,
    in any case or spacing. A personal organization keeps "Default"."""
    owner = await accounts.personal()
    _, untouched = await accounts.team_org(owner)
    _, renamed = await accounts.team_org(owner)
    await _rename(untouched, "Default")
    await _rename(renamed, "Everyone at Acme")
    clashes = []
    for taken in GENERAL_VARIANTS:
        clash_org, clash = await accounts.team_org(await accounts.personal())
        await _rename(clash, "Default")
        await prisma.team.create(data={"name": taken, "orgId": clash_org})
        clashes.append(clash)

    async def names(tx: Prisma) -> list[str]:
        teams = (untouched, renamed, *clashes, owner.team_id)
        return [await _name(team, tx) for team in teams]

    assert await _after_the_migration(names) == [
        "General",
        "Everyone at Acme",
        *["Default"] * len(GENERAL_VARIANTS),
        "Default",
    ]


async def test_the_migration_leaves_a_deleted_company_alone(
    accounts: Accounts,
) -> None:
    """A deleted company's default team keeps "Default"."""
    org_id, default = await accounts.team_org(await accounts.personal())
    await _rename(default, "Default")
    await prisma.organization.update(
        where={"id": org_id}, data={"deletedAt": datetime.now(timezone.utc)}
    )

    assert await _after_the_migration(lambda tx: _name(default, tx)) == "Default"


async def test_the_migration_compares_names_with_general_teams_values() -> None:
    """The migration spells out the pattern and the spaces `general_team`
    compares names with, so the two compare alike."""
    sql = MIGRATION
    pattern = re.search(r"name_invisible_characters CONSTANT text :=(.*?);", sql, re.S)
    spaces = re.search(r"name_spaces CONSTANT text :=(.*?);", sql, re.S)
    assert pattern is not None and spaces is not None

    pattern_value = "".join(re.findall(r"'([^']*)'", pattern.group(1)))
    spaces_value = "".join(
        chr(int(code, 16)) for code in re.findall(r"\\x([0-9A-F]{2})", spaces.group(1))
    ) + "".join(chr(int(code)) for code in re.findall(r"chr\((\d+)\)", spaces.group(1)))

    assert pattern_value == general_team.INVISIBLE_CHARACTERS
    assert spaces_value == general_team.SPACES


async def test_the_migration_waits_at_most_10s_for_a_lock(accounts: Accounts) -> None:
    """Past 10 s waiting for a lock the migration fails rather than hold the
    app up. Only the lock order test runs it with a longer wait. (*accounts*
    connects the database.)"""
    assert await _after_the_migration(_lock_wait) == "10000"


async def test_the_migration_takes_its_locks_in_the_order_the_app_does(
    accounts: Accounts,
) -> None:
    """Waiting for a company's org lock, held as by a live check past its
    org-user lock, the migration already holds the org-user lock of everyone
    whose General membership it changes. It takes them all before any org's,
    as the app's membership changes do, so such a check never waits on it in
    turn. The migration waits for the lock as long as its transaction lasts
    here, so a slow runner can't time it out mid-test."""
    owner, member, org_id, general, _ = await _company(accounts)
    await _set_roles(general, owner.user_id, is_admin=False)
    await _set_roles(general, member.user_id, is_admin=True)
    org_lock = f"tenancy:org:{org_id}"
    people = {f"tenancy:org-user:{org_id}:{p.user_id}" for p in (owner, member)}

    async def roles(tx: Prisma) -> tuple[list[tuple[str, bool, bool] | None], str]:
        found = [await _roles(general, p.user_id, tx) for p in (owner, member)]
        return found, await _lock_wait(tx)

    async with held_shared(org_lock) as commit:
        migration = asyncio.create_task(
            _after_the_migration(roles, wait_for_locks=True)
        )
        try:
            waited_on = await waiting_on([org_lock])
            held = await _held_exclusively(sorted(people))
        finally:
            await commit()
            after, lock_wait = await migration

    assert waited_on == org_lock
    assert held == people
    assert after == [("ACTIVE", True, False), ("ACTIVE", False, False)]
    assert lock_wait == str(MIGRATION_TEST_TIMEOUT // timedelta(milliseconds=1))


async def _held_exclusively(keys: list[str]) -> set[str]:
    """Which of *keys* some session holds the exclusive side of, from
    `pg_locks`."""
    values = ", ".join(f"(${n}::text)" for n in range(1, len(keys) + 1))
    rows = await prisma.query_raw(
        f"""
        SELECT k.key
        FROM (VALUES {values}) AS k(key)
        JOIN pg_locks l
          ON l.locktype = 'advisory'
         AND l.granted
         AND l.mode = 'ExclusiveLock'
         AND l.objsubid = 1
         AND l.classid::bigint
             = (hashtextextended(k.key, 0) >> 32) & 4294967295
         AND l.objid::bigint = hashtextextended(k.key, 0) & 4294967295
        """,
        *keys,
    )
    return {row["key"] for row in rows}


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


@pytest.mark.parametrize("new_name", ["Everyone", "Default"])
async def test_general_keeps_its_name(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None, new_name: str
) -> None:
    """General's name can't be changed. Saving its settings sends its name
    back unchanged, which is fine."""
    owner, _, org_id, general, _ = await _company(accounts)
    team = f"/api/orgs/{org_id}/workspaces/{general}"
    headers = _in(owner, org_id)

    renamed = await api.patch(team, json={"name": new_name}, headers=headers)
    described = await api.patch(
        team,
        json={"name": "General", "description": "Everyone at Northwind"},
        headers=headers,
    )

    assert renamed.status_code == 400
    assert renamed.json()["detail"] == general_team.rename_refusal("General", False)
    assert described.status_code == 200, described.text
    assert described.json()["description"] == "Everyone at Northwind"
    assert await _name(general) == "General"


@pytest.mark.parametrize("spelling", GENERAL_VARIANTS)
async def test_any_spelling_of_general_names_the_default_team_general(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None, spelling: str
) -> None:
    """A default team left on "Default" renamed General in another case or
    spacing, or with invisible or full-width characters, is called General,
    spelled so, and given such a spelling again it stays General."""
    owner, _, org_id, default, _ = await _company(accounts)
    await _rename(default, "Default")
    team = f"/api/orgs/{org_id}/workspaces/{default}"
    headers = _in(owner, org_id)

    renamed = await api.patch(team, json={"name": spelling}, headers=headers)
    respelled = await api.patch(team, json={"name": spelling}, headers=headers)

    for saved in (renamed, respelled):
        assert saved.status_code == 200, saved.text
        assert saved.json()["name"] == "General"
    assert await _name(default) == "General"


@pytest.mark.parametrize("name", GENERAL_VARIANTS)
async def test_no_other_team_takes_the_name_general(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None, name: str
) -> None:
    """Creating a team called General, or renaming another team so, is
    refused, compared as `is_reserved_name` compares."""
    owner, _, org_id, _, other = await _company(accounts)
    other_name = await _name(other)
    teams = f"/api/orgs/{org_id}/workspaces"
    headers = _in(owner, org_id)

    created = await api.post(teams, json={"name": name}, headers=headers)
    renamed = await api.patch(f"{teams}/{other}", json={"name": name}, headers=headers)

    for refused in (created, renamed):
        assert refused.status_code == 400
        assert refused.json()["detail"] == general_team.RESERVED_NAME_REFUSAL
    assert await _name(other) == other_name


async def test_a_default_team_left_on_default_takes_general_once_no_other_team_has_it(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    """A company whose default team kept "Default" beside a team called
    general: renaming it to anything but General is refused, and to General
    too while that team has the name. Once that team is renamed, it takes
    General."""
    owner, _, org_id, default, _ = await _company(accounts)
    await _rename(default, "Default")
    clash = await prisma.team.create(data={"name": "general", "orgId": org_id})
    teams = f"/api/orgs/{org_id}/workspaces"
    headers = _in(owner, org_id)

    elsewhere = await api.patch(
        f"{teams}/{default}", json={"name": "Everyone"}, headers=headers
    )
    blocked = await api.patch(
        f"{teams}/{default}", json={"name": "General"}, headers=headers
    )
    moved = await api.patch(
        f"{teams}/{clash.id}", json={"name": "Ops crew"}, headers=headers
    )
    fixed = await api.patch(
        f"{teams}/{default}", json={"name": "General"}, headers=headers
    )

    assert elsewhere.status_code == 400
    assert elsewhere.json()["detail"] == general_team.rename_refusal("Default", False)
    assert blocked.status_code == 400
    assert blocked.json()["detail"] == general_team.general_taken_refusal("general")
    assert moved.status_code == 200, moved.text
    assert fixed.status_code == 200, fixed.text
    assert await _name(default) == "General"


@pytest.mark.parametrize(
    "other_name, reads",
    [
        ("".join(chr(ord(letter) + 0xFEE0) for letter in "GENERAL"), "GENERAL"),
        (f"Gen{chr(0x200B)}eral", "General"),
        (f"{chr(0xA0)}general{chr(0x2029)}", "general"),
    ],
)
async def test_the_refusal_names_the_team_that_has_general_as_it_reads(
    api: httpx.AsyncClient,
    accounts: Accounts,
    organizations_on: None,
    other_name: str,
    reads: str,
) -> None:
    """The team that already has General is named as it reads: without the
    invisible characters, the full-width letters or the spaces around its
    stored name."""
    owner, _, org_id, default, _ = await _company(accounts)
    await _rename(default, "Default")
    await prisma.team.create(data={"name": other_name, "orgId": org_id})

    blocked = await api.patch(
        f"/api/orgs/{org_id}/workspaces/{default}",
        json={"name": "General"},
        headers=_in(owner, org_id),
    )

    assert blocked.status_code == 400
    assert blocked.json()["detail"] == (
        f'Another team is already called "{reads}". Rename that team first, '
        "and then this one can be called General."
    )


@pytest.mark.parametrize("by_a_manager", [True, False])
async def test_a_rename_to_general_waits_for_one_that_frees_the_name(
    accounts: Accounts,
    mocker: MockerFixture,
    monkeypatch: pytest.MonkeyPatch,
    by_a_manager: bool,
) -> None:
    """Every rename holds its organization's lock from before it reads the
    other teams' names, a manager's (`_lock_team_manager`) and one made with
    no manager alike, so renames in an organization check names one at a
    time. A rename to General that comes while another team is leaving the
    name waits for it, then reads its new name. A change waits 5 s at most
    for its locks (`tenancy.CHANGE_LOCK_TIMEOUT`), which a slow runner could
    use up mid-test, so the rename waits here as long as the test needs."""
    monkeypatch.setattr(tenancy, "CHANGE_LOCK_TIMEOUT", timedelta(seconds=30))
    owner, member, org_id, default, _ = await _company(accounts)
    await prisma.orgmember.update(
        where={"orgId_userId": {"orgId": org_id, "userId": member.user_id}},
        data={"isAdmin": True},
    )
    await _rename(default, "Default")
    clash = await prisma.team.create(data={"name": "general", "orgId": org_id})
    org_lock = f"tenancy:org:{org_id}"
    written, release = asyncio.Event(), asyncio.Event()
    respond = team_db._team_response_after_write

    async def respond_once_released(
        client: Prisma, team: Team, user_id: str | None
    ) -> TeamResponse:
        if team.id == clash.id:
            written.set()
            await release.wait()
        return await respond(client, team, user_id)

    mocker.patch.object(team_db, "_team_response_after_write", respond_once_released)

    async def rename(team_id: str, name: str, actor: Account) -> TeamResponse:
        if by_a_manager:
            return await team_db.update_team(
                team_id, {"name": name}, org_id=org_id, actor_user_id=actor.user_id
            )
        return await team_db.update_team(team_id, {"name": name})

    freeing = asyncio.create_task(rename(clash.id, "Ops crew", owner))
    taking: asyncio.Task[TeamResponse] | None = None
    try:
        async with asyncio.timeout(LOCK_WAIT):
            await written.wait()
        taking = asyncio.create_task(rename(default, "General", member))
        waited_on = await waiting_on([org_lock])
        release.set()
        async with asyncio.timeout(LOCK_WAIT):
            await freeing
            taken = await taking
    finally:
        # Neither rename outlives a test that fails part way.
        release.set()
        await cancel_left_running(*(task for task in (freeing, taking) if task))

    assert waited_on == org_lock
    assert taken.name == "General"
    assert [await _name(default), await _name(clash.id)] == ["General", "Ops crew"]


@pytest.mark.parametrize("how", ["renamed", "made"])
async def test_another_teams_name_is_refused(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None, how: str
) -> None:
    """Team names are unique in an organization: taking another team's name
    is a 400 that names it, with a code of its own, not an error."""
    owner, _, org_id, _, other = await _company(accounts)
    await prisma.team.create(data={"name": "Ops", "orgId": org_id})
    before = await prisma.team.count(where={"orgId": org_id})

    refused = await api.request(
        "PATCH" if how == "renamed" else "POST",
        f"/api/orgs/{org_id}/workspaces" + (f"/{other}" if how == "renamed" else ""),
        json={"name": "Ops"},
        headers=_in(owner, org_id),
    )

    assert refused.status_code == 400, refused.text
    assert refused.json()["detail"] == (
        "Another team in this organization is already called Ops."
    )
    assert refused.json()["code"] == "team_name_taken"
    assert await prisma.team.count(where={"orgId": org_id}) == before


async def test_of_two_teams_made_at_once_with_one_name_the_second_is_refused(
    api: httpx.AsyncClient, accounts: Accounts, organizations_on: None
) -> None:
    owner, _, org_id, _, _ = await _company(accounts)

    answers = await asyncio.gather(
        *(
            api.post(
                f"/api/orgs/{org_id}/workspaces",
                json={"name": "Ops"},
                headers=_in(owner, org_id),
            )
            for _ in range(2)
        )
    )

    assert sorted(answer.status_code for answer in answers) == [200, 400]
    assert [answer.json().get("code") for answer in answers if answer.is_error] == [
        "team_name_taken"
    ]
    assert await prisma.team.count(where={"orgId": org_id, "name": "Ops"}) == 1


async def test_past_the_most_teams_there_is_no_code_for_a_taken_name(
    api: httpx.AsyncClient,
    accounts: Accounts,
    organizations_on: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    owner, _, org_id, _, _ = await _company(accounts)
    monkeypatch.setattr(team_db, "MAX_TEAMS_PER_ORG", 1)

    refused = await api.post(
        f"/api/orgs/{org_id}/workspaces",
        json={"name": "Ops"},
        headers=_in(owner, org_id),
    )

    assert refused.status_code == 400, refused.text
    assert "at most 1" in refused.json()["detail"]
    assert refused.json().get("code") is None


async def test_a_personal_orgs_one_team_says_neither_its_name_nor_to_leave(
    api: httpx.AsyncClient,
    accounts: Accounts,
    organizations_on: None,
    no_schedules: None,
) -> None:
    """A personal organization's one team can't be renamed or left, nor have
    someone added to it, removed from it or given a role there on its own,
    and the refusals name neither its hidden name nor leaving the
    organization."""
    me = await accounts.personal()
    guest = await _in_org(accounts, me.org_id)
    await prisma.teammember.create(
        data={"teamId": me.team_id, "userId": guest.user_id, "status": "ACTIVE"}
    )
    newcomer = await _in_org(accounts, me.org_id)
    team = f"/api/orgs/{me.org_id}/workspaces/{me.team_id}"
    headers = _in(me, me.org_id)

    renamed = await api.patch(team, json={"name": "General"}, headers=headers)
    left = await api.post(f"{team}/leave", headers=headers)
    removed = await api.delete(f"{team}/members/{guest.user_id}", headers=headers)
    added = await api.post(
        f"{team}/members", json={"user_id": newcomer.user_id}, headers=headers
    )
    promoted = await api.patch(
        f"{team}/members/{guest.user_id}", json={"is_admin": True}, headers=headers
    )

    assert (renamed.status_code, renamed.json()["detail"]) == (
        400,
        "This team's name can't be changed.",
    )
    assert (left.status_code, left.json()["detail"]) == (
        400,
        "You can't leave this team.",
    )
    assert (removed.status_code, removed.json()["detail"]) == (
        400,
        "Everyone in the organization is in this team. To remove this person, "
        "remove them from the organization.",
    )
    assert (added.status_code, added.json()["detail"]) == (
        400,
        "Everyone in the organization is in this team already, with their "
        "organization role.",
    )
    assert (promoted.status_code, promoted.json()["detail"]) == (
        400,
        "This team's roles follow the organization's. Change the person's "
        "organization role instead.",
    )
    assert await _name(me.team_id) == "Default"
    assert await _is_member(me.team_id, guest.user_id)
    assert await _roles(me.team_id, guest.user_id) == ("ACTIVE", False, False)
    assert not await _is_member(me.team_id, newcomer.user_id)


# --- The roles --------------------------------------------------------------


async def test_the_migration_gives_everyone_in_general_their_organization_role(
    accounts: Accounts,
) -> None:
    """Roles in General that differ from the organization's become the
    organization's: its owner and admins are General's admins, and its
    billing managers its billing managers. An archived default team's roles,
    and a personal organization's, are left alone."""
    owner, member, org_id, general, _ = await _company(accounts)
    admin = await _in_org(accounts, org_id, is_admin=True)
    billing = await _in_org(accounts, org_id, is_billing_manager=True)
    for person in (admin, billing):
        await prisma.teammember.create(
            data={"teamId": general, "userId": person.user_id, "status": "ACTIVE"}
        )
    await _set_roles(general, owner.user_id, is_admin=False)
    await _set_roles(general, member.user_id, is_admin=True, is_billing_manager=True)
    archived = await _archived_default_team(org_id)
    await prisma.teammember.create(
        data={"teamId": archived, "userId": admin.user_id, "status": "ACTIVE"}
    )
    host = await accounts.personal()
    await _set_roles(host.team_id, host.user_id, is_admin=False)

    async def roles(tx: Prisma) -> list[tuple[str, bool, bool] | None]:
        people = (owner, member, admin, billing)
        return [await _roles(general, person.user_id, tx) for person in people] + [
            await _roles(archived, admin.user_id, tx),
            await _roles(host.team_id, host.user_id, tx),
        ]

    assert await _after_the_migration(roles) == [
        ("ACTIVE", True, False),
        ("ACTIVE", False, False),
        ("ACTIVE", True, False),
        ("ACTIVE", False, True),
        ("ACTIVE", False, False),
        ("ACTIVE", False, False),
    ]


async def test_the_migration_puts_back_anyone_missing_from_general(
    accounts: Accounts,
) -> None:
    """Someone active in a company but missing from General is put back with
    their role, a billing manager included, and in no archived default team.
    Someone whose removal from the company has started isn't, nor is a
    personal organization's member."""
    _, _, org_id, general, _ = await _company(accounts)
    archived = await _archived_default_team(org_id)
    billing = await _in_org(accounts, org_id, is_billing_manager=True)
    leaving = await _in_org(accounts, org_id, status=OrgMemberStatus.SUSPENDED)
    host = await accounts.personal()
    guest = await _in_org(accounts, host.org_id)

    async def roles(tx: Prisma) -> list[tuple[str, bool, bool] | None]:
        return [
            await _roles(general, billing.user_id, tx),
            await _roles(archived, billing.user_id, tx),
            await _roles(general, leaving.user_id, tx),
            await _roles(host.team_id, guest.user_id, tx),
        ]

    assert await _after_the_migration(roles) == [
        ("ACTIVE", False, True),
        None,
        None,
        None,
    ]


async def test_the_migration_leaves_the_team_role_of_anyone_not_active(
    accounts: Accounts,
) -> None:
    """An organization admin who is suspended, or whose removal didn't
    finish, keeps the role they hold in General: only the roles of people
    active in the company follow the organization's."""
    _, _, org_id, general, _ = await _company(accounts)
    people = [await _in_org(accounts, org_id, is_admin=True) for _ in range(2)]
    for person, status in zip(
        people, (OrgMemberStatus.SUSPENDED, OrgMemberStatus.REMOVED)
    ):
        await prisma.teammember.create(
            data={"teamId": general, "userId": person.user_id, "status": "ACTIVE"}
        )
        await prisma.orgmember.update_many(
            where={"orgId": org_id, "userId": person.user_id},
            data={"status": status},
        )

    async def roles(tx: Prisma) -> list[tuple[str, bool, bool] | None]:
        return [await _roles(general, person.user_id, tx) for person in people]

    assert await _after_the_migration(roles) == [
        ("ACTIVE", False, False),
        ("ACTIVE", False, False),
    ]


async def test_converting_puts_everyone_in_general_with_their_organization_role(
    accounts: Accounts,
) -> None:
    """A personal organization can hold members from before the rule, with
    roles in its default team that differ from the organization's, or not in
    it at all. Converting it to a company puts everyone active in it in
    General with their organization role. Someone whose removal from it has
    started isn't put in."""
    owner = await accounts.personal()
    admin = await _in_org(accounts, owner.org_id, is_admin=True)
    billing = await _in_org(accounts, owner.org_id, is_billing_manager=True)
    member = await _in_org(accounts, owner.org_id)
    leaving = await _in_org(accounts, owner.org_id, status=OrgMemberStatus.SUSPENDED)
    await prisma.teammember.create(
        data={"teamId": owner.team_id, "userId": admin.user_id, "status": "ACTIVE"}
    )
    await prisma.teammember.create(
        data={
            "teamId": owner.team_id,
            "userId": member.user_id,
            "status": "ACTIVE",
            "isAdmin": True,
            "isBillingManager": True,
        }
    )
    await _set_roles(owner.team_id, owner.user_id, is_admin=False)

    await accounts.convert(owner)

    people = (owner, admin, billing, member, leaving)
    assert await _name(owner.team_id) == "General"
    assert [await _roles(owner.team_id, person.user_id) for person in people] == [
        ("ACTIVE", True, False),
        ("ACTIVE", True, False),
        ("ACTIVE", False, True),
        ("ACTIVE", False, False),
        None,
    ]


async def test_converting_writes_everyones_general_membership_in_two_statements(
    accounts: Accounts, mocker: MockerFixture
) -> None:
    """However many members a converted organization has, putting them in
    General and giving them their roles there takes one statement each."""
    owner = await accounts.personal()
    members = [await _in_org(accounts, owner.org_id) for _ in range(3)]
    added = mocker.spy(general_team, "add_to_default_teams")
    mirrored = mocker.spy(general_team, "mirror_org_roles")

    await accounts.convert(owner)

    everyone = sorted([owner.user_id, *(member.user_id for member in members)])
    assert [call.args[2] for call in added.call_args_list] == [everyone]
    assert [call.args[2] for call in mirrored.call_args_list] == [everyone]
    assert [await _roles(owner.team_id, member.user_id) for member in members] == [
        ("ACTIVE", False, False)
    ] * 3


async def test_converting_takes_everyones_locks_before_it_writes_the_organization(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Waiting for a member's org-user lock, held as by a live check, the
    conversion hasn't written the organization yet. It takes every member's
    lock, then the org's and its default team's, before it writes anything,
    in the order the app's membership changes take them, so a check or a
    membership change never waits on it in turn. A change waits 5 s at most
    for its locks (`tenancy.CHANGE_LOCK_TIMEOUT`), which a slow runner could
    use up mid-test, so the conversion waits here as long as the test needs."""
    monkeypatch.setattr(tenancy, "CHANGE_LOCK_TIMEOUT", timedelta(seconds=30))
    owner = await accounts.personal()
    guest = await _in_org(accounts, owner.org_id)
    guest_lock = f"tenancy:org-user:{owner.org_id}:{guest.user_id}"

    async with held_shared(guest_lock) as commit:
        converting = asyncio.create_task(accounts.convert(owner))
        try:
            waited_on = await waiting_on([guest_lock])
            unwritten = await _organization_unlocked(owner.org_id)
        finally:
            await commit()
            await converting

    assert waited_on == guest_lock
    assert unwritten
    assert await _roles(owner.team_id, guest.user_id) == ("ACTIVE", False, False)


async def _organization_unlocked(org_id: str) -> bool:
    """Whether no transaction holds a lock on the organization's row that a
    write to it would wait for: `SKIP LOCKED` passes over a locked row."""
    async with prisma.tx() as tx:
        rows = await tx.query_raw(
            'SELECT 1 FROM "Organization" WHERE "id" = $1 FOR UPDATE SKIP LOCKED',
            org_id,
        )
    return len(rows) == 1


async def test_someone_joining_as_a_conversion_starts_makes_it_try_again(
    accounts: Accounts, mocker: MockerFixture
) -> None:
    """Someone who joins between the conversion's read of the members and its
    locks would have their lock taken after the org's, so the conversion stops
    there, having written nothing, to be tried again."""
    owner = await accounts.personal()
    late = await accounts.personal()
    read = org_db._active_member_ids
    reads = 0

    async def read_then_join(client: Prisma, org_id: str) -> list[str]:
        nonlocal reads
        found = await read(client, org_id)
        reads += 1
        if reads == 1:
            await prisma.orgmember.create(
                data={"orgId": org_id, "userId": late.user_id, "status": "ACTIVE"}
            )
        return found

    mocker.patch.object(org_db, "_active_member_ids", read_then_join)

    with pytest.raises(ConflictError):
        await accounts.convert(owner)

    org = await prisma.organization.find_unique_or_raise(where={"id": owner.org_id})
    assert org.isPersonal
    assert await _name(owner.team_id) == "Default"
    assert await _roles(owner.team_id, late.user_id) is None


@pytest.mark.parametrize(
    "role, held",
    [
        ({"isAdmin": True}, ("ACTIVE", True, False)),
        ({"isBillingManager": True}, ("ACTIVE", False, True)),
        ({}, ("ACTIVE", False, False)),
    ],
    ids=["admin", "billing", "member"],
)
async def test_accepting_an_invitation_puts_them_in_general_with_their_organization_role(
    accounts: Accounts, role: dict[str, bool], held: tuple[str, bool, bool]
) -> None:
    """Joining through an invitation puts the newcomer in General with the
    organization role it gives them, and in each team it names with that
    role too."""
    owner, _, org_id, general, other = await _company(accounts)
    newcomer = await accounts.personal()
    # An invitation that makes someone an admin or a billing manager is
    # accepted only by an account that has verified its address.
    await accounts.prove_email(newcomer)
    created = await prisma.orginvitation.create(
        data={
            "orgId": org_id,
            "email": f"{newcomer.user_id}@example.com",
            "invitedByUserId": owner.user_id,
            "expiresAt": datetime.now(timezone.utc) + timedelta(days=1),
            "teamIds": [other],
            **role,
        }
    )
    invitation = await prisma.orginvitation.find_unique_or_raise(
        where={"id": created.id}, include={"Org": True}
    )

    await invitation_routes.join_from_invitation(invitation, newcomer.user_id)

    assert await _roles(general, newcomer.user_id) == held
    assert await _roles(other, newcomer.user_id) == held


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
    someone to the organization, reaches both, and no archived one."""
    owner, member, org_id, general, _ = await _company(accounts)
    second = await prisma.team.create(
        data={"name": "Everyone", "orgId": org_id, "isDefault": True}
    )
    archived = await _archived_default_team(org_id)
    for team in (second.id, archived):
        await prisma.teammember.create(
            data={"teamId": team, "userId": member.user_id, "status": "ACTIVE"}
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
    assert await _roles(archived, member.user_id) == ("ACTIVE", False, False)
    assert await _roles(archived, newcomer.user_id) is None


async def test_mirroring_a_role_counts_the_memberships_and_warns_of_none(
    accounts: Accounts, caplog: pytest.LogCaptureFixture
) -> None:
    """Everyone in a company is in General, so a role with no live default team
    membership to land in is logged. A personal organization's members from
    before that rule may have none, which isn't."""
    _, member, org_id, _, _ = await _company(accounts)
    outside = await _in_org(accounts, org_id)
    personal = await accounts.personal()
    guest = await _in_org(accounts, personal.org_id)

    with caplog.at_level(logging.WARNING, logger=general_team.logger.name):
        found = await general_team.mirror_org_roles(prisma, org_id, [member.user_id])
        both = await general_team.mirror_org_roles(
            prisma, org_id, [member.user_id, outside.user_id]
        )
        unlogged = await general_team.mirror_org_roles(
            prisma, personal.org_id, [guest.user_id]
        )

    assert (found, both, unlogged) == (1, 1, 0)
    assert [
        record.getMessage()
        for record in caplog.records
        if record.name == general_team.logger.name
    ] == [
        f"Organization {org_id} has no live default team membership of user "
        f"{outside.user_id} to give their organization role"
    ]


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


@pytest.mark.parametrize("removal", ["remove", "leave"])
async def test_a_refusal_on_general_comes_before_the_removal_starts(
    api: httpx.AsyncClient,
    accounts: Accounts,
    organizations_on: None,
    no_schedules: None,
    mocker: MockerFixture,
    removal: str,
) -> None:
    """Removing someone from General, or leaving it, is refused by the step
    that starts a removal, before it suspends the membership: nothing is
    finished, given back, or asked for again while the organization is busy
    (`member_removal`)."""
    owner, member, org_id, general, _ = await _company(accounts)
    finish = mocker.patch.object(
        member_removal.team_db, "finalize_team_member_removal", AsyncMock()
    )
    give_back = mocker.patch.object(
        member_removal.team_db, "restore_team_member", AsyncMock()
    )
    team = f"/api/orgs/{org_id}/workspaces/{general}"

    if removal == "remove":
        refused = await api.delete(
            f"{team}/members/{member.user_id}", headers=_in(owner, org_id)
        )
    else:
        refused = await api.post(f"{team}/leave", headers=_in(member, org_id))

    assert refused.status_code == 400
    assert (finish.await_count, give_back.await_count) == (0, 0)
    assert await _roles(general, member.user_id) == ("ACTIVE", False, False)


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
