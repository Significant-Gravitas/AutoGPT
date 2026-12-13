"""The background start gate (`backend.api.org_rollout.background_start_allowed`)
against Postgres: real grants, organization switches, memberships and
invitations, read through the cached query requests use
(`backend.data.org_access.has_org_access`), and a schedule's firing
(`backend.executor.scheduler._execute_graph`) that asks it.

Switching an organization off stops what starts there next, never what is
running, and never removes a schedule: a firing it refuses waits for the next
tick, which asks again."""

import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from prometheus_client import REGISTRY

from backend.api import org_rollout
from backend.api.request_path.conftest import Account, Accounts
from backend.data import tenancy
from backend.data.db import prisma
from backend.data.org_access import forget_org_access
from backend.executor import scheduler
from backend.util import feature_flag

pytestmark = [pytest.mark.asyncio(loop_scope="session"), pytest.mark.real_org_access]

Firing = Callable[[Account, str, str | None], Awaitable[bool]]


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


class _Flag:
    """The rollout flag's answer for each account: off unless turned on, or
    unanswered, as when PostHog can't be reached."""

    def __init__(self) -> None:
        self.on: set[str] = set()
        self.answering = True

    async def evaluate(
        self, _flag_key: str, user_id: str, default: Any = None, **_: Any
    ) -> tuple[Any, bool]:
        if not self.answering:
            return default, False
        return user_id in self.on, True


@pytest.fixture
def flag(monkeypatch: pytest.MonkeyPatch) -> _Flag:
    for name in (
        "FORCE_FLAG_SHOW_ORG_SETTINGS",
        "NEXT_PUBLIC_FORCE_FLAG_SHOW_ORG_SETTINGS",
        "FORCE_ALL_FLAGS",
    ):
        monkeypatch.delenv(name, raising=False)
    answers = _Flag()
    monkeypatch.setattr(feature_flag, "_evaluate_flag_value", answers.evaluate)
    return answers


@pytest.fixture
def firing(monkeypatch: pytest.MonkeyPatch) -> Firing:
    """Fires a schedule of the account's in a scope, and says whether it
    started a run. What the firing asks besides the gate answers yes: the
    account still a member there, its plan current. Nothing is deleted."""
    db = MagicMock(
        has_live_resource_access=AsyncMock(return_value=True),
        increment_onboarding_runs=AsyncMock(),
    )
    started = AsyncMock(return_value=SimpleNamespace(id="run-1"))
    removed = AsyncMock()
    monkeypatch.setattr(scheduler, "get_database_manager_async_client", lambda: db)
    monkeypatch.setattr(scheduler.execution_utils, "add_graph_execution", started)
    monkeypatch.setattr(
        scheduler, "_paused_for_an_ended_plan", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(scheduler.schedule_skips, "note_run_started", AsyncMock())
    monkeypatch.setattr(
        scheduler.product_analytics, "track_schedule_fired", MagicMock()
    )
    monkeypatch.setattr(scheduler, "_handle_graph_not_available", removed)

    async def fire(account: Account, org_id: str, team_id: str | None) -> bool:
        started.reset_mock()
        args = scheduler.GraphExecutionJobArgs(
            schedule_id=f"schedule-{uuid.uuid4().hex[:8]}",
            user_id=account.user_id,
            graph_id="graph-1",
            graph_version=1,
            cron="0 9 * * *",
            input_data={},
            organization_id=org_id,
            team_id=team_id,
        )
        await scheduler._execute_graph(**args.model_dump())
        removed.assert_not_awaited()
        return started.await_count == 1

    return fire


async def _switch_on(org_id: str, by: Account) -> None:
    await prisma.organizationaccess.create(
        data={"organizationId": org_id, "grantedByUserId": by.user_id}
    )


async def _switch_off(org_id: str) -> None:
    await prisma.organizationaccess.delete_many(where={"organizationId": org_id})


async def _grant(account: Account, by: Account) -> None:
    await prisma.orgaccessgrant.create(
        data={"userId": account.user_id, "grantedByUserId": by.user_id}
    )


async def _invite(account: Account, org_id: str, by: Account) -> None:
    await prisma.orginvitation.create(
        data={
            "orgId": org_id,
            "email": f"{account.user_id}@example.com",
            "targetUserId": account.user_id,
            "expiresAt": datetime.now(timezone.utc) + timedelta(days=7),
            "invitedByUserId": by.user_id,
            "teamIds": [],
        }
    )


def _forget(*members: Account) -> None:
    """Drops the cached answers, as the admin routes do for an
    organization's members when it is switched."""
    for member in members:
        forget_org_access(member.user_id)


async def _member_of_a_team_org(accounts: Accounts) -> tuple[Account, str, str]:
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    return member, org_id, team_id


async def test_a_switched_off_org_starts_no_scheduled_run_until_switched_back_on(
    accounts: Accounts, flag: _Flag, firing: Firing
):
    """A member whose only way into organizations is the org itself. Its
    schedule fires while the org is on, starts no run once it is switched
    off, and fires again, the same schedule, once it is back on."""
    member, org_id, team_id = await _member_of_a_team_org(accounts)
    admin = await accounts.personal()
    await _switch_on(org_id, admin)
    _forget(member)
    fired = [await firing(member, org_id, team_id)]

    await _switch_off(org_id)
    _forget(member)
    fired.append(await firing(member, org_id, team_id))

    await _switch_on(org_id, admin)
    _forget(member)
    fired.append(await firing(member, org_id, team_id))

    assert fired == [True, False, True]


async def test_a_flag_on_member_starts_in_an_org_switched_off_or_never_on(
    accounts: Accounts, flag: _Flag
):
    """The flag lets a person use organizations whatever any org's switch
    says: in one switched off, and in one that never had a switch at all."""
    member, switched_off, switched_off_team = await _member_of_a_team_org(accounts)
    admin = await accounts.personal()
    await _switch_on(switched_off, admin)
    await _switch_off(switched_off)
    never_on, never_on_team = await accounts.team_org(admin)
    await accounts.join(member, never_on, never_on_team)
    flag.on.add(member.user_id)
    _forget(member)

    assert [
        await org_rollout.background_start_allowed(member.user_id, org, team)
        for org, team in ((switched_off, switched_off_team), (never_on, never_on_team))
    ] == [True, True]


async def test_a_flag_only_member_is_refused_once_the_flag_turns_off(
    accounts: Accounts, flag: _Flag
):
    member, org_id, team_id = await _member_of_a_team_org(accounts)
    flag.on.add(member.user_id)
    _forget(member)
    allowed = [
        await org_rollout.background_start_allowed(member.user_id, org_id, team_id)
    ]

    flag.on.discard(member.user_id)
    allowed.append(
        await org_rollout.background_start_allowed(member.user_id, org_id, team_id)
    )

    assert allowed == [True, False]


async def test_an_unanswered_flag_holds_a_firing_until_it_answers(
    accounts: Accounts, flag: _Flag, firing: Firing
):
    """PostHog can't answer for a person the flag alone lets in: their
    schedule starts no run, counted as the flag unanswered, and is neither
    removed nor anything stopped. Once the flag answers, the next tick fires
    it."""
    member, org_id, team_id = await _member_of_a_team_org(accounts)
    flag.on.add(member.user_id)
    flag.answering = False
    _forget(member)
    unanswered = _refused("schedule", "flag_unanswered")
    fired = [await firing(member, org_id, team_id)]
    counted = _refused("schedule", "flag_unanswered") - unanswered

    flag.answering = True
    fired.append(await firing(member, org_id, team_id))

    assert (fired, counted) == ([False, True], 1)


async def test_an_own_grant_starts_in_an_org_switched_off(
    accounts: Accounts, flag: _Flag, firing: Firing
):
    member, org_id, team_id = await _member_of_a_team_org(accounts)
    admin = await accounts.personal()
    await _grant(member, admin)
    await _switch_on(org_id, admin)
    await _switch_off(org_id)
    _forget(member)

    assert await firing(member, org_id, team_id)


async def test_access_through_another_org_starts_in_one_switched_off(
    accounts: Accounts, flag: _Flag
):
    """An org switched off still starts the work of a person who has
    organizations through another org that is on: as its member, or with an
    invitation from it they haven't answered yet."""
    admin = await accounts.personal()
    member, off_org, off_team = await _member_of_a_team_org(accounts)
    invitee = await accounts.personal()
    await accounts.join(invitee, off_org, off_team)
    on_org, on_team = await accounts.team_org(admin)
    await _switch_on(on_org, admin)
    await accounts.join(member, on_org, on_team)
    await _invite(invitee, on_org, admin)
    _forget(member, invitee)

    assert [
        await org_rollout.background_start_allowed(person.user_id, off_org, off_team)
        for person in (member, invitee)
    ] == [True, True]


async def test_a_personal_owner_without_organizations_starts_at_home_only(
    accounts: Accounts, flag: _Flag, monkeypatch: pytest.MonkeyPatch
):
    """No grant, no org, the flag off. The account's own personal org starts
    at home and in its default team, with no rollout read and none of the
    scope's locks taken; another team in it is refused, as a request there
    is."""
    me = await accounts.personal()
    other_team = await accounts.team(me.org_id, me)
    rollout_reads = AsyncMock(wraps=org_rollout.org_collaboration_enabled)
    locks = MagicMock(side_effect=AssertionError("the gate takes no lock"))
    monkeypatch.setattr(org_rollout, "org_collaboration_enabled", rollout_reads)
    monkeypatch.setattr(tenancy, "_lock_live_scope", locks)
    monkeypatch.setattr(tenancy, "_lock_advisory_scope", locks)
    _forget(me)

    at_home = [
        await org_rollout.background_start_allowed(me.user_id, me.org_id, team)
        for team in (None, me.team_id)
    ]
    home_reads = rollout_reads.await_count
    elsewhere = await org_rollout.background_start_allowed(
        me.user_id, me.org_id, other_team
    )

    assert (at_home, home_reads, elsewhere) == ([True, True], 0, False)
    locks.assert_not_called()


def _refused(start: str, reason: str) -> float:
    return (
        REGISTRY.get_sample_value(
            "autogpt_background_starts_refused_total",
            {"start": start, "reason": reason},
        )
        or 0.0
    )
