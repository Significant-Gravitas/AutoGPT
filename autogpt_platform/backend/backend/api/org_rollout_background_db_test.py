"""The background start gate (`backend.api.org_rollout.background_start_allowed`)
against Postgres: real grants, organization switches, memberships and
invitations, read through the cached query requests use
(`backend.data.org_access.has_org_access`), and the starts that ask it: a
workflow schedule's firing (`backend.executor.scheduler._execute_graph`), an
Otto turn a schedule starts (`_execute_copilot_turn`), and a background
subtask's follow-up (`backend.copilot.background_delivery`).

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
from backend.copilot import background_delivery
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


@pytest.fixture
def otto_turn(monkeypatch: pytest.MonkeyPatch) -> Firing:
    """Fires a one-shot Otto turn of the account's in a scope, into a fresh
    chat, and says whether it started: past the gate, it reaches its
    admission, which starts nothing here. What the firing asks besides the
    gate answers yes; a refused one is put back, never dropped."""
    # Shared with a workflow schedule's firing, which counts its runs too.
    db = MagicMock(
        has_live_resource_access=AsyncMock(return_value=True),
        increment_onboarding_runs=AsyncMock(),
    )
    admitted = AsyncMock(return_value=None)
    put_back = AsyncMock()
    dropped = AsyncMock()
    monkeypatch.setattr(scheduler, "get_database_manager_async_client", lambda: db)
    monkeypatch.setattr(
        scheduler,
        "resolve_default_chat_route",
        AsyncMock(return_value=("platform", None)),
    )
    monkeypatch.setattr(scheduler, "_admit_scheduled_turn", admitted)
    monkeypatch.setattr(
        scheduler,
        "get_scheduler_client",
        lambda: SimpleNamespace(add_copilot_turn_schedule=put_back),
    )
    monkeypatch.setattr(scheduler, "_drop_job_from_routine", dropped)

    async def fire(account: Account, org_id: str, team_id: str | None) -> bool:
        admitted.reset_mock()
        args = scheduler.CopilotTurnJobArgs(
            schedule_id=f"turn-{uuid.uuid4().hex[:8]}",
            user_id=account.user_id,
            session_id=None,
            message="Check in on the launch",
            run_at=datetime.now(timezone.utc) + timedelta(minutes=1),
            organization_id=org_id,
            team_id=team_id,
        )
        await scheduler._execute_copilot_turn(**args.model_dump(mode="json"))
        dropped.assert_not_awaited()
        return admitted.await_count == 1

    return fire


@pytest.fixture
def follow_up(monkeypatch: pytest.MonkeyPatch) -> Firing:
    """Sweeps a finished subtask of the account's whose follow-up waits, in
    a chat in the scope, and says whether the follow-up was delivered. What
    the sweep reads besides the gate answers as for an open account."""
    delivered = AsyncMock()
    chat = SimpleNamespace(organization_id=None, team_id=None)
    chats = MagicMock(
        get_chat_session_status=AsyncMock(return_value="idle"),
        get_chat_session_metadata=AsyncMock(return_value=chat),
    )
    monkeypatch.setattr(background_delivery, "chat_db", lambda: chats)
    monkeypatch.setattr(
        background_delivery, "is_user_refused", AsyncMock(return_value=False)
    )
    monkeypatch.setattr(background_delivery, "keep_tree_alive", AsyncMock())
    monkeypatch.setattr(background_delivery, "_deliver", delivered)
    monkeypatch.setattr(background_delivery, "_refused_followups", set())

    async def sweep(account: Account, org_id: str, team_id: str | None) -> bool:
        delivered.reset_mock()
        chat.organization_id, chat.team_id = org_id, team_id
        task: Any = SimpleNamespace(
            id=f"task-{uuid.uuid4().hex[:8]}",
            user_id=account.user_id,
            parent_session_id="parent-1",
            child_session_id="child-1",
            context=SimpleNamespace(
                child_envelope=None, organization_id=org_id, team_id=team_id
            ),
            wake_suppressed=False,
            outcome="completed",
            followup_state="waiting",
        )
        await background_delivery._reconcile(task)
        return delivered.await_count == 1

    return sweep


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


async def test_otto_starts_are_gated_as_a_workflow_schedule_is(
    accounts: Accounts,
    flag: _Flag,
    firing: Firing,
    otto_turn: Firing,
    follow_up: Firing,
):
    """A member whose only way into organizations is the org itself. A
    workflow schedule's firing, an Otto turn a schedule starts and a
    follow-up get one answer each time: all start while the org is on, none
    once it is switched off, all again when it is back on or the flag turns
    on for them, and all in the member's own personal scope throughout."""
    member, org_id, team_id = await _member_of_a_team_org(accounts)
    admin = await accounts.personal()
    starts = (firing, otto_turn, follow_up)

    async def each_start(org: str, team: str | None) -> list[bool]:
        _forget(member)
        return [await start(member, org, team) for start in starts]

    async def in_the_org_and_at_home() -> list[list[bool]]:
        return [
            await each_start(org_id, team_id),
            await each_start(member.org_id, member.team_id),
        ]

    await _switch_on(org_id, admin)
    on = await in_the_org_and_at_home()
    await _switch_off(org_id)
    off = await in_the_org_and_at_home()
    await _switch_on(org_id, admin)
    back_on = await in_the_org_and_at_home()
    await _switch_off(org_id)
    flag.on.add(member.user_id)
    flag_on = await in_the_org_and_at_home()

    everywhere, at_home_only = [[True] * 3] * 2, [[False] * 3, [True] * 3]
    assert {
        "on": on,
        "off": off,
        "back on": back_on,
        "flag on": flag_on,
    } == {
        "on": everywhere,
        "off": at_home_only,
        "back on": everywhere,
        "flag on": everywhere,
    }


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
    accounts: Accounts,
    flag: _Flag,
    firing: Firing,
    monkeypatch: pytest.MonkeyPatch,
):
    """PostHog, configured here, can't answer for a person the flag alone
    lets in: their schedule starts no run, counted as the flag unanswered,
    and is neither removed nor anything stopped. Once the flag answers, the
    next tick fires it."""
    member, org_id, team_id = await _member_of_a_team_org(accounts)
    flag.on.add(member.user_id)
    flag.answering = False
    monkeypatch.setattr(org_rollout.flag_backend, "is_configured", lambda: True)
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
    rollout_reads = AsyncMock(wraps=org_rollout.org_collaboration_answer)
    locks = MagicMock(side_effect=AssertionError("the gate takes no lock"))
    monkeypatch.setattr(org_rollout, "org_collaboration_answer", rollout_reads)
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
