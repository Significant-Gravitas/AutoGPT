"""Tests for expert routines: the roster invariants and the cadence spread.

The DB-backed lifecycle (install, enable, disable, archive) is covered in
``experts_db_test``; what lives here is everything checkable without one —
which is deliberately where the safety rules sit, so a roster edit that would
ship unattended standing work fails in a fast test rather than on someone's
account.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import prisma
import prisma.enums
import prisma.models
import pytest
from apscheduler.triggers.cron import CronTrigger

from backend.api.features.experts.models import MAX_ROUTINE_CRONS
from backend.api.features.experts.routine_jobs import (
    LOST_FILTER,
    NO_FILTER,
    create_routine_schedules,
    mark_routine_unscheduled,
    spread_cron,
)
from backend.api.features.experts.routines import (
    _DELETE_ATTEMPTS,
    UNREADABLE_PIN,
    _credential_pins,
    _session_mode,
    create_routine,
    delete_routine,
    disable_routine,
    enable_routine,
    get_owned_routine,
)
from backend.copilot.credential_selection import CredentialPin
from backend.copilot.permissions import (
    CAPABILITY_GATE_NAMES,
    ROUTINE_SELF_ESCALATION_TOOLS,
    CopilotPermissions,
    routine_disabled_tools,
)
from backend.copilot.tools import TOOL_REGISTRY
from backend.data import acting_for as acting_for_module
from backend.data import scoped_writes
from backend.data.acting_for import ActingFor
from backend.data.db_manager import DatabaseManager
from backend.data.scoped_writes import ScopedWriteRefused
from backend.executor.scheduler import CopilotTurnJobInfo
from backend.util import clients
from backend.util.exceptions import (
    NotAuthorizedError,
    RoutineChangingError,
    RoutineUnreadableLimitsError,
)

# Every routine the roster ships, as (expert, key). A routine fires unattended
# once its owner switches it on, and what it says is written by whoever wrote
# the roster entry — so adding one is a deliberate edit to this set, never a
# silent roster change.
EXPECTED_ROSTER_ROUTINES: set[tuple[str, str]] = {
    ("Alex", "competitor-watch"),
    ("Alex", "voice-of-customer-pulse"),
    ("Alex", "weekly-product-review"),
    ("Anika", "alliance-sensing-brief"),
    ("Anika", "delivery-risk-watch"),
    ("Anika", "executive-council-countdown"),
    ("Anika", "partner-portfolio-review"),
    ("Anika", "partner-qbr-countdown"),
    ("Anika", "weekly-partner-pulse"),
    ("Coding Expert", "monthly-perf-re-audit"),
    ("Coding Expert", "nightly-code-quality-audit"),
    ("Coding Expert", "weekly-pr-and-ci-review"),
    ("Daniel", "friday-variance-and-close-watch"),
    ("Daniel", "monday-budget-pace-check"),
    ("Daniel", "monthly-board-pack-reminder"),
    ("Daniel", "wednesday-cash-and-commitment-scan"),
    ("Frankie", "day-ahead-brief"),
    ("Frankie", "week-ahead-review"),
    ("James", "ops-capacity-and-controls-check"),
    ("James", "ops-vendor-renewal-watch"),
    ("James", "ops-weekly-review"),
    ("Jules", "repurposing-queue-check"),
    ("Maria", "content-pipeline-check"),
    ("Max", "friday-pipeline-recap"),
    ("Max", "monday-team-pipeline-inspection"),
    ("Max", "monthly-win-loss-review"),
    ("Max", "monday-list-top-up"),
    ("Max", "weekday-prospecting-batch"),
    ("Max", "wednesday-forecast-and-deal-inspection"),
    ("Max", "weekly-perfect-fit-leads"),
    ("Maya", "marketing-competitor-watch"),
    ("Maya", "marketing-content-pipeline-check"),
    ("Maya", "marketing-weekly-read"),
    ("Nadia", "competitor-brief"),
    ("Remy", "lifecycle-performance-read"),
    ("Robin", "callback-and-queue-sweep"),
    ("Robin", "escalation-and-sla-watch"),
    ("Robin", "knowledge-and-staffing-pulse"),
    ("Robin", "open-case-sweep"),
    ("Robin", "quality-and-voc-pulse"),
    ("Robin", "resolution-follow-up-pulse"),
    ("Sofia", "daily-candidate-batch"),
    ("Sofia", "daily-hiring-brief"),
    ("Sofia", "evening-interview-prep"),
    ("Sofia", "urgent-thread-check"),
    ("Sofia", "weekly-pipeline-review"),
    ("Text-to-CAD & CAD Expert", "monthly-printability-audit"),
    ("Text-to-CAD & CAD Expert", "vendor-library-refresh"),
    ("Text-to-CAD & CAD Expert", "weekly-design-review-pack"),
    ("Zara", "competitor-brief"),
    ("Zara", "launch-readiness-check"),
    ("Zara", "weekly-gtm-scorecard"),
}

VALID_SESSION_MODES = {"FRESH", "PINNED", "THREAD"}


def test_roster_routines_are_declared(real_roster):
    assert {
        (entry["name"], routine["key"])
        for entry in real_roster
        for routine in entry["routines"]
    } == EXPECTED_ROSTER_ROUTINES


def test_roster_routine_keys_are_unique_per_expert(real_roster):
    """``ExpertRoutine`` is unique on (expertId, key), so a duplicate key would
    make the second row silently overwrite the first at seed time."""
    for entry in real_roster:
        keys = [routine["key"] for routine in entry["routines"]]
        assert len(keys) == len(set(keys)), entry["name"]


def test_roster_routines_ship_a_cadence_and_a_valid_mode(real_roster):
    for entry in real_roster:
        for routine in entry["routines"]:
            assert routine["crons"], (entry["name"], routine["key"])
            assert routine["session_mode"] in VALID_SESSION_MODES, (
                entry["name"],
                routine["key"],
            )


def test_roster_routine_crons_resolve_to_something_apscheduler_accepts(real_roster):
    """A malformed cron — or an ``H`` nobody resolved — would only surface when
    somebody switched the routine on, which is the worst place to find out."""
    for entry in real_roster:
        for routine in entry["routines"]:
            for index, cron in enumerate(routine["crons"]):
                assert len(cron.split()) == 5, (entry["name"], routine["key"], cron)
                resolved = spread_cron(cron, seed=f"u:{routine['key']}:{index}")
                CronTrigger.from_crontab(resolved, timezone="UTC")


def test_roster_routines_spread_their_hour(real_roster):
    """Every one of these is "at its scheduled hour" from its source package, so
    the minute is an artefact of writing it on the hour. Left literal, the five
    that say 9am would land on one account together."""
    for entry in real_roster:
        for routine in entry["routines"]:
            for cron in routine["crons"]:
                assert cron.startswith("H "), (entry["name"], routine["key"], cron)


def test_spread_moves_a_fixed_minute_within_its_hour():
    spread = spread_cron("H 9 * * 1", seed="user-a:morning-sweep:0")
    minute, hour, dom, month, dow = spread.split()
    assert (hour, dom, month, dow) == ("9", "*", "*", "1")
    assert 0 <= int(minute) < 60


def test_spread_is_stable_for_the_same_owner_and_routine():
    """The owner has to be able to rely on it: a routine that lands on a
    different minute after every deploy is not a cadence."""
    first = spread_cron("H 9 * * 1", seed="user-a:morning-sweep:0")
    second = spread_cron("H 9 * * 1", seed="user-a:morning-sweep:0")
    assert first == second


def test_spread_separates_two_owners_on_the_same_cadence():
    """The whole point: five experts all say Monday 9am, and the turns that
    lose the race to run do not fail loudly, they simply never happen."""
    minutes = {
        spread_cron("H 9 * * 1", seed=f"user-{n}:morning-sweep:0").split()[0]
        for n in range(20)
    }
    assert len(minutes) > 10


def test_spread_separates_two_routines_on_one_account():
    a = spread_cron("H 9 * * 1", seed="user-a:queue-sweep:0")
    b = spread_cron("H 9 * * 1", seed="user-a:pipeline-read:0")
    assert a != b


def test_spread_separates_the_fire_times_of_one_routine():
    """A routine with two crons in the same hour must not collapse onto one."""
    a = spread_cron("H 8 * * *", seed="user-a:callback-sweep:0")
    b = spread_cron("H 8 * * *", seed="user-a:callback-sweep:1")
    assert a != b


def test_spread_leaves_every_cadence_that_is_not_an_H():
    """A named minute is a decision — a roster author who wrote 07:40 meant it,
    and so does an owner who asked for 10am. Only ``H`` defers the choice."""
    for cron in ["0 9 * * 1", "40 7 * * *", "*/15 * * * *", "* 9 * * 1", "not a cron"]:
        assert spread_cron(cron, seed="user-a:x:0") == cron


def test_the_unattended_denylist_names_things_that_exist():
    """A name that has been renamed out from under this set denies nothing, and
    the routine would quietly gain the reach the denylist exists to remove."""
    for granted in (True, False):
        for name in routine_disabled_tools(granted=granted):
            assert name in TOOL_REGISTRY or name in CAPABILITY_GATE_NAMES, name


def test_the_unattended_denylist_closes_both_capability_gates():
    """Blocks and MCP servers are reached through ``run_capability``, so only
    the gates withhold them — denying a tool name would leave both open."""
    assert CAPABILITY_GATE_NAMES <= routine_disabled_tools(granted=False)


def test_no_routine_may_schedule_another_however_trusted_it_is():
    """The escalation this whole design has to refuse: an unattended turn reads
    a page nobody is watching it read, the page asks for a routine, and the
    account is left with standing work — and credentials — nobody agreed to.
    Trusting the owner's own words is not trusting what those words go and
    read."""
    for granted in (True, False):
        denied = routine_disabled_tools(granted=granted)
        assert ROUTINE_SELF_ESCALATION_TOOLS <= denied, granted
    assert {
        "schedule_routine",
        "schedule_followup",
        # A next step a person says yes to becomes a routine: text the
        # unattended turn read must not get to word one.
        "offer_next_step",
    } <= ROUTINE_SELF_ESCALATION_TOOLS


def test_a_granted_routine_keeps_the_tools_its_owners_chat_has():
    """The grant is the owner's answer, per routine, and it has to actually do
    something — a routine they bound to their inbox that still could not reach
    it would make the question they were asked meaningless."""
    granted = routine_disabled_tools(granted=True)
    assert "run_agent" not in granted
    assert not CAPABILITY_GATE_NAMES & granted


def test_an_ungranted_routine_cannot_reach_a_connected_account():
    """Where seeded routines sit until somebody says otherwise: a roster prompt
    is read by whoever reviewed the PR, not by the owner whose inbox it would
    run against."""
    ungranted = routine_disabled_tools(granted=False)
    assert "run_agent" in ungranted
    assert "post_to_chat_platform" in ungranted
    assert CAPABILITY_GATE_NAMES <= ungranted


def test_an_ungranted_routine_does_not_get_a_shell():
    """The denial that looks like overreach and is not. ``bash_exec`` hands the
    E2B sandbox the owner's live integration tokens, keyed on the user alone —
    it never consults this filter or the grant. A shell holding those, with
    full internet access, is every other denial here undone by one echo."""
    assert "bash_exec" in routine_disabled_tools(granted=False)
    # Granted, it is exactly what the owner agreed to, so it comes back.
    assert "bash_exec" not in routine_disabled_tools(granted=True)


def test_roster_routines_ask_before_they_run(real_roster):
    """Every seeded routine is a proposal written for everybody, so each one has
    to name what it needs from this owner. A routine with no asks would schedule
    straight off the template, against guesses, unattended."""
    for entry in real_roster:
        for routine in entry["routines"]:
            assert routine["asks"], (entry["name"], routine["key"])


def test_roster_routines_ask_for_a_timezone(real_roster):
    """Crons resolve in the owner's timezone and the suggested hour is a guess,
    so every routine has to settle when it actually runs."""
    for entry in real_roster:
        for routine in entry["routines"]:
            asks = " ".join(routine["asks"]).lower()
            assert "timezone" in asks, (entry["name"], routine["key"])


def test_every_session_mode_is_reachable_by_name():
    """The three modes are the tool's enum, so a name that stopped parsing here
    would silently collapse every routine onto THREAD."""
    for name in ["THREAD", "PINNED", "FRESH"]:
        assert _session_mode(name).value == name


def test_session_mode_is_case_insensitive():
    assert _session_mode("thread").value == "THREAD"


def test_an_unknown_session_mode_falls_back_to_thread():
    """It arrives as a model argument. A typo should give the routine its own
    thread — the mode that keeps its memory — not fail a call the owner already
    agreed to."""
    assert _session_mode("here").value == "THREAD"


def test_a_routines_stored_pins_load_and_an_unreadable_one_still_pins():
    pins = _credential_pins(
        {"exa": {"id": "exa-new", "title": "Work"}, "github": "not a pin"}
    )
    assert pins == {
        "exa": CredentialPin(id="exa-new", title="Work"),
        "github": UNREADABLE_PIN,
    }
    assert _credential_pins(None) == {}


async def test_an_unreadable_pin_stops_the_step_instead_of_switching_accounts():
    # Dropping the pin would run the step on whichever GitHub account came
    # first, the silent switch a pin exists to prevent.
    import asyncio
    from unittest.mock import AsyncMock, patch

    from pydantic import SecretStr

    from backend.copilot.credential_selection import set_turn_credential_pins
    from backend.copilot.tools.helpers import unattended_missing_credentials_error
    from backend.copilot.tools.utils import keep_to_pins
    from backend.data.model import APIKeyCredentials

    saved = [
        APIKeyCredentials(
            id=name, provider="github", title=name, api_key=SecretStr("k")
        )
        for name in ("personal", "work")
    ]

    async def turn():
        set_turn_credential_pins(_credential_pins({"github": {"title": "no id"}}))
        with patch(
            "backend.copilot.tools.helpers.get_user_credentials",
            AsyncMock(return_value=saved),
        ):
            error = await unattended_missing_credentials_error(
                "Block 'Create PR'",
                {"credentials": {"provider": "github", "types": ["api_key"]}},
                "s1",
                "test-user",
                None,
            )
        return keep_to_pins(saved), error

    usable, error = await asyncio.create_task(turn())
    assert usable == []
    assert error.error == "pinned_credential_missing"
    assert UNREADABLE_PIN.title in error.message


def test_roster_routines_fit_the_repeat_limit(real_roster):
    # enable_routine refuses more repeat times than this, so a roster routine
    # over it could never be switched on.
    for entry in real_roster:
        for routine in entry["routines"]:
            assert len(routine["crons"]) <= MAX_ROUTINE_CRONS, (
                entry["name"],
                routine["key"],
            )


async def test_create_routine_refuses_more_repeat_times_than_the_limit():
    # A personal routine is placed in the owner's personal org first.
    with (
        patch(f"{_ROUTINES}._owned_owner", AsyncMock()),
        patch(
            f"{_ROUTINES}.personal_routine_scope",
            AsyncMock(return_value=("org-1", "team-1")),
        ),
    ):
        with pytest.raises(ValueError, match="at most"):
            await create_routine(
                "user-1",
                None,
                title="Pulse",
                prompt="Check in",
                crons=["0 9 * * *"] * (MAX_ROUTINE_CRONS + 1),
            )


async def test_enable_routine_refuses_more_repeat_times_than_the_limit():
    schedules = AsyncMock()
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=_row())),
        patch(f"{_ROUTINES}.get_user_by_id", AsyncMock(return_value=None)),
        patch(f"{_ROUTINES}.create_routine_schedules", schedules),
    ):
        with pytest.raises(ValueError, match="at most"):
            await enable_routine(
                "user-1",
                None,
                "routine-1",
                crons=[f"{minute} 9 * * *" for minute in range(MAX_ROUTINE_CRONS + 1)],
            )
    schedules.assert_not_awaited()


async def test_enable_routine_refuses_a_cron_that_never_fires_before_any_job():
    schedules = AsyncMock()
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=_row())),
        patch(f"{_ROUTINES}.get_user_by_id", AsyncMock(return_value=None)),
        patch(f"{_ROUTINES}.create_routine_schedules", schedules),
    ):
        with pytest.raises(ValueError, match="never fires"):
            await enable_routine(
                "user-1", None, "routine-1", crons=["0 9 * * *", "0 0 30 2 *"]
            )
    schedules.assert_not_awaited()


async def test_enable_routine_schedules_each_distinct_cron_once():
    schedules = AsyncMock(side_effect=_StopAfterScheduling)
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=_row())),
        patch(f"{_ROUTINES}.get_user_by_id", AsyncMock(return_value=None)),
        patch(f"{_ROUTINES}.create_routine_schedules", schedules),
    ):
        with pytest.raises(_StopAfterScheduling):
            await enable_routine(
                "user-1",
                None,
                "routine-1",
                crons=["0 9 * * *", "0 9 * * *", "0 13 * * *", "0 9 * * *"],
            )
    assert schedules.await_args.kwargs["crons"] == ["0 9 * * *", "0 13 * * *"]


async def test_enable_routine_schedules_a_repeated_spread_cron_once():
    schedules = AsyncMock(side_effect=_StopAfterScheduling)
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=_row())),
        patch(f"{_ROUTINES}.get_user_by_id", AsyncMock(return_value=None)),
        patch(f"{_ROUTINES}.create_routine_schedules", schedules),
    ):
        with pytest.raises(_StopAfterScheduling):
            await enable_routine(
                "user-1", None, "routine-1", crons=["H 9 * * 1", "H 9 * * 1"]
            )
    assert len(schedules.await_args.kwargs["crons"]) == 1


async def test_enable_routine_names_the_jobs_its_new_times_replace():
    # The replacements are created before the old jobs are deleted, so without
    # this the owner would be at the schedule limit against itself.
    row = _row()
    row.scheduleIds = ["old-1", "old-2"]
    schedules = AsyncMock(side_effect=_StopAfterScheduling)
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=row)),
        patch(f"{_ROUTINES}.get_user_by_id", AsyncMock(return_value=None)),
        patch(f"{_ROUTINES}.create_routine_schedules", schedules),
    ):
        with pytest.raises(_StopAfterScheduling):
            await enable_routine(
                "user-1", None, "routine-1", crons=["0 9 * * *"], permissions=_LIMITS
            )
    assert schedules.await_args.kwargs["replaces"] == ["old-1", "old-2"]
    # And the filter of the turn switching it on, which its jobs fire under.
    assert schedules.await_args.kwargs["permissions"] == _LIMITS


_ROUTINES = "backend.api.features.experts.routines"


_LIMITS = CopilotPermissions(tools=["web_fetch"], tools_exclude=False)
_OWN = CopilotPermissions(tools=["bash_exec"])


@pytest.mark.parametrize(
    "passed, expected",
    [(None, _LIMITS), (_OWN, _OWN)],
    ids=["new-cadence", "new-filter"],
)
async def test_new_times_for_a_routine_keep_the_filter_its_jobs_ran_under(
    passed, expected
):
    """A new cadence replaces the jobs, and the filter they were set under goes
    with them unless the turn making the change has its own."""
    old = CopilotTurnJobInfo(
        user_id="user-1",
        message="Check in",
        routine_id="routine-1",
        permissions=_LIMITS,
        id="old-1",
        name="Pulse",
        next_run_time="",
    )
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[old])
    scheduler.add_copilot_turn_schedule = AsyncMock(return_value=MagicMock(id="new-1"))
    with patch(
        "backend.api.features.experts.routine_jobs.get_scheduler_client",
        return_value=scheduler,
    ):
        await create_routine_schedules(
            user_id="user-1",
            expert_id=None,
            row=_row(),
            prompt="Check in",
            crons=["0 9 * * 1"],
            run_at=None,
            session_id=None,
            user_timezone="UTC",
            replaces=["old-1"],
            permissions=passed,
        )
    stored = scheduler.add_copilot_turn_schedule.await_args.kwargs["permissions"]
    assert stored == expected


class _StopAfterScheduling(Exception):
    pass


def _row() -> MagicMock:
    return MagicMock(
        prompt="Check in",
        asks=[],
        customizedAt=None,
        crons=[],
        runAt=None,
        key=None,
        id="routine-1",
        title="Pulse",
        sessionMode=prisma.enums.ExpertRoutineSession.FRESH,
        sessionId=None,
        scheduleIds=[],
        permissions=None,
    )


@asynccontextmanager
async def _refused_at_its_check(*_args):
    """The routine write's check, finding the caller's access gone."""
    raise ScopedWriteRefused("workspace_access_revoked")
    yield


async def test_enable_routine_refused_before_its_jobs_makes_none():
    """A caller whose access is already gone is refused before the scheduler
    is asked for any job."""
    schedules = AsyncMock(return_value=(["job-1"], None))
    refused = AsyncMock(side_effect=ScopedWriteRefused("workspace_access_revoked"))
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=_row())),
        patch(f"{_ROUTINES}.get_user_by_id", AsyncMock(return_value=None)),
        patch(f"{_ROUTINES}.refuse_without_access", refused),
        patch(f"{_ROUTINES}.create_routine_schedules", schedules),
    ):
        with pytest.raises(ScopedWriteRefused):
            await enable_routine("user-1", None, "routine-1", crons=["0 9 * * *"])
    schedules.assert_not_awaited()


async def test_enable_routine_refused_at_its_check_drops_the_jobs_it_made():
    """Its jobs are made before its check, under none of the scope's locks.
    Refused there, the caller's access gone since, they are dropped and the
    row is never written."""
    dropped = AsyncMock()
    routines = MagicMock(update_many=AsyncMock())
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=_row())),
        patch(f"{_ROUTINES}.get_user_by_id", AsyncMock(return_value=None)),
        patch(f"{_ROUTINES}.refuse_without_access", AsyncMock()),
        patch(
            f"{_ROUTINES}.create_routine_schedules",
            AsyncMock(return_value=(["job-1"], None)),
        ),
        patch(f"{_ROUTINES}._drop_schedules", dropped),
        patch(f"{_ROUTINES}.checked_writes", _refused_at_its_check),
        patch.object(prisma.models.ExpertRoutine, "prisma", return_value=routines),
    ):
        with pytest.raises(ScopedWriteRefused):
            await enable_routine("user-1", None, "routine-1", crons=["0 9 * * *"])
    dropped.assert_awaited_once_with("user-1", ["job-1"])
    routines.update_many.assert_not_awaited()


async def test_disable_routine_refused_at_its_check_keeps_the_routine_and_its_jobs():
    deleted = AsyncMock()
    routines = MagicMock(update=AsyncMock())
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=_row())),
        patch(f"{_ROUTINES}.delete_routine_schedules", deleted),
        patch(f"{_ROUTINES}.checked_writes", _refused_at_its_check),
        patch.object(prisma.models.ExpertRoutine, "prisma", return_value=routines),
    ):
        with pytest.raises(ScopedWriteRefused):
            await disable_routine("user-1", None, "routine-1")
    routines.update.assert_not_awaited()
    deleted.assert_not_awaited()


async def test_disable_routine_writes_the_row_under_its_check_then_deletes_jobs():
    """The row first, checked where it writes; its jobs after the check has
    let go, under none of the scope's locks."""
    order: list[str] = []

    @asynccontextmanager
    async def check(*_args):
        order.append("check")
        yield
        order.append("check ends")

    async def written(**_kwargs):
        order.append("row")
        return MagicMock()

    async def deleted(*_args):
        order.append("jobs deleted")

    routines = MagicMock(update=AsyncMock(side_effect=written))
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=_row())),
        patch(f"{_ROUTINES}.delete_routine_schedules", deleted),
        patch(f"{_ROUTINES}.checked_writes", check),
        patch(f"{_ROUTINES}.forget_routine", AsyncMock()),
        patch(f"{_ROUTINES}.to_model", AsyncMock()),
        patch.object(prisma.models.ExpertRoutine, "prisma", return_value=routines),
    ):
        await disable_routine("user-1", None, "routine-1")
    assert order == ["check", "row", "check ends", "jobs deleted"]


async def test_an_expert_routine_in_a_call_whose_scope_is_gone_makes_no_job(
    monkeypatch: pytest.MonkeyPatch,
):
    """Switched on through the database manager, in a call that names a scope
    whose access is gone. An expert's routine has no scope of its own, which
    the plain check lets through, so the scope the call names is what
    refuses it, before the scheduler is asked for any job. Only the access
    read is stubbed: the check is the real one."""
    read: list[tuple[object, ...]] = []

    async def access(*scope: object) -> bool:
        read.append(scope)
        return scope[1] is None  # As the real read: no org, nothing to end.

    monkeypatch.setattr(scoped_writes, "has_live_resource_access", access)
    row = _row()
    row.expertId = "expert-1"
    schedules = AsyncMock(side_effect=AssertionError("A job was made"))
    dropped = AsyncMock()
    token = acting_for_module._call_scope_header.set(
        ActingFor(
            user_id="user-1",
            organization_id="org-1",
            team_id="team-1",
            access="create",
        ).model_dump_json()
    )
    try:
        with (
            patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=row)),
            patch(f"{_ROUTINES}.get_user_by_id", AsyncMock(return_value=None)),
            patch(f"{_ROUTINES}.create_routine_schedules", schedules),
            patch(f"{_ROUTINES}._drop_schedules", dropped),
        ):
            with pytest.raises(ScopedWriteRefused):
                await vars(DatabaseManager)["enable_routine"](
                    "user-1", "expert-1", "routine-1", crons=["0 9 * * *"]
                )
    finally:
        acting_for_module._call_scope_header.reset(token)
    schedules.assert_not_awaited()
    dropped.assert_not_awaited()
    assert read == [("user-1", "org-1", "team-1", "create")]


async def test_disable_routine_is_off_when_its_jobs_cannot_be_deleted(
    caplog: pytest.LogCaptureFixture,
):
    """The row is written, then deleting its jobs fails before any is
    reached, as with the scheduler unreachable: the routine is off all the
    same, its failure streak cleared, and the failure logged."""

    @asynccontextmanager
    async def allowed(*_args):
        yield

    switched_off = MagicMock()
    routines = MagicMock(update=AsyncMock(return_value=MagicMock()))
    forgotten = AsyncMock()
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=_row())),
        patch(
            f"{_ROUTINES}.delete_routine_schedules",
            AsyncMock(side_effect=ConnectionError("scheduler unreachable")),
        ),
        patch(f"{_ROUTINES}.checked_writes", allowed),
        patch(f"{_ROUTINES}.forget_routine", forgotten),
        patch(f"{_ROUTINES}.to_model", AsyncMock(return_value=switched_off)),
        patch.object(prisma.models.ExpertRoutine, "prisma", return_value=routines),
        caplog.at_level(logging.WARNING, logger=_ROUTINES),
    ):
        assert await disable_routine("user-1", None, "routine-1") is switched_off
    routines.update.assert_awaited_once()
    forgotten.assert_awaited_once_with("user-1", "routine-1")
    assert "Could not delete the jobs of switched-off routine" in caplog.text


def _with_jobs(*schedule_ids: str) -> MagicMock:
    row = _row()
    row.scheduleIds = list(schedule_ids)
    return row


async def test_delete_routine_removes_jobs_a_switch_armed_mid_delete():
    # A switch-on lands between the delete's read and its row delete: the row
    # now names job B, so removing it there would leave B firing with no row.
    scheduler = MagicMock(delete_schedule=AsyncMock())
    table = MagicMock(delete_many=AsyncMock(side_effect=[0, 1]))
    with (
        patch(
            f"{_ROUTINES}._owned_routine",
            AsyncMock(side_effect=[_with_jobs("job-a"), _with_jobs("job-b")]),
        ),
        patch(f"{_ROUTINES}.get_scheduler_client", return_value=scheduler),
        patch.object(prisma.models.ExpertRoutine, "prisma", return_value=table),
        patch(f"{_ROUTINES}.forget_routine", AsyncMock()),
    ):
        await delete_routine("user-1", "expert-1", "routine-1")

    deleted = [c.args[0] for c in scheduler.delete_schedule.await_args_list]
    assert deleted == ["job-a", "job-b"]
    assert table.delete_many.await_args_list[-1].kwargs["where"] == {
        "id": "routine-1",
        "scheduleIds": {"equals": ["job-b"]},
    }


async def test_delete_routine_keeps_the_row_when_access_ends_before_it_goes():
    @asynccontextmanager
    async def refused(*args):
        assert args == ("user-1", "org-1", "team-1", "delete")
        raise NotAuthorizedError("Resource scope is inactive")
        yield

    table = MagicMock(delete_many=AsyncMock())
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=_with_jobs("j"))),
        patch(f"{_ROUTINES}.saved_personal_org", AsyncMock(return_value="org-1")),
        patch(
            f"{_ROUTINES}.personal_routine_scope",
            AsyncMock(return_value=("org-1", "team-1")),
        ),
        patch(
            f"{_ROUTINES}.get_scheduler_client",
            return_value=MagicMock(delete_schedule=AsyncMock()),
        ),
        patch(f"{_ROUTINES}.checked_writes", refused),
        patch.object(prisma.models.ExpertRoutine, "prisma", return_value=table),
        pytest.raises(NotAuthorizedError),
    ):
        await delete_routine("user-1", None, "routine-1")

    table.delete_many.assert_not_awaited()


async def test_delete_routine_gives_up_on_a_routine_that_keeps_changing():
    table = MagicMock(delete_many=AsyncMock(return_value=0))
    forget = AsyncMock()
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=_with_jobs("j"))),
        patch(
            f"{_ROUTINES}.get_scheduler_client",
            return_value=MagicMock(delete_schedule=AsyncMock()),
        ),
        patch.object(prisma.models.ExpertRoutine, "prisma", return_value=table),
        patch(f"{_ROUTINES}.forget_routine", forget),
        pytest.raises(RoutineChangingError),
    ):
        await delete_routine("user-1", "expert-1", "routine-1")

    assert table.delete_many.await_count == 3
    forget.assert_not_awaited()


class _FakeScheduler:
    """Jobs held in memory, each with the filter it was created under."""

    def __init__(self) -> None:
        self.jobs: dict[str, CopilotTurnJobInfo] = {}

    async def add_copilot_turn_schedule(self, **kwargs) -> CopilotTurnJobInfo:
        job = CopilotTurnJobInfo(
            user_id=kwargs["user_id"],
            message=kwargs["message"],
            routine_id=kwargs["routine_id"],
            permissions=kwargs["permissions"],
            id=f"job-{len(self.jobs) + 1}",
            name=kwargs["name"],
            next_run_time="",
        )
        self.jobs[job.id] = job
        return job

    async def get_execution_schedules(self, **_) -> list[CopilotTurnJobInfo]:
        return list(self.jobs.values())

    async def delete_schedule(self, schedule_id: str, **_) -> None:
        self.jobs.pop(schedule_id, None)


async def _switch(
    action,
    stored: dict,
    scheduler: _FakeScheduler,
    *,
    fail_on: str | None = None,
    fail_reading: bool = False,
    **kwargs,
) -> SimpleNamespace:
    """Run *action* against one routine row held in *stored*; a row update
    that writes *fail_on* raises instead, and so does reading the row back
    with *fail_reading*."""

    async def find_unique(**_):
        if fail_reading:
            raise RuntimeError("database unavailable")
        return SimpleNamespace(**stored)

    async def update(*, where, data):
        if fail_on in data:
            raise RuntimeError("database unavailable")
        stored.update(
            {k: v.data if isinstance(v, prisma.Json) else v for k, v in data.items()}
        )
        return SimpleNamespace(**stored)

    def matches(where) -> bool:
        return all(
            (
                any(map(matches, value))
                if field == "OR"
                else stored[field]
                == (value["equals"] if isinstance(value, dict) else value)
            )
            for field, value in where.items()
        )

    async def update_many(*, where, data):
        if not matches(where):
            return 0
        await update(where=where, data=data)
        return 1

    table = MagicMock(
        update=AsyncMock(side_effect=update),
        update_many=AsyncMock(side_effect=update_many),
        find_unique=AsyncMock(side_effect=find_unique),
    )
    with (
        patch(
            f"{_ROUTINES}._owned_routine",
            AsyncMock(side_effect=lambda *_: SimpleNamespace(**stored)),
        ),
        patch(f"{_ROUTINES}.get_user_by_id", AsyncMock(return_value=None)),
        patch(f"{_ROUTINES}.get_scheduler_client", return_value=scheduler),
        patch(f"{_ROUTINES}.forget_routine", AsyncMock()),
        patch(f"{_ROUTINES}.to_model", AsyncMock(side_effect=lambda row: row)),
        patch(
            "backend.api.features.experts.routine_jobs.get_scheduler_client",
            return_value=scheduler,
        ),
        patch.object(prisma.models.ExpertRoutine, "prisma", return_value=table),
    ):
        return await action("user-1", None, "routine-1", **kwargs)


def _stored_row(**overrides) -> dict:
    return {
        "id": "routine-1",
        # An expert's routine, so no organization scope is read.
        "expertId": "expert-1",
        "key": None,
        "title": "Pulse",
        "prompt": "Check in",
        "asks": [],
        "customizedAt": None,
        "crons": ["0 9 * * *"],
        "runAt": None,
        "sessionMode": prisma.enums.ExpertRoutineSession.FRESH,
        "sessionId": None,
        "scheduleIds": [],
        "permissions": None,
        **overrides,
    }


async def test_a_routine_switched_off_and_on_keeps_its_tool_filter():
    """Switching off deletes the jobs, so the switch back on from the app, which
    passes no filter, has no job to inherit one from. Without the row's copy the
    routine came back with no filter at all."""
    stored = _stored_row()
    scheduler = _FakeScheduler()

    await _switch(enable_routine, stored, scheduler, permissions=_LIMITS)
    await _switch(disable_routine, stored, scheduler)
    assert scheduler.jobs == {}

    await _switch(enable_routine, stored, scheduler)

    (job,) = scheduler.jobs.values()
    assert job.permissions == _LIMITS
    assert CopilotPermissions.model_validate(stored["permissions"]) == _LIMITS


async def test_a_routine_whose_stored_filter_is_unreadable_does_not_switch_on():
    # Running it with no filter is the one outcome the stored filter exists to
    # prevent, so a value that no longer parses refuses the switch instead.
    stored = _stored_row(permissions={"tools": "not a list"})
    scheduler = _FakeScheduler()

    with pytest.raises(ValueError, match="tool limits"):
        await _switch(enable_routine, stored, scheduler)
    assert scheduler.jobs == {}


async def test_a_routine_switched_on_before_its_row_kept_a_filter_keeps_it():
    """A routine switched on before the row stored a filter has it only on its
    jobs. Switching it off saves that copy, so the switch back on from the app
    still runs under it."""
    stored = _stored_row()
    scheduler = _FakeScheduler()
    await _switch(enable_routine, stored, scheduler, permissions=_LIMITS)
    stored["permissions"] = None

    await _switch(disable_routine, stored, scheduler)
    assert CopilotPermissions.model_validate(stored["permissions"]) == _LIMITS

    await _switch(enable_routine, stored, scheduler)

    (job,) = scheduler.jobs.values()
    assert job.permissions == _LIMITS


async def test_a_switch_off_that_fails_keeps_the_jobs_and_the_filter():
    """The jobs hold the only copy of an older routine's filter, so it reaches
    the row before they go. A switch-off whose row write fails leaves the
    jobs in place, and once tried again a switch back on from the app still
    runs under the filter."""
    stored = _stored_row()
    scheduler = _FakeScheduler()
    await _switch(enable_routine, stored, scheduler, permissions=_LIMITS)
    stored["permissions"] = None

    with pytest.raises(RuntimeError):
        await _switch(disable_routine, stored, scheduler, fail_on="scheduleIds")
    assert len(scheduler.jobs) == 1

    await _switch(disable_routine, stored, scheduler)
    assert scheduler.jobs == {}
    await _switch(enable_routine, stored, scheduler)

    (job,) = scheduler.jobs.values()
    assert job.permissions == _LIMITS


async def test_a_switch_off_does_not_save_an_old_filter_over_a_newer_switch_on():
    """A switch-on that lands while a switch-off reads the old jobs' filter
    stores its own on the row, and the switch-off must not write the old one
    over it."""
    stored = _stored_row()
    scheduler = _FakeScheduler()
    await _switch(enable_routine, stored, scheduler, permissions=_LIMITS)
    stored["permissions"] = None

    async def switched_on_meanwhile(*_):
        stored["scheduleIds"] = ["job-newer"]
        stored["permissions"] = _OWN.model_dump(mode="json")
        return True, _LIMITS

    with patch(
        f"{_ROUTINES}.listed_jobs_permissions", side_effect=switched_on_meanwhile
    ):
        await _switch(disable_routine, stored, scheduler)

    assert CopilotPermissions.model_validate(stored["permissions"]) == _OWN


async def test_a_switch_off_still_switches_off_when_the_jobs_cannot_be_listed():
    """Saving the jobs' filter never keeps a routine on: a scheduler that
    can't be listed leaves it switched off, its jobs deleted. The filter is
    lost, so switching it back on from the app, which brings none, is refused
    rather than run with none; one that brings a filter still switches on."""
    stored = _stored_row()
    scheduler = _FakeScheduler()
    await _switch(enable_routine, stored, scheduler, permissions=_LIMITS)
    stored["permissions"] = None

    with patch(
        f"{_ROUTINES}.listed_jobs_permissions",
        AsyncMock(side_effect=RuntimeError("scheduler unavailable")),
    ):
        await _switch(disable_routine, stored, scheduler)

    assert stored["enabledAt"] is None
    assert stored["scheduleIds"] == []
    assert scheduler.jobs == {}
    assert stored["permissions"] == LOST_FILTER

    with pytest.raises(RoutineUnreadableLimitsError):
        await _switch(enable_routine, stored, scheduler)
    assert scheduler.jobs == {}

    await _switch(enable_routine, stored, scheduler, permissions=_OWN)
    (job,) = scheduler.jobs.values()
    assert job.permissions == _OWN
    assert CopilotPermissions.model_validate(stored["permissions"]) == _OWN


async def test_a_routine_that_keeps_changing_mid_switch_off_marks_its_filter_lost():
    """When the row's jobs change on every read, the filter is never copied;
    the routine still switches off, and the row says the filter was lost."""
    stored = _stored_row()
    scheduler = _FakeScheduler()
    await _switch(enable_routine, stored, scheduler, permissions=_LIMITS)
    stored["permissions"] = None
    calls = 0

    async def jobs_rewritten_each_time(*_):
        nonlocal calls
        calls += 1
        stored["scheduleIds"] = [f"job-moved-{calls}"]
        return True, _LIMITS

    with patch(
        f"{_ROUTINES}.listed_jobs_permissions", side_effect=jobs_rewritten_each_time
    ):
        await _switch(disable_routine, stored, scheduler)

    assert calls == _DELETE_ATTEMPTS
    assert stored["permissions"] == LOST_FILTER
    assert stored["enabledAt"] is None
    with pytest.raises(RoutineUnreadableLimitsError):
        await _switch(enable_routine, stored, scheduler)


async def test_a_job_dropping_itself_mid_switch_off_does_not_lose_the_filter():
    """A job that drops itself from the row while the switch-off lists the
    jobs changes the row's list; the filter is still saved from the jobs
    left."""
    stored = _stored_row(crons=["0 9 * * *", "0 18 * * *"])
    scheduler = _FakeScheduler()
    await _switch(enable_routine, stored, scheduler, permissions=_LIMITS)
    stored["permissions"] = None
    assert len(stored["scheduleIds"]) == 2

    calls = 0

    async def one_job_drops_itself(*_):
        nonlocal calls
        calls += 1
        if calls == 1:
            stored["scheduleIds"] = stored["scheduleIds"][1:]
        return True, _LIMITS

    with patch(
        f"{_ROUTINES}.listed_jobs_permissions", side_effect=one_job_drops_itself
    ):
        await _switch(disable_routine, stored, scheduler)

    assert calls == 2
    assert CopilotPermissions.model_validate(stored["permissions"]) == _LIMITS
    assert stored["scheduleIds"] == []


async def test_a_job_dropping_itself_while_the_listing_fails_still_marks_the_filter_lost():
    """A job that drops itself from the row while the listing fails changes
    the row under the switch-off. The lost marker still lands with the
    switch-off, so switching back on from the app is refused and creates no
    job."""
    stored = _stored_row(crons=["0 9 * * *", "0 18 * * *"])
    scheduler = _FakeScheduler()
    await _switch(enable_routine, stored, scheduler, permissions=_LIMITS)
    stored["permissions"] = None

    async def job_drops_itself_then_listing_fails(*_):
        stored["scheduleIds"] = stored["scheduleIds"][1:]
        raise RuntimeError("scheduler unavailable")

    with patch(
        f"{_ROUTINES}.listed_jobs_permissions",
        side_effect=job_drops_itself_then_listing_fails,
    ):
        await _switch(disable_routine, stored, scheduler)

    assert stored["permissions"] == LOST_FILTER
    assert stored["enabledAt"] is None
    scheduler.jobs.clear()
    with pytest.raises(RoutineUnreadableLimitsError):
        await _switch(enable_routine, stored, scheduler)
    assert scheduler.jobs == {}


async def test_a_last_job_dropping_itself_mid_copy_marks_the_filter_lost():
    """The copy misses because the only job dropped itself while the jobs
    were listed, and the row read again names none. The filter was on that
    job, so it is lost, and switching back on from the app is refused."""
    stored = _stored_row()
    scheduler = _FakeScheduler()
    await _switch(enable_routine, stored, scheduler, permissions=_LIMITS)
    stored["permissions"] = None

    async def only_job_drops_itself(*_):
        stored["scheduleIds"] = []
        return True, _LIMITS

    with patch(
        f"{_ROUTINES}.listed_jobs_permissions", side_effect=only_job_drops_itself
    ):
        await _switch(disable_routine, stored, scheduler)

    assert stored["permissions"] == LOST_FILTER
    scheduler.jobs.clear()
    with pytest.raises(RoutineUnreadableLimitsError):
        await _switch(enable_routine, stored, scheduler)
    assert scheduler.jobs == {}


async def test_a_switch_off_that_fails_after_losing_the_filter_keeps_the_jobs():
    """The listing fails and then the row write fails too. Nothing is
    written and no job is deleted, so the retried switch-off, with the
    scheduler back, copies the filter from the jobs still there."""
    stored = _stored_row()
    scheduler = _FakeScheduler()
    await _switch(enable_routine, stored, scheduler, permissions=_LIMITS)
    stored["permissions"] = None

    with patch(
        f"{_ROUTINES}.listed_jobs_permissions",
        AsyncMock(side_effect=RuntimeError("scheduler unavailable")),
    ):
        with pytest.raises(RuntimeError, match="database unavailable"):
            await _switch(disable_routine, stored, scheduler, fail_on="scheduleIds")
    assert len(scheduler.jobs) == 1
    assert stored["permissions"] is None

    await _switch(disable_routine, stored, scheduler)
    assert stored["enabledAt"] is None
    assert CopilotPermissions.model_validate(stored["permissions"]) == _LIMITS

    await _switch(enable_routine, stored, scheduler)
    (job,) = scheduler.jobs.values()
    assert job.permissions == _LIMITS


async def test_a_switch_off_whose_jobs_are_already_gone_marks_the_filter_lost():
    """A job removes itself from the scheduler before it drops its id from the
    row. A switch-off reading the row in between finds none of its jobs, so
    the filter they carried is lost, and switching back on from the app is
    refused."""
    stored = _stored_row()
    scheduler = _FakeScheduler()
    await _switch(enable_routine, stored, scheduler, permissions=_LIMITS)
    stored["permissions"] = None
    scheduler.jobs.clear()

    await _switch(disable_routine, stored, scheduler)

    assert stored["permissions"] == LOST_FILTER
    with pytest.raises(RoutineUnreadableLimitsError):
        await _switch(enable_routine, stored, scheduler)
    assert scheduler.jobs == {}


async def test_a_routine_with_no_filter_switches_back_on_after_the_listing_fails():
    """A routine switched on with no filter stores that, so a switch-off that
    can't list the jobs has nothing to lose, and switching it back on from
    the app or an ordinary chat still works."""
    stored = _stored_row()
    scheduler = _FakeScheduler()
    await _switch(enable_routine, stored, scheduler)
    assert stored["permissions"] == NO_FILTER

    with patch(
        f"{_ROUTINES}.listed_jobs_permissions",
        AsyncMock(side_effect=RuntimeError("scheduler unavailable")),
    ):
        await _switch(disable_routine, stored, scheduler)
    assert stored["permissions"] == NO_FILTER

    await _switch(enable_routine, stored, scheduler)
    (job,) = scheduler.jobs.values()
    assert job.permissions is None


async def test_a_switch_off_does_not_wait_on_a_scheduler_that_never_answers(
    monkeypatch: pytest.MonkeyPatch,
):
    """A listing the scheduler never answers is cut off by the schedule-read
    deadline, so the switch-off goes ahead with the filter marked lost
    instead of waiting out the RPC timeout."""
    stored = _stored_row()
    scheduler = _FakeScheduler()
    await _switch(enable_routine, stored, scheduler, permissions=_LIMITS)
    stored["permissions"] = None

    async def never_answers(**_):
        await asyncio.Event().wait()

    monkeypatch.setattr(scheduler, "get_execution_schedules", never_answers)
    monkeypatch.setattr(clients.settings.config, "schedule_list_timeout_seconds", 0.01)
    monkeypatch.setattr(clients, "_scheduler_outage", clients._SchedulerOutage())
    await asyncio.wait_for(_switch(disable_routine, stored, scheduler), timeout=5)

    assert stored["enabledAt"] is None
    assert stored["permissions"] == LOST_FILTER


class _EditedMeanwhile(_FakeScheduler):
    """A scheduler asked for a job while chat saves an edit, *times* times."""

    def __init__(self, stored: dict, times: int) -> None:
        super().__init__()
        self._stored = stored
        self._left = times

    async def add_copilot_turn_schedule(self, **kwargs) -> CopilotTurnJobInfo:
        if self._left:
            self._left -= 1
            self._stored.update(
                prompt=f"Edited, {self._left} to go",
                customizedAt=datetime.now(timezone.utc),
                permissions=NO_FILTER,
            )
        return await super().add_copilot_turn_schedule(**kwargs)


async def test_a_switch_on_keeps_an_edit_that_lands_while_it_runs():
    """The app switches on what it read. An edit saved in chat meanwhile is the
    newer setup, so that is what runs, on one job."""
    stored = _stored_row()
    scheduler = _EditedMeanwhile(stored, times=1)

    await _switch(enable_routine, stored, scheduler)

    (job,) = scheduler.jobs.values()
    assert job.message == stored["prompt"] == "Edited, 0 to go"
    assert stored["scheduleIds"] == [job.id]


async def test_a_switch_on_keeps_its_jobs_when_reading_the_routine_back_fails():
    """The row already names them, so removing them would leave a routine that
    says it is on and never runs."""
    stored = _stored_row()
    scheduler = _FakeScheduler()

    with pytest.raises(RuntimeError):
        await _switch(enable_routine, stored, scheduler, fail_reading=True)

    assert stored["enabledAt"] is not None
    assert stored["scheduleIds"] == list(scheduler.jobs) != []


async def test_a_switch_on_gives_up_on_a_routine_that_keeps_changing():
    stored = _stored_row()
    scheduler = _EditedMeanwhile(stored, times=99)

    with pytest.raises(RoutineChangingError):
        await _switch(enable_routine, stored, scheduler)

    assert scheduler.jobs == {}
    assert stored["scheduleIds"] == []


async def test_new_times_are_refused_when_the_jobs_took_the_only_filter_with_them():
    """A routine switched on before its row kept a filter, whose jobs are gone:
    nothing says what limits it ran under, so it isn't switched on with none."""
    stored = _stored_row(scheduleIds=["job-gone"])
    scheduler = _FakeScheduler()

    with pytest.raises(RoutineUnreadableLimitsError):
        await _switch(enable_routine, stored, scheduler, crons=["0 17 * * *"])
    assert scheduler.jobs == {}

    await _switch(enable_routine, stored, scheduler, permissions=_OWN)
    (job,) = scheduler.jobs.values()
    assert job.permissions == _OWN


@pytest.mark.parametrize(
    "schedule_ids, on_row, on_job, kept",
    [
        (["job-1"], None, _LIMITS, _LIMITS.model_dump(mode="json")),
        (["job-1"], None, None, NO_FILTER),
        (["job-1"], NO_FILTER, _LIMITS, None),
        (["job-1", "job-2"], None, _LIMITS, None),
    ],
    ids=["only-copy", "ran-with-none", "already-on-the-row", "another-job-left"],
)
async def test_the_last_job_to_go_leaves_its_filter_on_the_row(
    schedule_ids, on_row, on_job, kept
):
    row = _row()
    row.scheduleIds = schedule_ids
    row.permissions = on_row
    table = MagicMock(
        find_unique=AsyncMock(return_value=row), update_many=AsyncMock(return_value=1)
    )
    with patch.object(prisma.models.ExpertRoutine, "prisma", return_value=table):
        await mark_routine_unscheduled("routine-1", "job-1", job_permissions=on_job)

    written = table.update_many.await_args.kwargs["data"].get("permissions")
    assert (written.data if written is not None else None) == kept


async def test_a_last_job_removed_without_word_of_its_filter_marks_it_lost():
    """A scheduler still on the previous release doesn't say what the job ran
    under. Taking that for "none" would switch it on again with no limits."""
    row = _row()
    row.scheduleIds, row.permissions = ["job-1"], None
    table = MagicMock(
        find_unique=AsyncMock(return_value=row), update_many=AsyncMock(return_value=1)
    )
    with patch.object(prisma.models.ExpertRoutine, "prisma", return_value=table):
        await mark_routine_unscheduled("routine-1", "job-1")

    written = table.update_many.await_args.kwargs["data"]["permissions"]
    assert written.data == LOST_FILTER


async def test_a_job_going_leaves_a_switch_on_that_lands_meanwhile_alone():
    """The routine was switched on again, with limits, between the read and the
    write. It stays on, on its new job, under those limits."""
    stored = _stored_row(scheduleIds=["job-1"])
    limits = _LIMITS.model_dump(mode="json")

    await _last_job_goes(stored, {"scheduleIds": ["job-2"], "permissions": limits})

    assert stored["scheduleIds"] == ["job-2"]
    assert stored["permissions"] == limits


async def test_a_job_going_keeps_the_filter_a_switch_off_saves_meanwhile():
    """A switch-off copies the filter off the job, leaving the job list as it
    is. The job going without word of its filter must not mark it lost."""
    stored = _stored_row(scheduleIds=["job-1"])
    limits = _LIMITS.model_dump(mode="json")

    await _last_job_goes(stored, {"permissions": limits})

    assert stored["scheduleIds"] == []
    assert stored["permissions"] == limits


async def _last_job_goes(stored: dict, meanwhile: dict) -> None:
    """Drop job-1 from *stored*, with *meanwhile* saved after the first read."""

    async def read(**_):
        row = SimpleNamespace(**stored)
        stored.update(meanwhile)
        return row

    async def write(*, where, data):
        if stored["scheduleIds"] != where["scheduleIds"]["equals"]:
            return 0
        if "permissions" in where and stored["permissions"] is not None:
            return 0
        stored.update(data)
        return 1

    table = MagicMock(
        find_unique=AsyncMock(side_effect=read),
        update_many=AsyncMock(side_effect=write),
    )
    with patch.object(prisma.models.ExpertRoutine, "prisma", return_value=table):
        await mark_routine_unscheduled("routine-1", "job-1")


async def test_get_owned_routine_answers_the_owners_routine():
    row = _row()
    routine = MagicMock()
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=row)) as owned,
        patch(f"{_ROUTINES}.to_model", AsyncMock(return_value=routine)) as built,
    ):
        assert await get_owned_routine("user-1", "expert-1", "routine-1") is routine

    owned.assert_awaited_once_with("user-1", "expert-1", "routine-1", None)
    built.assert_awaited_once_with(row)
