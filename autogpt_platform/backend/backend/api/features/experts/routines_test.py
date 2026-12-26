"""Tests for expert routines: the roster invariants and the cadence spread.

The DB-backed lifecycle (install, enable, disable, archive) is covered in
``experts_db_test``; what lives here is everything checkable without one —
which is deliberately where the safety rules sit, so a roster edit that would
ship unattended standing work fails in a fast test rather than on someone's
account.
"""

import logging
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import prisma.enums
import prisma.models
import pytest
from apscheduler.triggers.cron import CronTrigger

from backend.api.features.experts.models import MAX_ROUTINE_CRONS
from backend.api.features.experts.routine_jobs import (
    create_routine_schedules,
    spread_cron,
)
from backend.api.features.experts.routines import (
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
from backend.util.exceptions import RoutineChangingError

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
    ("Frankie", "personal-newsletter"),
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
    ("Nadia", "personal-newsletter"),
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
    assert {"schedule_routine", "schedule_followup"} <= ROUTINE_SELF_ESCALATION_TOOLS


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
    )


@asynccontextmanager
async def _refused_at_its_check(*_args):
    """The routine write's check, finding the caller's access gone."""
    raise ScopedWriteRefused("workspace_access_revoked")
    yield


async def test_enable_routine_refused_before_its_jobs_makes_none():
    """A caller whose access is already gone is refused before the scheduler
    is asked for any job."""
    schedules = AsyncMock(return_value=["job-1"])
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
    routines = MagicMock(update=AsyncMock())
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=_row())),
        patch(f"{_ROUTINES}.get_user_by_id", AsyncMock(return_value=None)),
        patch(f"{_ROUTINES}.refuse_without_access", AsyncMock()),
        patch(
            f"{_ROUTINES}.create_routine_schedules",
            AsyncMock(return_value=["job-1"]),
        ),
        patch(f"{_ROUTINES}._drop_schedules", dropped),
        patch(f"{_ROUTINES}.checked_writes", _refused_at_its_check),
        patch.object(prisma.models.ExpertRoutine, "prisma", return_value=routines),
    ):
        with pytest.raises(ScopedWriteRefused):
            await enable_routine("user-1", None, "routine-1", crons=["0 9 * * *"])
    dropped.assert_awaited_once_with("user-1", ["job-1"])
    routines.update.assert_not_awaited()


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


async def test_get_owned_routine_answers_the_owners_routine():
    row = _row()
    routine = MagicMock()
    with (
        patch(f"{_ROUTINES}._owned_routine", AsyncMock(return_value=row)) as owned,
        patch(f"{_ROUTINES}.to_model", AsyncMock(return_value=routine)) as built,
    ):
        assert await get_owned_routine("user-1", "expert-1", "routine-1") is routine

    owned.assert_awaited_once_with("user-1", "expert-1", "routine-1")
    built.assert_awaited_once_with(row)
