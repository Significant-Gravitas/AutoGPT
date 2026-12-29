"""The routine claims the request before any step, then runs every step in
order; it deletes nothing on a dry run, when something is blocked or when the
request can't be claimed (kept or not due), only repeats the PostHog delete
when it is erased already, and stops at the first failed step so a rerun can
resume."""

import contextlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from prisma.enums import AccountDeletionSource

from backend.data.account_erasure import routine
from backend.data.account_erasure.deleted_user import DELETED_USER_ID
from backend.data.account_erasure.models import (
    AccountErasureBlocked,
    Blocker,
    StepReport,
    StepStatus,
    Subject,
)
from backend.data.account_erasure.shared_agents import TransferPlan
from backend.data.account_erasure.testing import ROW_STEPS

USER_ID = "3f0b8c1e-4c2a-4f7e-9a51-0c6f2d8e1a77"
REQUEST_ID = "9d4f6a2b-1c3e-4b5a-8f7d-2e6c0a9b1d34"
STEP_NAMES = [
    "stop_work",
    "confirmation",
    "subscriptions",
    "other_members",
    "shared_agents",
    "marketplace",
    "files",
    "computers",
    "memory",
    "mailerlite",
    "ban_record",
    "database",
    "posthog",
    "request",
]


class Steps:
    """Every step replaced by a mock that records the dry_run it got."""

    def __init__(
        self,
        monkeypatch,
        *,
        failing: str | None = None,
        skipping: str | None = None,
    ):
        self.calls: list[tuple[str, bool]] = []
        self.subjects: list[Subject] = []
        self.failing = failing
        self.skipping = skipping
        targets = {
            "stop_work": "stop_work",
            "confirmation": "send_confirmation",
            "subscriptions": "cancel_subscriptions",
            "other_members": "clear_other_members",
            "shared_agents": "transfer_shared_agents",
            "marketplace": "delete_marketplace",
            "files": "delete_files",
            "computers": "end_computers",
            "memory": "delete_memory",
            "posthog": "delete_posthog_person",
            "mailerlite": "forget_mailerlite_subscriber",
            "ban_record": "keep_ban_record",
            "database": "delete_rows",
            "request": "complete_request",
        }
        for name, attribute in targets.items():
            monkeypatch.setattr(routine, attribute, self._step(name))

    def _step(self, name: str):
        async def step(subject: Subject, *, dry_run: bool) -> StepReport:
            self.calls.append((name, dry_run))
            self.subjects.append(subject)
            if name == self.failing:
                raise RuntimeError("sam@example.com is down")
            if name == self.skipping:
                return StepReport(name=name, status=StepStatus.SKIPPED, note="unset")
            status = StepStatus.WOULD_DO if dry_run else StepStatus.DONE
            return StepReport(name=name, status=status, counts={"rows": 0})

        return step


@pytest.fixture(autouse=True)
def lease(monkeypatch):
    """The per-account lease, free unless a test takes it."""
    held = SimpleNamespace(
        acquire=AsyncMock(return_value=object()), release=AsyncMock()
    )
    monkeypatch.setattr(routine, "acquire_erasure_lease", held.acquire)
    monkeypatch.setattr(routine, "release_erasure_lease", held.release)
    held.keep = AsyncMock(return_value=True)
    monkeypatch.setattr(routine, "keep_erasure_lease", held.keep)
    held.beating = []

    @contextlib.asynccontextmanager
    async def renew_in_background(lock):
        held.beating.append(True)
        try:
            yield
        finally:
            held.beating[-1] = False

    monkeypatch.setattr(routine, "renew_in_background", renew_in_background)
    return held


@pytest.fixture(autouse=True)
def stops(monkeypatch):
    """Where an --apply stopped, as the page about stalled erasures reads it
    (Redis in `stops.py`), with the calls in the order they came."""
    calls = MagicMock()
    record, clear = AsyncMock(), AsyncMock()
    calls.attach_mock(record, "record")
    calls.attach_mock(clear, "clear")
    monkeypatch.setattr(routine, "record_stop", record)
    monkeypatch.setattr(routine, "clear_stop", clear)
    return SimpleNamespace(record=record, clear=clear, calls=calls)


@pytest.fixture
def unused_services(monkeypatch):
    services: list[str] = []
    monkeypatch.setattr(
        routine,
        "Settings",
        lambda: SimpleNamespace(
            config=SimpleNamespace(account_erasure_unused_services=services)
        ),
    )
    return services


@pytest.fixture
def account(monkeypatch):
    subject = Subject(
        user_id=USER_ID,
        email="sam@example.com",
        has_user_row=True,
        request_source=AccountDeletionSource.SETTINGS,
    )
    monkeypatch.setattr(routine, "load_subject", AsyncMock(return_value=subject))
    monkeypatch.setattr(
        routine, "plan_transfer", AsyncMock(return_value=TransferPlan())
    )
    monkeypatch.setattr(routine, "find_blockers", AsyncMock(return_value=[]))
    monkeypatch.setattr(routine, "claim_request", AsyncMock(return_value=REQUEST_ID))
    return subject


def test_each_erasure_step_changes_only_rows_here_or_is_named_as_not():
    """Tests clean up with `erase_account_rows` (`account_erasure.testing`),
    which runs the steps that change only this database's rows
    (`ROW_STEPS`) in the routine's order. Every other step is named here, so
    a new step fails this until it is one or the other."""
    not_row_steps = {
        "stop_work",  # the scheduler
        "confirmation",  # email
        "subscriptions",  # Stripe
        "files",  # the buckets
        "computers",  # E2B
        "memory",  # FalkorDB
        "mailerlite",
        "ban_record",  # kept on purpose
        "posthog",
        "request",  # records the erasure
    }
    names = [name for name, _ in routine.erasure_steps()]

    assert len(names) == len(set(names))
    assert set(names) == ROW_STEPS | not_row_steps
    assert not ROW_STEPS & not_row_steps


@pytest.mark.asyncio
async def test_a_dry_run_runs_every_step_as_a_dry_run(monkeypatch, account):
    steps = Steps(monkeypatch)

    report = await routine.erase_account(USER_ID)

    assert steps.calls == [(name, True) for name in STEP_NAMES]
    assert report.dry_run and not report.complete
    assert [s.status for s in report.steps] == [StepStatus.WOULD_DO] * len(STEP_NAMES)


@pytest.mark.asyncio
async def test_an_apply_runs_every_step_in_order_and_completes(monkeypatch, account):
    steps = Steps(monkeypatch)

    report = await routine.erase_account(USER_ID, dry_run=False)

    assert steps.calls == [(name, False) for name in STEP_NAMES]
    assert report.complete


@pytest.mark.asyncio
async def test_a_blocker_stops_an_apply_before_any_step(monkeypatch, account):
    steps = Steps(monkeypatch)
    blocker = Blocker(name="not_closed", count=0, resolution="x")
    monkeypatch.setattr(routine, "find_blockers", AsyncMock(return_value=[blocker]))

    with pytest.raises(AccountErasureBlocked) as raised:
        await routine.erase_account(USER_ID, dry_run=False)

    assert steps.calls == []
    assert raised.value.report.blockers == [blocker]


@pytest.mark.asyncio
async def test_a_dry_run_reports_blockers_instead_of_raising(monkeypatch, account):
    Steps(monkeypatch)
    blocker = Blocker(name="shared_orgs_without_another_owner", count=1, resolution="x")
    monkeypatch.setattr(routine, "find_blockers", AsyncMock(return_value=[blocker]))

    report = await routine.erase_account(USER_ID)

    assert report.blockers == [blocker]
    assert len(report.steps) == len(STEP_NAMES)


@pytest.mark.asyncio
async def test_a_failed_step_stops_the_apply_and_keeps_the_rows(monkeypatch, account):
    steps = Steps(monkeypatch, failing="mailerlite")

    report = await routine.erase_account(USER_ID, dry_run=False)

    ran = [name for name, _ in steps.calls]
    assert ran == STEP_NAMES[: STEP_NAMES.index("mailerlite") + 1]
    assert "database" not in ran
    # The request stays pending, for the next run to finish.
    assert "request" not in ran
    assert report.failed and not report.complete
    failed = report.steps[-1]
    assert failed.status == StepStatus.FAILED
    # The exception type only: its message carried an email.
    assert "sam@example.com" not in failed.note
    assert "RuntimeError" in failed.note


@pytest.mark.asyncio
async def test_an_apply_clears_the_last_stop_and_records_its_own(
    monkeypatch, account, stops
):
    """A claimed --apply clears the earlier run's record before its first
    step, so one that crashes leaves no step named rather than a step it got
    past, and records its own stop with the step's note, which never quotes
    the exception's message (an email here). A dry run does neither."""
    Steps(monkeypatch, failing="files")
    await routine.erase_account(USER_ID)
    assert stops.calls.mock_calls == []

    report = await routine.erase_account(USER_ID, dry_run=False)

    assert stops.calls.mock_calls == [
        call.clear(USER_ID),
        call.record(USER_ID, f"files: {report.steps[-1].note}"),
    ]
    assert "sam@example.com" not in report.steps[-1].note

    stops.calls.reset_mock()
    Steps(monkeypatch)
    await routine.erase_account(USER_ID, dry_run=False)

    assert stops.calls.mock_calls == [call.clear(USER_ID)]


@pytest.mark.asyncio
async def test_the_last_stops_record_is_cleared_before_the_first_step(
    monkeypatch, account, stops
):
    """So a run that crashes in its first step leaves no step on the page
    rather than the earlier run's."""
    steps = Steps(monkeypatch, failing=STEP_NAMES[0])
    steps_run_at_clear: list[int] = []
    stops.clear.side_effect = lambda *_: steps_run_at_clear.append(len(steps.calls))

    await routine.erase_account(USER_ID, dry_run=False)

    assert steps_run_at_clear == [0]
    assert [name for name, _ in steps.calls] == STEP_NAMES[:1]


@pytest.mark.asyncio
async def test_a_failed_step_does_not_stop_a_dry_run(monkeypatch, account):
    steps = Steps(monkeypatch, failing="files")

    report = await routine.erase_account(USER_ID)

    assert [name for name, _ in steps.calls] == STEP_NAMES
    assert report.failed


@pytest.mark.asyncio
async def test_an_apply_claims_the_request_before_any_step(monkeypatch, account):
    steps = Steps(monkeypatch)
    order: list[str] = []

    async def claim(user_id):
        order.append(f"claim {user_id}")
        assert steps.calls == []
        return REQUEST_ID

    monkeypatch.setattr(routine, "claim_request", claim)

    await routine.erase_account(USER_ID, dry_run=False)

    assert order == [f"claim {USER_ID}"]
    assert {s.request_id for s in steps.subjects} == {REQUEST_ID}


@pytest.mark.asyncio
async def test_a_dry_run_claims_nothing(monkeypatch, account):
    Steps(monkeypatch)
    claim = AsyncMock()
    monkeypatch.setattr(routine, "claim_request", claim)

    await routine.erase_account(USER_ID)

    claim.assert_not_awaited()


@pytest.mark.asyncio
async def test_a_request_that_cannot_be_claimed_runs_no_step(monkeypatch, account):
    """The owner kept the account after the dry run read it: nothing is
    deleted, and nothing reads as done."""
    monkeypatch.setattr(routine, "claim_request", AsyncMock(return_value=None))
    steps = Steps(monkeypatch)

    report = await routine.erase_account(USER_ID, dry_run=False)

    assert steps.calls == []
    assert report.not_claimed == "kept by its owner, or its 14 days are not over"
    assert not report.complete


@pytest.mark.asyncio
@pytest.mark.parametrize("email", [None, "sam@example.com"])
async def test_a_rerun_of_a_finished_erasure_repeats_only_the_posthog_delete(
    monkeypatch, account, lease, email
):
    """An event captured just before the rows went can bring the PostHog
    person back after the erasure: a rerun removes it again, under the lease,
    and leaves the request and everything else alone."""
    account.request_completed = True
    account.has_user_row = False
    account.email = email
    monkeypatch.setattr(routine, "claim_request", AsyncMock(return_value=None))
    steps = Steps(monkeypatch)

    report = await routine.erase_account(USER_ID, dry_run=False)

    assert steps.calls == [("posthog", False)]
    assert [s.status for s in report.steps] == [StepStatus.DONE]
    assert report.not_claimed == routine.ERASED_ALREADY
    assert not report.failed
    assert lease.keep.await_count == 1
    lease.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failed_repeat_of_the_posthog_delete_is_reported(monkeypatch, account):
    account.request_completed = True
    account.email = None
    monkeypatch.setattr(routine, "claim_request", AsyncMock(return_value=None))
    Steps(monkeypatch, failing="posthog")

    report = await routine.erase_account(USER_ID, dry_run=False)

    assert report.failed
    assert report.steps[-1].name == "posthog"


@pytest.mark.asyncio
async def test_every_step_sees_the_agents_that_go_to_the_placeholder(
    monkeypatch, account
):
    plan = TransferPlan(graph_ids=["g1"], listing_ids=["l1"])
    monkeypatch.setattr(routine, "plan_transfer", AsyncMock(return_value=plan))
    steps = Steps(monkeypatch)

    await routine.erase_account(USER_ID)

    assert {tuple(s.shared_graph_ids) for s in steps.subjects} == {("g1",)}
    assert {tuple(s.kept_listing_ids) for s in steps.subjects} == {("l1",)}


@pytest.mark.asyncio
async def test_a_malformed_id_runs_no_step(monkeypatch):
    """The ID check is in the preflight, so not even the work stop (which
    reaches the scheduler) sees a malformed ID."""
    bad = Subject(user_id="../everyone", request_source=AccountDeletionSource.SETTINGS)
    monkeypatch.setattr(routine, "load_subject", AsyncMock(return_value=bad))
    monkeypatch.setattr(
        routine, "plan_transfer", AsyncMock(return_value=TransferPlan())
    )
    steps = Steps(monkeypatch)

    with pytest.raises(AccountErasureBlocked) as raised:
        await routine.erase_account("../everyone", dry_run=False)

    assert steps.calls == []
    assert [b.name for b in raised.value.report.blockers] == ["invalid_account_id"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "user_id, blocker",
    [("", "invalid_account_id"), (DELETED_USER_ID, "system_account")],
)
async def test_a_refused_id_runs_no_step_even_in_a_dry_run(
    monkeypatch, user_id, blocker
):
    """An empty ID would list every user's runs, and the placeholder's
    counts mean nothing, so the dry run stops at the blocker too."""
    subject = Subject(user_id=user_id, request_source=AccountDeletionSource.SETTINGS)
    monkeypatch.setattr(routine, "load_subject", AsyncMock(return_value=subject))
    monkeypatch.setattr(
        routine, "plan_transfer", AsyncMock(return_value=TransferPlan())
    )
    steps = Steps(monkeypatch)

    report = await routine.erase_account(user_id)

    assert steps.calls == []
    assert [b.name for b in report.blockers] == [blocker]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "step", ["subscriptions", "files", "computers", "memory", "mailerlite"]
)
async def test_a_step_skipped_for_want_of_its_service_stops_before_the_rows(
    monkeypatch, account, unused_services, step
):
    """The request stays open, and the rows stay for a rerun once the setting
    is in: they hold the address MailerLite needs and the expert IDs that name
    the memory graphs."""
    steps = Steps(monkeypatch, skipping=step)

    report = await routine.erase_account(USER_ID, dry_run=False)

    ran = [name for name, _ in steps.calls]
    assert ran[-1] == step
    assert "database" not in ran and "request" not in ran
    assert report.steps[-1].status == StepStatus.FAILED
    assert "ACCOUNT_ERASURE_UNUSED_SERVICES" in report.steps[-1].note
    assert not report.complete


@pytest.mark.asyncio
async def test_the_posthog_person_goes_after_the_rows_and_before_the_request(
    monkeypatch, account, unused_services
):
    """PostHog needs only the user ID. Once the rows are gone no webhook can
    find the account to capture an event for it, so the person can't come
    back from those; a PostHog left unset still keeps the request open."""
    steps = Steps(monkeypatch, skipping="posthog")

    report = await routine.erase_account(USER_ID, dry_run=False)

    ran = [name for name, _ in steps.calls]
    assert ran.index("database") < ran.index("posthog")
    assert ran[-1] == "posthog" and "request" not in ran
    assert report.steps[-1].status == StepStatus.FAILED
    assert not report.complete


@pytest.mark.asyncio
async def test_a_service_the_stack_does_not_use_may_be_skipped(
    monkeypatch, account, unused_services
):
    unused_services.append("posthog")
    steps = Steps(monkeypatch, skipping="posthog")

    report = await routine.erase_account(USER_ID, dry_run=False)

    assert [name for name, _ in steps.calls] == STEP_NAMES
    assert report.complete


@pytest.mark.asyncio
async def test_a_dry_run_reports_a_skip_as_a_skip(
    monkeypatch, account, unused_services
):
    Steps(monkeypatch, skipping="memory")

    report = await routine.erase_account(USER_ID)

    assert len(report.steps) == len(STEP_NAMES)
    memory = next(s for s in report.steps if s.name == "memory")
    assert memory.status == StepStatus.SKIPPED


@pytest.mark.asyncio
async def test_an_account_another_run_is_erasing_is_left_alone(
    monkeypatch, account, lease
):
    lease.acquire.return_value = None
    steps = Steps(monkeypatch)
    load = AsyncMock()
    monkeypatch.setattr(routine, "load_subject", load)

    report = await routine.erase_account(USER_ID, dry_run=False)

    load.assert_not_awaited()
    assert steps.calls == []
    assert report.not_claimed == "another run is erasing it"
    lease.release.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_lease_is_released_after_an_apply_and_never_taken_by_a_dry_run(
    monkeypatch, account, lease
):
    Steps(monkeypatch, failing="files")

    await routine.erase_account(USER_ID)
    lease.acquire.assert_not_awaited()

    await routine.erase_account(USER_ID, dry_run=False)
    lease.acquire.assert_awaited_once_with(USER_ID)
    lease.release.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_heartbeat_keeps_the_lease_for_the_whole_apply(
    monkeypatch, account, lease
):
    """A step can outlast the lease's few minutes: the heartbeat renews it
    while every step runs, and stops once the erasure ends. A dry run takes
    no lease, so it has no heartbeat."""
    seen: list[bool] = []

    async def step(subject, *, dry_run):
        seen.append(bool(lease.beating) and lease.beating[-1])
        return StepReport(name="files", status=StepStatus.DONE)

    monkeypatch.setattr(routine, "erasure_steps", lambda: [("files", step)])

    await routine.erase_account(USER_ID)
    assert lease.beating == []

    await routine.erase_account(USER_ID, dry_run=False)
    assert seen == [False, True]
    assert lease.beating == [False]


@pytest.mark.asyncio
async def test_the_lease_is_renewed_before_each_step(monkeypatch, account, lease):
    steps = Steps(monkeypatch)

    await routine.erase_account(USER_ID, dry_run=False)

    assert lease.keep.await_count == len(steps.calls) == len(STEP_NAMES)


@pytest.mark.asyncio
async def test_a_lost_lease_stops_the_erasure_before_the_next_step(
    monkeypatch, account, lease, stops
):
    """A long erasure whose lease lapsed may have another run on it now, so
    it records no stop either: that run's record is the one that counts."""
    # The last answer: asked once more before a stop would be recorded.
    renewals = iter([True, True, False, False])
    lease.keep.side_effect = lambda *_: next(renewals)
    steps = Steps(monkeypatch)

    report = await routine.erase_account(USER_ID, dry_run=False)

    assert [name for name, _ in steps.calls] == STEP_NAMES[:2]
    assert report.steps[-1].name == STEP_NAMES[2]
    assert report.steps[-1].status == StepStatus.FAILED
    assert "lease" in report.steps[-1].note
    assert not report.complete
    lease.release.assert_awaited_once()
    stops.record.assert_not_called()


@pytest.mark.asyncio
async def test_a_run_that_lost_the_lease_leaves_the_last_stops_record(
    monkeypatch, account, lease, stops
):
    """A run that lost its lease before its first step (paused past the
    lease's lifetime, say) may find another run on the account by now, whose
    record of where it stopped is the one the page shows: it clears nothing,
    records nothing and runs no step."""
    lease.keep.return_value = False
    steps = Steps(monkeypatch)

    report = await routine.erase_account(USER_ID, dry_run=False)

    assert steps.calls == []
    assert "lease" in report.steps[-1].note
    stops.clear.assert_not_called()
    stops.record.assert_not_called()


@pytest.mark.asyncio
async def test_a_failed_lease_check_before_the_first_step_stops_the_run(
    monkeypatch, account, lease, stops
):
    """The check before the first step stops the run as every later one does,
    even when the next check would pass, so no run goes on with the last
    stop's record still in place."""
    renewals = iter([False, *[True] * len(STEP_NAMES)])
    lease.keep.side_effect = lambda *_: next(renewals)
    steps = Steps(monkeypatch)

    report = await routine.erase_account(USER_ID, dry_run=False)

    assert steps.calls == []
    assert report.steps[-1].name == STEP_NAMES[0]
    assert "lease" in report.steps[-1].note
    stops.clear.assert_not_called()


@pytest.mark.asyncio
async def test_a_failure_logs_no_traceback_for_steps_that_handle_the_address(
    monkeypatch, account, caplog
):
    Steps(monkeypatch, failing="mailerlite")

    with caplog.at_level("ERROR", logger=routine.logger.name):
        await routine.erase_account(USER_ID, dry_run=False)

    (record,) = caplog.records
    assert not record.exc_info
    assert "sam@example.com" not in caplog.text


@pytest.mark.asyncio
async def test_a_traced_step_logs_its_trace_as_text_without_frame_locals(
    monkeypatch, account, caplog
):
    """Sentry attaches frame locals to a record with exc_info, and the step's
    subject holds the account's address."""
    Steps(monkeypatch, failing="files")

    with caplog.at_level("ERROR", logger=routine.logger.name):
        await routine.erase_account(USER_ID, dry_run=False)

    (record,) = caplog.records
    assert not record.exc_info
    assert "Traceback" in record.getMessage()
    assert "RuntimeError" in record.getMessage()


@pytest.mark.parametrize(
    "status, step, unused, stops",
    [
        (StepStatus.WOULD_DO, "posthog", [], False),
        (StepStatus.FAILED, "ban_record", [], True),
        (StepStatus.SKIPPED, "posthog", [], True),
        (StepStatus.SKIPPED, "posthog", ["posthog"], False),
        # A skip with no service behind it is not a missing setting.
        (StepStatus.SKIPPED, "ban_record", [], False),
    ],
)
def test_a_dry_run_step_shows_whether_the_apply_would_stop_there(
    unused_services, status, step, unused, stops
):
    unused_services.extend(unused)

    assert routine.stops_an_apply(StepReport(name=step, status=status)) is stops
