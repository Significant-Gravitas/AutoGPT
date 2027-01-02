import asyncio
from datetime import date, datetime, timedelta, timezone
from unittest.mock import AsyncMock, MagicMock

import pytest
from autogpt_libs.auth.models import RequestContext
from pytest_mock import MockerFixture

from backend.copilot.briefing.models import BriefingContent, BriefingRunItem
from backend.copilot.scheduled_chats.service import PausedScheduledChat
from backend.data.activity_event import ActivityEvent
from backend.data.execution import ExecutionStatus, GraphExecutionMeta
from backend.data.execution_cost_summary import UserExecutionCostSummary
from backend.executor.scheduler import CopilotTurnJobInfo, GraphExecutionJobInfo

from . import service as home_service
from .service import (
    _get_pending_questions,
    _get_work_events,
    _without_deleted_schedules,
    build_home_dashboard,
)


def _execution() -> GraphExecutionMeta:
    # `build_home_dashboard` reads the live clock, so anchor the run to now — a
    # fixed timestamp would drop out of the 24h briefing window over time.
    ran_at = datetime.now(timezone.utc) - timedelta(minutes=5)
    return GraphExecutionMeta(
        id="exec-1",
        user_id="user-1",
        graph_id="graph-1",
        graph_version=1,
        inputs=None,
        credential_inputs=None,
        nodes_input_masks=None,
        preset_id=None,
        status=ExecutionStatus.COMPLETED,
        started_at=ran_at,
        ended_at=ran_at,
        stats=GraphExecutionMeta.Stats(activity_status="Booked the flight."),
    )


def _cost_summary() -> UserExecutionCostSummary:
    return UserExecutionCostSummary(
        total_cents=0,
        run_count=0,
        billable_run_count=0,
        failed_cost_cents=0,
        by_agent=[],
        top_runs=[],
        daily=[],
    )


@pytest.fixture(autouse=True)
def _forget_schedule_checks():
    """Each test starts with no schedule checked, answered deleted, or seen on
    an earlier Home load."""
    caches = (
        home_service._SCHEDULE_CHECKS,
        home_service._SCHEDULE_DELETIONS,
        home_service._SCHEDULE_OBSERVATIONS,
    )
    for cache in caches:
        cache.clear()
    yield
    for cache in caches:
        cache.clear()


@pytest.fixture
def home_dependencies(mocker: MockerFixture):
    mocker.patch(
        "backend.api.features.home.service.get_user_team_ids",
        AsyncMock(return_value=["team-1"]),
    )
    mocker.patch(
        "backend.api.features.home.service.is_own_personal_org",
        AsyncMock(return_value=True),
    )
    mocker.patch(
        "backend.api.features.home.service.experts_db.list_experts",
        AsyncMock(return_value=[]),
    )
    mocker.patch(
        "backend.api.features.home.service.execution_db.get_graph_executions",
        AsyncMock(return_value=[_execution()]),
    )
    mocker.patch(
        "backend.api.features.home.service.review_db.get_pending_reviews_for_user",
        AsyncMock(return_value=[]),
    )
    mocker.patch(
        "backend.api.features.home.service.get_user_cost_summary",
        AsyncMock(return_value=_cost_summary()),
    )
    mocker.patch(
        "backend.api.features.home.service.library_db.get_library_agent_refs_by_graph_ids",
        AsyncMock(return_value=[]),
    )
    mocker.patch(
        "backend.api.features.home.service.user_db.get_user_by_id",
        AsyncMock(return_value=None),
    )
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[])
    mocker.patch(
        "backend.api.features.home.service.get_scheduler_client", return_value=scheduler
    )
    credit_model = MagicMock()
    credit_model.get_credits = AsyncMock(return_value=100)
    mocker.patch(
        "backend.api.features.home.service.get_credit_model",
        AsyncMock(return_value=credit_model),
    )
    mocker.patch(
        "backend.api.features.home.service.briefing_db.get_briefing_for_date",
        AsyncMock(return_value=None),
    )
    # Keep owner-scoped Home sources on the same fake database boundary.
    mocker.patch(
        "backend.api.features.home.service.chat_db.get_sessions_with_pending_question",
        AsyncMock(return_value=[]),
    )
    mocker.patch(
        "backend.api.features.home.service.chat_db.get_session_titles",
        AsyncMock(return_value={}),
    )
    mocker.patch(
        "backend.api.features.home.service.activity_db.list_activity_events",
        AsyncMock(return_value=[]),
    )
    mocker.patch(
        "backend.api.features.home.service.scheduled_chats.list_paused_scheduled_chats",
        AsyncMock(return_value=[]),
    )


def _stored_briefing(**overrides) -> BriefingContent:
    item = BriefingRunItem(
        expert_id=None,
        expert_name=None,
        expert_avatar_url=None,
        agent_name="Inbox triage",
        graph_id="graph-1",
        execution_id="stored-run",
        library_agent_id=None,
        status="COMPLETED",
        summary="Filed the report. Nothing else was pending.",
        title="Filed the report.",
        detail="Nothing else was pending.",
        occurred_at=datetime.now(timezone.utc) - timedelta(hours=1),
        link=None,
    )
    return BriefingContent(
        generated_at=datetime.now(timezone.utc) - timedelta(minutes=30),
        timezone="UTC",
        zero_expert_fallback=True,
        run_items=[item],
        decision_items=[],
        decision_total=0,
        **overrides,
    )


def _patch_stored_briefing(mocker: MockerFixture, content: object) -> None:
    mocker.patch(
        "backend.api.features.home.service.briefing_db.get_briefing_for_date",
        AsyncMock(return_value=MagicMock(id="briefing-1", content=content)),
    )


@pytest.mark.asyncio
async def test_briefing_anchors_on_todays_persisted_row(
    mocker: MockerFixture, home_dependencies
) -> None:
    _patch_stored_briefing(mocker, _stored_briefing().model_dump(mode="json"))

    dashboard = await build_home_dashboard(user_id="user-1")

    assert dashboard.briefing.source == "persisted"
    # The stored row anchors the card; the run that finished after it is
    # appended live rather than held back until tomorrow morning.
    assert [outcome.id for outcome in dashboard.briefing.outcomes] == [
        "stored-run",
        "exec-1",
    ]
    assert dashboard.briefing.outcomes[0].title == "Filed the report."
    assert dashboard.briefing.outcomes[1].title == "Booked the flight."


@pytest.mark.asyncio
async def test_briefing_rejects_a_row_with_negative_totals(
    mocker: MockerFixture, home_dependencies
) -> None:
    """The counts drive what the card claims happened, and a stored row is
    otherwise taken as canonical — a negative total is a corrupt row, so it
    has to fail validation and drop home onto the live path."""
    corrupt = _stored_briefing().model_dump(mode="json") | {"completed_total": -3}
    _patch_stored_briefing(mocker, corrupt)

    dashboard = await build_home_dashboard(user_id="user-1")

    assert dashboard.briefing.source == "live"
    assert dashboard.briefing.outcomes[0].title == "Booked the flight."


@pytest.mark.asyncio
async def test_briefing_anchors_on_a_row_the_job_could_not_deliver(
    mocker: MockerFixture, home_dependencies
) -> None:
    """`delivered_at=None` means the content was stored but the thread post
    failed. The job redelivers that same stored content, so it is still the
    canonical story — going live here would drift from the pending message."""
    mocker.patch(
        "backend.api.features.home.service.briefing_db.get_briefing_for_date",
        AsyncMock(
            return_value=MagicMock(
                id="briefing-1",
                delivered_at=None,
                content=_stored_briefing().model_dump(mode="json"),
            )
        ),
    )

    dashboard = await build_home_dashboard(user_id="user-1")

    assert dashboard.briefing.source == "persisted"
    assert dashboard.briefing.outcomes[0].title == "Filed the report."


@pytest.mark.asyncio
async def test_briefing_falls_back_to_live_when_the_stored_row_is_malformed(
    mocker: MockerFixture, home_dependencies
) -> None:
    _patch_stored_briefing(mocker, {"unexpected": "shape"})

    dashboard = await build_home_dashboard(user_id="user-1")

    assert dashboard.briefing.source == "live"
    assert dashboard.briefing.outcomes[0].title == "Booked the flight."


@pytest.mark.asyncio
async def test_briefing_falls_back_to_live_when_the_lookup_raises(
    mocker: MockerFixture, home_dependencies
) -> None:
    """A briefing the page cannot read is not worth a 500 — /home is the
    landing page, and every other tile on it is still fine."""
    mocker.patch(
        "backend.api.features.home.service.briefing_db.get_briefing_for_date",
        AsyncMock(side_effect=Exception("database is down")),
    )

    dashboard = await build_home_dashboard(user_id="user-1")

    assert dashboard.briefing.source == "live"
    assert dashboard.briefing.outcomes[0].title == "Booked the flight."


@pytest.mark.asyncio
async def test_briefing_is_live_when_no_row_exists_yet(
    mocker: MockerFixture, home_dependencies
) -> None:
    """A user who signed up after 9am has no briefing to anchor on."""

    dashboard = await build_home_dashboard(user_id="user-1")

    assert dashboard.briefing.source == "live"
    assert [outcome.id for outcome in dashboard.briefing.outcomes] == ["exec-1"]


@pytest.mark.asyncio
async def test_briefing_date_comes_from_the_requests_own_clock(
    mocker: MockerFixture, home_dependencies
) -> None:
    """Loading the source data can cross local midnight. The row looked up has
    to be the one for the date the rest of the dashboard was composed against —
    a second clock read would fetch tomorrow's row for today's dashboard."""
    just_before_midnight = datetime(2026, 8, 10, 23, 59, 59, tzinfo=timezone.utc)
    clock = MagicMock(wraps=datetime)
    # Any read after the first lands on the next day; only one is allowed.
    clock.now.side_effect = [
        just_before_midnight,
        just_before_midnight + timedelta(seconds=2),
    ]
    mocker.patch("backend.api.features.home.service.datetime", clock)
    lookup = AsyncMock(return_value=None)
    mocker.patch(
        "backend.api.features.home.service.briefing_db.get_briefing_for_date", lookup
    )

    dashboard = await build_home_dashboard(user_id="user-1")

    assert lookup.await_args.args[1] == date(2026, 8, 10)
    assert dashboard.generated_at == just_before_midnight


@pytest.mark.asyncio
async def test_activity_summary_surfaces_when_flag_enabled(
    mocker: MockerFixture, home_dependencies
) -> None:

    dashboard = await build_home_dashboard(user_id="user-1")

    assert dashboard.briefing.outcomes[0].title == "Booked the flight."


@pytest.mark.asyncio
async def test_schedules_receive_the_selected_organization_scope(
    mocker: MockerFixture, home_dependencies
) -> None:
    # Home shows the workspace's runs, reviews and costs, so its schedules too.
    mocker.patch(
        "backend.api.features.home.service.get_user_team_ids",
        AsyncMock(return_value=["team-1"]),
    )
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[])
    mocker.patch(
        "backend.api.features.home.service.get_scheduler_client", return_value=scheduler
    )
    credit_model = MagicMock()
    credit_model.get_credits = AsyncMock(return_value=100)
    get_credit_model = mocker.patch(
        "backend.api.features.home.service.get_credit_model",
        AsyncMock(return_value=credit_model),
    )

    await build_home_dashboard(
        user_id="user-1", organization_id="org-1", ctx=_org_ctx(is_org_owner=True)
    )

    scheduler.get_execution_schedules.assert_awaited_once_with(
        user_id="user-1",
        organization_id="org-1",
        team_ids=["team-1"],
    )
    get_credit_model.assert_awaited_once_with("user-1", "org-1")


@pytest.mark.asyncio
async def test_team_organization_never_reads_a_personal_stored_briefing(
    mocker: MockerFixture, home_dependencies
) -> None:
    own = mocker.patch(
        "backend.api.features.home.service.is_own_personal_org",
        AsyncMock(return_value=False),
    )
    briefing = mocker.patch(
        "backend.api.features.home.service.briefing_db.get_briefing_for_date",
        AsyncMock(return_value=MagicMock(content=_stored_briefing())),
    )
    work = mocker.patch(
        "backend.api.features.home.service.activity_db.list_activity_events",
        AsyncMock(return_value=[]),
    )

    dashboard = await build_home_dashboard(
        user_id="user-1", organization_id="org-1", team_id="team-1"
    )

    # One check answers both the briefing and Recent work.
    own.assert_awaited_once_with("user-1", "org-1")
    briefing.assert_not_awaited()
    work.assert_not_awaited()
    assert dashboard.briefing.source == "live"


@pytest.mark.asyncio
async def test_own_personal_org_shows_its_briefing_and_work_after_one_check(
    mocker: MockerFixture, home_dependencies
) -> None:
    own = mocker.patch(
        "backend.api.features.home.service.is_own_personal_org",
        AsyncMock(return_value=True),
    )
    _patch_stored_briefing(mocker, _stored_briefing().model_dump(mode="json"))
    work = mocker.patch(
        "backend.api.features.home.service.activity_db.list_activity_events",
        AsyncMock(return_value=[]),
    )

    dashboard = await build_home_dashboard(
        user_id="user-1",
        organization_id="personal-org",
        ctx=_org_ctx(org_id="personal-org", is_org_owner=True),
    )

    own.assert_awaited_once_with("user-1", "personal-org")
    assert dashboard.briefing.source == "persisted"
    work.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_failed_workspace_check_hides_personal_items_and_keeps_the_page(
    mocker: MockerFixture, home_dependencies
) -> None:
    mocker.patch(
        "backend.api.features.home.service.is_own_personal_org",
        AsyncMock(side_effect=RuntimeError("database is down")),
    )
    briefing = mocker.patch(
        "backend.api.features.home.service.briefing_db.get_briefing_for_date",
        AsyncMock(return_value=MagicMock(content=_stored_briefing())),
    )
    work = mocker.patch(
        "backend.api.features.home.service.activity_db.list_activity_events",
        AsyncMock(return_value=[]),
    )

    dashboard = await build_home_dashboard(user_id="user-1", organization_id="org-1")

    briefing.assert_not_awaited()
    work.assert_not_awaited()
    assert dashboard.briefing.source == "live"
    assert dashboard.briefing.outcomes[0].title == "Booked the flight."


@pytest.mark.asyncio
async def test_no_organization_needs_no_workspace_check(
    mocker: MockerFixture, home_dependencies
) -> None:
    own = mocker.patch(
        "backend.api.features.home.service.is_own_personal_org",
        AsyncMock(return_value=False),
    )
    _patch_stored_briefing(mocker, _stored_briefing().model_dump(mode="json"))

    dashboard = await build_home_dashboard(user_id="user-1")

    own.assert_not_awaited()
    assert dashboard.briefing.source == "persisted"


@pytest.mark.asyncio
async def test_home_passes_exact_workspace_scope_to_roster_and_library(
    mocker: MockerFixture, home_dependencies
) -> None:
    mocker.patch(
        "backend.api.features.home.service.is_own_personal_org",
        AsyncMock(return_value=False),
    )
    experts = mocker.patch(
        "backend.api.features.home.service.experts_db.list_experts",
        AsyncMock(return_value=[]),
    )
    refs = mocker.patch(
        "backend.api.features.home.service.library_db.get_library_agent_refs_by_graph_ids",
        AsyncMock(return_value=[]),
    )

    await build_home_dashboard(
        user_id="user-1", organization_id="org-1", team_id="team-1"
    )

    experts.assert_awaited_once_with(
        "user-1",
        organization_id="org-1",
        team_id_restriction="team-1",
        team_ids=["team-1"],
    )
    refs.assert_awaited_once_with(
        "user-1",
        ["graph-1"],
        include_deleted=True,
        organization_id="org-1",
        team_id_restriction="team-1",
    )


@pytest.mark.asyncio
async def test_scheduler_and_credit_failures_degrade_instead_of_failing_the_page(
    mocker: MockerFixture, home_dependencies
) -> None:
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(side_effect=RuntimeError("scheduler"))
    mocker.patch(
        "backend.api.features.home.service.get_scheduler_client", return_value=scheduler
    )
    mocker.patch(
        "backend.api.features.home.service.get_credit_model",
        AsyncMock(side_effect=RuntimeError("credits")),
    )

    dashboard = await build_home_dashboard(user_id="user-1")

    assert dashboard.upcoming_tasks == []
    assert dashboard.schedules_unavailable is True
    assert dashboard.week.credits_balance is None
    assert dashboard.briefing.outcomes[0].title == "Booked the flight."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "refused, unavailable", [(None, False), (ConnectionError, True)]
)
async def test_upcoming_runs_are_unknown_only_when_the_scheduler_did_not_answer(
    mocker: MockerFixture,
    home_dependencies,
    refused: type[Exception] | None,
    unavailable: bool,
) -> None:
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[], side_effect=refused)
    mocker.patch(
        "backend.api.features.home.service.get_scheduler_client", return_value=scheduler
    )

    dashboard = await build_home_dashboard(user_id="user-1")

    # An answered empty list is "nothing scheduled"; no answer is "unknown".
    assert dashboard.upcoming_tasks == []
    assert dashboard.schedules_unavailable is unavailable


@pytest.mark.asyncio
async def test_a_paused_scheduled_chat_needs_attention(
    mocker: MockerFixture, home_dependencies
) -> None:
    mocker.patch(
        "backend.api.features.home.service.scheduled_chats.list_paused_scheduled_chats",
        AsyncMock(
            return_value=[
                PausedScheduledChat(
                    schedule_key="sched-1",
                    title="Discord monitor",
                    session_id="session-1",
                    reason="connection",
                    provider="discord",
                    summary="Paused: can't use Discord",
                    paused_at=datetime.now(timezone.utc),
                )
            ]
        ),
    )

    dashboard = await build_home_dashboard(user_id="user-1")

    assert [item.id for item in dashboard.attention] == ["paused-chat-sched-1"]


@pytest.mark.asyncio
async def test_a_paused_chat_shows_only_in_the_workspace_it_runs_in(
    mocker: MockerFixture, home_dependencies
) -> None:
    mocker.patch(
        "backend.api.features.home.service.get_user_team_ids",
        AsyncMock(return_value=[]),
    )
    paused = [
        PausedScheduledChat(
            schedule_key=key,
            title=key,
            session_id=None,
            reason="connection",
            provider="discord",
            summary="Paused: can't use Discord",
            paused_at=datetime.now(timezone.utc),
        )
        for key in ("routine-here", "routine-elsewhere")
    ]
    mocker.patch(
        "backend.api.features.home.service.scheduled_chats.list_paused_scheduled_chats",
        AsyncMock(return_value=paused),
    )
    job = CopilotTurnJobInfo(
        id="job-1",
        name="Discord monitor",
        next_run_time="2026-10-12T09:00:00+00:00",
        user_id="user-1",
        message="check",
        routine_id="routine-here",
        organization_id="org-1",
    )
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(return_value=[job])
    mocker.patch(
        "backend.api.features.home.service.get_scheduler_client", return_value=scheduler
    )

    dashboard = await build_home_dashboard(user_id="user-1", organization_id="org-1")

    assert "paused-chat-routine-here" in [item.id for item in dashboard.attention]
    assert "paused-chat-routine-elsewhere" not in [
        item.id for item in dashboard.attention
    ]
    scheduler.get_execution_schedules.assert_any_await(
        user_id="user-1",
        kind="copilot_turn",
        organization_id="org-1",
        team_ids=[],
        include_paused=True,
    )


@pytest.mark.asyncio
async def test_a_paused_chat_read_that_fails_costs_only_those_items(
    mocker: MockerFixture, home_dependencies
) -> None:
    mocker.patch(
        "backend.api.features.home.service.scheduled_chats.list_paused_scheduled_chats",
        AsyncMock(side_effect=RuntimeError("db")),
    )

    dashboard = await build_home_dashboard(user_id="user-1")

    assert dashboard.attention == []


class TestPendingQuestions:
    """Home reads the user's pending expert questions without a rollout gate."""

    @pytest.mark.asyncio
    async def test_reads_pending_questions_from_chat_db(
        self, mocker: MockerFixture
    ) -> None:
        get_sessions = mocker.patch(
            "backend.api.features.home.service.chat_db.get_sessions_with_pending_question",
            AsyncMock(return_value=["session-info"]),
        )

        result = await _get_pending_questions(
            user_id="user-1", organization_id="org-1", team_ids=["team-1"]
        )

        assert result == ["session-info"]
        get_sessions.assert_awaited_once_with(
            "user-1", organization_id="org-1", team_ids=["team-1"]
        )


def _org_ctx(
    *,
    org_id: str | None = "org-1",
    is_org_owner: bool = False,
    is_org_admin: bool = False,
    is_org_billing_manager: bool = False,
) -> RequestContext:
    return RequestContext(
        user_id="user-1",
        org_id=org_id,
        team_id=None,
        is_org_owner=is_org_owner,
        is_org_admin=is_org_admin,
        is_org_billing_manager=is_org_billing_manager,
        is_team_admin=False,
        is_team_billing_manager=False,
        seat_status="ACTIVE",
    )


class TestPooledOrgBalanceGate:
    """An org wallet is pooled across its members and MANAGE_BILLING gates it
    on /credits, which 403s a plain member. Home reads the same wallet, so it
    owes that member no figure — and no error either: the rest of the
    dashboard has to arrive intact."""

    @pytest.mark.parametrize(
        ("ctx", "expected_balance"),
        [
            (_org_ctx(is_org_owner=True), 100),
            (_org_ctx(is_org_billing_manager=True), 100),
            (_org_ctx(), None),
            (_org_ctx(is_org_admin=True), None),
        ],
        ids=["owner", "billing-manager", "member", "admin"],
    )
    @pytest.mark.asyncio
    async def test_only_manage_billing_reads_the_pooled_balance(
        self,
        mocker: MockerFixture,
        home_dependencies,
        ctx: RequestContext,
        expected_balance: int | None,
    ) -> None:
        credit_model = MagicMock()
        credit_model.get_credits = AsyncMock(return_value=100)
        get_credit_model = mocker.patch(
            "backend.api.features.home.service.get_credit_model",
            AsyncMock(return_value=credit_model),
        )

        dashboard = await build_home_dashboard(user_id="user-1", ctx=ctx)

        assert dashboard.week.credits_balance == expected_balance
        # Withholding the figure means never reading the wallet, not reading it
        # and dropping the answer.
        assert get_credit_model.await_count == (0 if expected_balance is None else 1)
        # Everything else on the page is owner-scoped and must survive the gate.
        assert dashboard.briefing.outcomes[0].title == "Booked the flight."

    @pytest.mark.asyncio
    async def test_a_personal_org_keeps_its_own_wallet(
        self, mocker: MockerFixture, home_dependencies
    ) -> None:
        """A personal org's one membership row is always isOwner, so the gate
        never fires there and the owner still sees their user wallet."""
        credit_model = MagicMock()
        credit_model.get_credits = AsyncMock(return_value=100)
        get_credit_model = mocker.patch(
            "backend.api.features.home.service.get_credit_model",
            AsyncMock(return_value=credit_model),
        )

        dashboard = await build_home_dashboard(
            user_id="user-1",
            ctx=_org_ctx(org_id="personal-org", is_org_owner=True),
        )

        assert dashboard.week.credits_balance == 100
        get_credit_model.assert_awaited_once_with("user-1", "personal-org")


def _file_event(event_id: str, name: str, file_id: str) -> ActivityEvent:
    return ActivityEvent(
        id=event_id,
        user_id="user-1",
        created_at=datetime(2026, 10, 23, 11, 0, tzinfo=timezone.utc),
        category="FILE",
        event_type="file.created",
        title=name,
        object_id=file_id,
    )


@pytest.mark.asyncio
async def test_recent_work_drops_files_marked_as_ottos_own(mocker: MockerFixture):
    """FILE rows logged before working-file writes stopped being logged: the
    migration marks the file, and the row is dropped through its file id."""
    sticker = _file_event("e1", "sticker-01.png", "file-sticker")
    scratchpad = _file_event("e2", "build_state.json", "file-state")
    mocker.patch(
        "backend.api.features.home.service.activity_db.list_activity_events",
        AsyncMock(return_value=[sticker, scratchpad]),
    )
    internal = mocker.patch(
        "backend.api.features.home.service.workspace_db.list_hidden_file_ids",
        AsyncMock(return_value={"file-state"}),
    )

    events = await _get_work_events(
        user_id="user-1",
        since=datetime(2026, 10, 16, tzinfo=timezone.utc),
        organization_id="org-personal",
        personal_workspace=True,
    )

    assert [event.title for event in events] == ["sticker-01.png"]
    internal.assert_awaited_once_with("user-1", ["file-sticker", "file-state"])


@pytest.mark.asyncio
async def test_recent_work_keeps_actions_when_the_file_check_fails(
    mocker: MockerFixture,
):
    action = _file_event("e1", "Airtable Create Table", "block-1").model_copy(
        update={"category": "INTEGRATION", "event_type": "integration.action"}
    )
    mocker.patch(
        "backend.api.features.home.service.activity_db.list_activity_events",
        AsyncMock(return_value=[action, _file_event("e2", "sticker-01.png", "f1")]),
    )
    mocker.patch(
        "backend.api.features.home.service.workspace_db.list_hidden_file_ids",
        AsyncMock(side_effect=RuntimeError("database unavailable")),
    )

    events = await _get_work_events(
        user_id="user-1",
        since=datetime(2026, 10, 16, tzinfo=timezone.utc),
        organization_id="org-personal",
        personal_workspace=True,
    )

    assert [event.title for event in events] == ["Airtable Create Table"]


def _schedule_event(
    schedule_id: str,
    *,
    session_id: str | None = None,
    organization_id: str | None = None,
) -> ActivityEvent:
    return ActivityEvent(
        id=f"event-{schedule_id}",
        user_id="user-1",
        created_at=datetime.now(timezone.utc) - timedelta(hours=1),
        category="SCHEDULE",
        event_type="schedule.created",
        title=f"Schedule {schedule_id}",
        schedule_id=schedule_id,
        session_id=session_id,
        organization_id=organization_id,
        # A chat's follow-up schedule runs no workflow.
        object_id=None if session_id else "graph-scheduled",
    )


def _graph_schedule(schedule_id: str, *, paused: bool = False) -> GraphExecutionJobInfo:
    return GraphExecutionJobInfo(
        id=schedule_id,
        schedule_id=schedule_id,
        name=f"Schedule {schedule_id}",
        next_run_time="" if paused else "2026-12-28T09:00:00+00:00",
        user_id="user-1",
        graph_id="graph-scheduled",
        graph_version=1,
        cron="0 9 * * *",
        input_data={},
    )


def _scheduler(mocker: MockerFixture, **kwargs) -> MagicMock:
    scheduler = MagicMock()
    scheduler.get_execution_schedules = AsyncMock(**kwargs)
    scheduler.execution_schedules_exist = AsyncMock(
        side_effect=_answer(lambda schedule_id: True)
    )
    mocker.patch(
        "backend.api.features.home.service.get_scheduler_client", return_value=scheduler
    )
    return scheduler


def _answer(exists):
    """The scheduler's answers, one per schedule asked about, by its id."""

    def answer(*, schedules: list[tuple[str, str]], user_id: str):
        return [exists(schedule_id) for schedule_id, _ in schedules]

    return answer


def _checked(scheduler: MagicMock) -> list[str]:
    [call] = scheduler.execution_schedules_exist.await_args_list
    return [schedule_id for schedule_id, _ in call.kwargs["schedules"]]


@pytest.mark.asyncio
async def test_recent_work_drops_deleted_schedules_and_keeps_paused_ones(
    mocker: MockerFixture,
):
    """#17360: deleting a schedule writes no row, so its creation row is
    checked against the schedules that still exist."""
    scheduler = _scheduler(mocker)
    scheduler.execution_schedules_exist.side_effect = _answer(
        lambda schedule_id: schedule_id != "deleted"
    )
    events = [
        _schedule_event("active"),
        _schedule_event("paused"),
        _schedule_event("deleted"),
        # A chat's own schedule stays Otto's and is left as it was.
        _schedule_event("chat", session_id="session-1"),
        _file_event("e1", "notes.md", "file-1"),
    ]

    kept = await _without_deleted_schedules(
        user_id="user-1",
        organization_id="org-1",
        events=events,
        schedules=[_graph_schedule("active")],
    )

    assert [event.id for event in kept] == [
        "event-active",
        "event-paused",
        "event-chat",
        "e1",
    ]
    # Only the rows missing from the active list are checked, in one call.
    scheduler.execution_schedules_exist.assert_awaited_once_with(
        schedules=[("paused", "graph-scheduled"), ("deleted", "graph-scheduled")],
        user_id="user-1",
    )
    scheduler.get_execution_schedules.assert_not_awaited()


@pytest.mark.asyncio
async def test_recent_work_looks_up_no_schedule_that_is_active(
    mocker: MockerFixture,
):
    scheduler = _scheduler(mocker)

    kept = await _without_deleted_schedules(
        user_id="user-1",
        organization_id=None,
        events=[_schedule_event("active")],
        schedules=[_graph_schedule("active")],
    )

    assert [event.id for event in kept] == ["event-active"]
    scheduler.execution_schedules_exist.assert_not_awaited()


@pytest.mark.asyncio
async def test_recent_work_keeps_schedules_when_the_scheduler_did_not_answer(
    mocker: MockerFixture,
):
    scheduler = _scheduler(mocker)
    events = [_schedule_event("unknown")]

    kept = await _without_deleted_schedules(
        user_id="user-1",
        organization_id=None,
        events=events,
        schedules=None,
    )

    assert kept == events
    scheduler.execution_schedules_exist.assert_not_awaited()


@pytest.mark.asyncio
async def test_recent_work_keeps_schedules_when_the_check_fails(
    mocker: MockerFixture,
):
    scheduler = _scheduler(mocker)
    scheduler.execution_schedules_exist.side_effect = RuntimeError(
        "scheduler unavailable"
    )
    events = [_schedule_event("unknown"), _schedule_event("deleted")]

    kept = await _without_deleted_schedules(
        user_id="user-1",
        organization_id=None,
        events=events,
        schedules=[],
    )

    assert kept == events


@pytest.mark.asyncio
async def test_recent_work_keeps_schedules_when_the_check_times_out(
    mocker: MockerFixture,
):
    mocker.patch.object(
        home_service.settings.config, "schedule_read_timeout_seconds", 0.05
    )
    scheduler = _scheduler(mocker)
    never = asyncio.Event()

    async def slow(**_) -> list[bool]:
        await never.wait()
        return [False, False]

    scheduler.execution_schedules_exist.side_effect = slow
    events = [_schedule_event("slow"), _schedule_event("deleted")]

    kept = await _without_deleted_schedules(
        user_id="user-1",
        organization_id=None,
        events=events,
        schedules=[],
    )

    assert kept == events


@pytest.mark.asyncio
async def test_recent_work_keeps_schedules_when_an_answer_is_missing(
    mocker: MockerFixture,
):
    """Answers are matched to schedules by position, so a short reply can't
    be trusted for any of them."""
    scheduler = _scheduler(mocker)
    scheduler.execution_schedules_exist.side_effect = None
    scheduler.execution_schedules_exist.return_value = [False]
    events = [_schedule_event("first"), _schedule_event("second")]

    kept = await _without_deleted_schedules(
        user_id="user-1",
        organization_id=None,
        events=events,
        schedules=[],
    )

    assert kept == events


@pytest.mark.asyncio
async def test_recent_work_keeps_a_schedule_the_scheduler_cannot_read(
    mocker: MockerFixture,
):
    """A stored job whose data no longer parses is not a deleted one."""
    scheduler = _scheduler(mocker)
    scheduler.execution_schedules_exist.side_effect = _answer(
        lambda schedule_id: None if schedule_id == "unreadable" else False
    )
    events = [_schedule_event("unreadable"), _schedule_event("deleted")]

    kept = await _without_deleted_schedules(
        user_id="user-1",
        organization_id=None,
        events=events,
        schedules=[],
    )

    assert [event.id for event in kept] == ["event-unreadable"]


@pytest.mark.asyncio
async def test_recent_work_caps_the_schedule_lookups(mocker: MockerFixture):
    scheduler = _scheduler(mocker)
    events = [_schedule_event(f"deleted-{index:02}") for index in range(25)]
    scheduler.execution_schedules_exist.side_effect = _answer(lambda _: False)

    kept = await _without_deleted_schedules(
        user_id="user-1",
        organization_id=None,
        events=events,
        schedules=[],
    )

    assert len(_checked(scheduler)) == 20
    # The rows past the cap are kept, unchecked.
    assert [event.id for event in kept] == [
        f"event-deleted-{index:02}" for index in range(20, 25)
    ]


@pytest.mark.asyncio
async def test_recent_work_reaches_a_deleted_row_behind_the_newest_paused_ones(
    mocker: MockerFixture,
):
    """Paused schedules are missing from Home's active read on every load.
    Twenty newer paused rows must not take every lookup each time, leaving an
    older deleted row unchecked for good: the rows checked before go last."""
    scheduler = _scheduler(mocker)
    events = [_schedule_event(f"paused-{index:02}") for index in range(20)]
    events.append(_schedule_event("deleted"))
    scheduler.execution_schedules_exist.side_effect = _answer(
        lambda schedule_id: schedule_id != "deleted"
    )

    async def load() -> list[ActivityEvent]:
        return await _without_deleted_schedules(
            user_id="user-1",
            organization_id=None,
            events=events,
            schedules=[],
        )

    first = await load()
    second = await load()

    [first_call, second_call] = scheduler.execution_schedules_exist.await_args_list
    assert [key for key, _ in first_call.kwargs["schedules"]] == [
        f"paused-{index:02}" for index in range(20)
    ]
    assert "event-deleted" in [event.id for event in first]
    # The row never checked leads; the paused rows follow, oldest check first.
    assert [key for key, _ in second_call.kwargs["schedules"]] == ["deleted"] + [
        f"paused-{index:02}" for index in range(19)
    ]
    assert [event.id for event in second] == [
        f"event-paused-{index:02}" for index in range(20)
    ]


@pytest.mark.asyncio
async def test_recent_work_rotates_the_lookups_through_every_missing_row(
    mocker: MockerFixture,
):
    """With more paused rows than lookups, each load checks the rows waiting
    longest, so every row's turn comes round."""
    scheduler = _scheduler(mocker)
    events = [_schedule_event(f"paused-{index:02}") for index in range(25)]

    for _ in range(3):
        await _without_deleted_schedules(
            user_id="user-1",
            organization_id=None,
            events=events,
            schedules=[],
        )

    calls = [
        [key for key, _ in call.kwargs["schedules"]]
        for call in scheduler.execution_schedules_exist.await_args_list
    ]
    names = [f"paused-{index:02}" for index in range(25)]
    assert calls == [
        names[:20],
        names[20:] + names[:15],
        names[15:20] + names[20:] + names[:10],
    ]


@pytest.mark.asyncio
async def test_recent_work_rotates_past_rows_the_scheduler_cannot_read(
    mocker: MockerFixture,
):
    """An unreadable row is kept, but it has had its turn like a paused one."""
    scheduler = _scheduler(mocker)
    events = [_schedule_event(f"unreadable-{index:02}") for index in range(20)]
    events.append(_schedule_event("deleted"))
    scheduler.execution_schedules_exist.side_effect = _answer(
        lambda schedule_id: False if schedule_id == "deleted" else None
    )

    for _ in range(2):
        kept = await _without_deleted_schedules(
            user_id="user-1",
            organization_id=None,
            events=events,
            schedules=[],
        )

    assert "event-deleted" not in [event.id for event in kept]
    assert len(kept) == 20


@pytest.mark.parametrize("count", [21, 25])
@pytest.mark.asyncio
async def test_recent_work_reaches_the_oldest_of_more_deleted_rows_than_lookups(
    mocker: MockerFixture, count: int
):
    """A deleted schedule's activity row is read again on every load. A row
    answered deleted has had its turn too, so the newest twenty deleted rows
    can't take every lookup for good: the second load reaches the oldest,
    and the rows confirmed deleted on the first stay hidden."""
    scheduler = _scheduler(mocker)
    names = [f"deleted-{index:02}" for index in range(count)]
    events = [_schedule_event(name) for name in names]
    scheduler.execution_schedules_exist.side_effect = _answer(lambda _: False)

    async def load() -> list[ActivityEvent]:
        return await _without_deleted_schedules(
            user_id="user-1",
            organization_id=None,
            events=events,
            schedules=[],
        )

    first = await load()
    second = await load()

    [first_call, second_call] = scheduler.execution_schedules_exist.await_args_list
    assert [key for key, _ in first_call.kwargs["schedules"]] == names[:20]
    assert [event.id for event in first] == [f"event-{name}" for name in names[20:]]
    # The rows never checked lead, then the deleted ones, oldest check first.
    assert [key for key, _ in second_call.kwargs["schedules"]] == (
        names[20:] + names[: 40 - count]
    )
    # The oldest are gone, and so are the rows confirmed deleted on the first
    # load whose lookup this one spent elsewhere: none reappears.
    assert second == []


@pytest.mark.asyncio
async def test_recent_work_keeps_confirmed_deleted_rows_hidden_across_loads(
    mocker: MockerFixture,
):
    """#17360: a row answered deleted stays hidden on every later load, even
    when the lookups rotate past it or the scheduler can't be reached."""
    scheduler = _scheduler(mocker)
    names = [f"deleted-{index:02}" for index in range(25)]
    events = [_schedule_event(name) for name in names]
    scheduler.execution_schedules_exist.side_effect = _answer(lambda _: False)

    async def load() -> list[ActivityEvent]:
        return await _without_deleted_schedules(
            user_id="user-1",
            organization_id=None,
            events=events,
            schedules=[],
        )

    first = await load()
    assert [event.id for event in first] == [f"event-{name}" for name in names[20:]]
    for _ in range(3):
        assert await load() == []
    # The scheduler going away records nothing, and hides no row less.
    scheduler.execution_schedules_exist.side_effect = RuntimeError("unavailable")
    assert await load() == []
    calls = [
        [key for key, _ in call.kwargs["schedules"]]
        for call in scheduler.execution_schedules_exist.await_args_list
    ]
    # Every row is still checked in turn: the rows not yet confirmed lead.
    assert calls[1] == names[20:] + names[:15]
    assert set(names) <= {
        schedule_id for (_, schedule_id, _) in home_service._SCHEDULE_DELETIONS
    }


@pytest.mark.asyncio
async def test_recent_work_shows_a_recreated_schedule_again(mocker: MockerFixture):
    """A schedule answered deleted and then recreated under its id is back in
    the active list: its row shows again and the deletion is forgotten."""
    scheduler = _scheduler(mocker)
    scheduler.execution_schedules_exist.side_effect = _answer(lambda _: False)
    events = [_schedule_event("recreated"), _schedule_event("deleted")]

    first = await _without_deleted_schedules(
        user_id="user-1", organization_id=None, events=events, schedules=[]
    )
    assert first == []
    assert ("user-1", "recreated", "graph-scheduled") in (
        home_service._SCHEDULE_DELETIONS
    )

    second = await _without_deleted_schedules(
        user_id="user-1",
        organization_id=None,
        events=events,
        schedules=[_graph_schedule("recreated")],
    )

    assert [event.id for event in second] == ["event-recreated"]
    assert ("user-1", "recreated", "graph-scheduled") not in (
        home_service._SCHEDULE_DELETIONS
    )
    assert ("user-1", "deleted", "graph-scheduled") in (
        home_service._SCHEDULE_DELETIONS
    )


@pytest.mark.asyncio
async def test_recent_work_shows_a_confirmed_deleted_row_a_later_check_finds(
    mocker: MockerFixture,
):
    """A row answered deleted is checked again when a lookup is spare; an
    answer that it is stored (recreated paused) or unreadable shows it."""
    scheduler = _scheduler(mocker)
    events = [_schedule_event("paused"), _schedule_event("unreadable")]
    scheduler.execution_schedules_exist.side_effect = _answer(lambda _: False)
    await _without_deleted_schedules(
        user_id="user-1", organization_id=None, events=events, schedules=[]
    )

    scheduler.execution_schedules_exist.side_effect = _answer(
        lambda schedule_id: True if schedule_id == "paused" else None
    )
    kept = await _without_deleted_schedules(
        user_id="user-1", organization_id=None, events=events, schedules=[]
    )

    assert [event.id for event in kept] == ["event-paused", "event-unreadable"]
    assert not home_service._SCHEDULE_DELETIONS


@pytest.mark.asyncio
async def test_recent_work_does_not_count_a_failed_check_as_a_turn(
    mocker: MockerFixture,
):
    """A call that got no answer checked nothing, so the same rows go first
    again on the next load."""
    scheduler = _scheduler(mocker)
    events = [_schedule_event(f"paused-{index:02}") for index in range(25)]
    scheduler.execution_schedules_exist.side_effect = [
        RuntimeError("scheduler unavailable"),
        _answer(lambda _: True)(
            schedules=[
                (f"paused-{index:02}", "graph-scheduled") for index in range(20)
            ],
            user_id="user-1",
        ),
    ]

    for _ in range(2):
        await _without_deleted_schedules(
            user_id="user-1",
            organization_id=None,
            events=events,
            schedules=[],
        )

    [first, second] = [
        [key for key, _ in call.kwargs["schedules"]]
        for call in scheduler.execution_schedules_exist.await_args_list
    ]
    assert first == second == [f"paused-{index:02}" for index in range(20)]


@pytest.mark.asyncio
async def test_recent_work_checks_the_newest_schedules_first(mocker: MockerFixture):
    """Events arrive newest-first; the capped lookups go to the newest rows,
    not to the smallest schedule IDs."""
    scheduler = _scheduler(mocker)
    # Newest first, with the newest rows carrying the largest IDs.
    events = [_schedule_event(f"deleted-{index:02}") for index in reversed(range(25))]
    scheduler.execution_schedules_exist.side_effect = _answer(lambda _: False)

    kept = await _without_deleted_schedules(
        user_id="user-1",
        organization_id=None,
        events=events,
        schedules=[],
    )

    assert _checked(scheduler) == [
        f"deleted-{index:02}" for index in reversed(range(5, 25))
    ]
    assert [event.id for event in kept] == [
        f"event-deleted-{index:02}" for index in reversed(range(5))
    ]


@pytest.mark.asyncio
async def test_recent_work_leaves_schedules_from_other_workspaces(
    mocker: MockerFixture,
):
    """This Home's schedule read can't see another workspace's schedules, so
    their absence from it says nothing."""
    scheduler = _scheduler(mocker)
    events = [_schedule_event("elsewhere", organization_id="org-2")]

    kept = await _without_deleted_schedules(
        user_id="user-1",
        organization_id="org-1",
        events=events,
        schedules=[],
    )

    assert kept == events
    scheduler.execution_schedules_exist.assert_not_awaited()


@pytest.mark.asyncio
async def test_home_names_a_scheduled_workflow_from_the_library(
    mocker: MockerFixture, home_dependencies
):
    mocker.patch(
        "backend.api.features.home.service.activity_db.list_activity_events",
        AsyncMock(return_value=[_schedule_event("sched-1")]),
    )
    _scheduler(mocker, return_value=[_graph_schedule("sched-1")])
    refs = mocker.patch(
        "backend.api.features.home.service.library_db.get_library_agent_refs_by_graph_ids",
        AsyncMock(return_value=[]),
    )

    dashboard = await build_home_dashboard(user_id="user-1")

    # The run's workflow and the schedule's, so the schedule's group is named.
    assert sorted(refs.await_args.args[1]) == ["graph-1", "graph-scheduled"]
    [group] = [g for g in dashboard.recent_work.groups if g.schedule_count]
    assert group.actor.kind == "workflow"


@pytest.mark.asyncio
async def test_deletion_only_filters_events_in_the_checked_workspace(
    mocker: MockerFixture,
):
    scheduler = _scheduler(mocker)
    scheduler.execution_schedules_exist.side_effect = _answer(lambda _: False)
    local = _schedule_event("shared", organization_id="org-1")
    elsewhere = _schedule_event("shared", organization_id="org-2")

    kept = await _without_deleted_schedules(
        user_id="user-1",
        organization_id="org-1",
        events=[local, elsewhere],
        schedules=[],
    )

    assert kept == [elsewhere]
    scheduler.execution_schedules_exist.assert_awaited_once_with(
        schedules=[("shared", "graph-scheduled")], user_id="user-1"
    )


@pytest.mark.asyncio
async def test_a_reused_schedule_id_does_not_retain_the_old_workflow(
    mocker: MockerFixture,
):
    scheduler = _scheduler(mocker)
    scheduler.execution_schedules_exist.side_effect = _answer(lambda _: False)
    previous = _schedule_event("shared").model_copy(
        update={"object_id": "deleted-graph"}
    )
    current = _schedule_event("shared")

    kept = await _without_deleted_schedules(
        user_id="user-1",
        organization_id=None,
        events=[current, previous],
        schedules=[_graph_schedule("shared")],
    )

    assert kept == [current]
    scheduler.execution_schedules_exist.assert_awaited_once_with(
        schedules=[("shared", "deleted-graph")], user_id="user-1"
    )


@pytest.mark.asyncio
async def test_recent_work_matches_the_schedule_id_when_the_job_id_differs(
    mocker: MockerFixture,
):
    scheduler = _scheduler(mocker)
    job = _graph_schedule("active").model_copy(update={"id": "job-1"})
    event = _schedule_event("active", organization_id="org-1")

    kept = await _without_deleted_schedules(
        user_id="user-1", organization_id="org-1", events=[event], schedules=[job]
    )

    assert kept == [event]
    scheduler.execution_schedules_exist.assert_not_awaited()


@pytest.mark.asyncio
async def test_personal_home_credits_only_its_own_workspaces_schedules(
    mocker: MockerFixture, home_dependencies
):
    """The activity log is the user's across workspaces, but Home links a
    workflow to this workspace's installation, so a schedule made in a team
    workspace stays Otto's instead of pointing at the personal copy."""
    mocker.patch(
        "backend.api.features.home.service.is_own_personal_org",
        AsyncMock(return_value=True),
    )
    elsewhere = _schedule_event("team-sched", organization_id="org-team")
    mocker.patch(
        "backend.api.features.home.service.activity_db.list_activity_events",
        AsyncMock(
            return_value=[
                _schedule_event("sched-1", organization_id="org-1"),
                elsewhere,
            ]
        ),
    )
    scheduler = _scheduler(mocker, return_value=[_graph_schedule("sched-1")])
    refs = mocker.patch(
        "backend.api.features.home.service.library_db.get_library_agent_refs_by_graph_ids",
        AsyncMock(return_value=[]),
    )

    dashboard = await build_home_dashboard(user_id="user-1", organization_id="org-1")

    scheduler.execution_schedules_exist.assert_not_awaited()
    groups = {
        group.actor.kind: [item.id for item in group.items]
        for group in dashboard.recent_work.groups
        if group.items
    }
    assert groups["workflow"] == ["event-sched-1"]
    assert groups["autopilot"] == ["event-team-sched"]
    assert refs.await_args.kwargs["organization_id"] == "org-1"


@pytest.mark.asyncio
async def test_home_drops_a_deleted_schedule_from_recent_work(
    mocker: MockerFixture, home_dependencies
):
    """#17360 end to end: a schedule deleted since it was made leaves Recent
    work, while a paused one, missing from the active list too, stays."""
    mocker.patch(
        "backend.api.features.home.service.activity_db.list_activity_events",
        AsyncMock(return_value=[_schedule_event("paused"), _schedule_event("deleted")]),
    )
    scheduler = _scheduler(mocker, return_value=[])
    scheduler.execution_schedules_exist.side_effect = _answer(
        lambda schedule_id: schedule_id != "deleted"
    )

    dashboard = await build_home_dashboard(user_id="user-1")

    items = [item.id for group in dashboard.recent_work.groups for item in group.items]
    assert "event-paused" in items
    assert "event-deleted" not in items
    assert sorted(_checked(scheduler)) == ["deleted", "paused"]


@pytest.mark.asyncio
async def test_home_checks_schedules_without_waiting_on_other_cards(
    mocker: MockerFixture, home_dependencies
):
    """The deleted-schedule check needs only the activity rows and the
    schedule list, so a slow read for another card doesn't hold it back."""
    mocker.patch(
        "backend.api.features.home.service.activity_db.list_activity_events",
        AsyncMock(return_value=[_schedule_event("deleted")]),
    )
    checked = asyncio.Event()
    scheduler = _scheduler(mocker, return_value=[])

    async def exists(*, schedules, user_id):
        checked.set()
        return [False for _ in schedules]

    scheduler.execution_schedules_exist.side_effect = exists

    async def slow_user(_user_id):
        # Answers only once the check has started; were the check waiting on
        # this read, the deadline would fail the test instead of hanging it.
        await asyncio.wait_for(checked.wait(), timeout=5)
        return None

    mocker.patch(
        "backend.api.features.home.service.user_db.get_user_by_id",
        AsyncMock(side_effect=slow_user),
    )

    dashboard = await build_home_dashboard(user_id="user-1")

    items = [item.id for group in dashboard.recent_work.groups for item in group.items]
    assert "event-deleted" not in items


def _deleted_at(schedule_id: str) -> tuple[str, str, str]:
    return ("user-1", schedule_id, "graph-scheduled")


@pytest.mark.asyncio
async def test_recent_work_keeps_deletion_evidence_for_the_activity_window(
    mocker: MockerFixture,
):
    """A deleted schedule's creation row is read for as long as Recent work
    looks back, so the evidence lasts as long: past an hour, a failed lookup
    still finds the row hidden."""
    now = [0.0]
    ttl = home_service._SCHEDULE_DELETIONS.ttl
    assert ttl == home_service.RECENT_WORK_WINDOW.total_seconds()
    mocker.patch.object(
        home_service,
        "_SCHEDULE_DELETIONS",
        home_service.TTLCache(maxsize=10_000, ttl=ttl, timer=lambda: now[0]),
    )
    scheduler = _scheduler(mocker)
    scheduler.execution_schedules_exist.side_effect = _answer(lambda _: False)
    events = [_schedule_event("deleted")]

    async def load() -> list[ActivityEvent]:
        return await _without_deleted_schedules(
            user_id="user-1", organization_id=None, events=events, schedules=[]
        )

    assert await load() == []
    scheduler.execution_schedules_exist.side_effect = RuntimeError("unavailable")
    # Well past the old hour, and up to the end of the window, it stays hidden.
    for elapsed in (2 * 60 * 60, ttl - 1):
        now[0] = elapsed
        assert await load() == []
    # Once the window has passed, so has the row the evidence was for; the
    # evidence is gone, and a failed lookup proves nothing.
    now[0] = ttl
    assert _deleted_at("deleted") not in home_service._SCHEDULE_DELETIONS
    assert await load() == events


@pytest.mark.asyncio
async def test_recent_work_ignores_a_lookup_answered_after_a_newer_one(
    mocker: MockerFixture,
):
    """Overlapping Home loads can finish out of order: an older load's
    "deleted" answer arriving after a newer load found the schedule stored
    must not hide the row again."""
    scheduler = _scheduler(mocker)
    older_may_answer = asyncio.Event()
    older_asked = asyncio.Event()

    async def older(**_) -> list[bool]:
        older_asked.set()
        await older_may_answer.wait()
        return [False]

    async def newer(**_) -> list[bool]:
        return [True]

    answers = iter([older, newer])

    async def in_turn(**kwargs) -> list[bool]:
        return await next(answers)(**kwargs)

    scheduler.execution_schedules_exist.side_effect = in_turn
    events = [_schedule_event("paused")]

    async def load() -> list[ActivityEvent]:
        return await _without_deleted_schedules(
            user_id="user-1", organization_id=None, events=events, schedules=[]
        )

    older_load = asyncio.create_task(load())
    await older_asked.wait()
    assert await load() == events
    older_may_answer.set()
    await older_load
    assert _deleted_at("paused") not in home_service._SCHEDULE_DELETIONS

    scheduler.execution_schedules_exist.side_effect = RuntimeError("unavailable")
    assert await load() == events


@pytest.mark.asyncio
async def test_recent_work_ignores_a_lookup_answered_after_the_active_list_saw_it(
    mocker: MockerFixture,
):
    """A newer load that sees the schedule active settles it: an older
    load's "deleted" answer arriving afterwards records nothing."""
    scheduler = _scheduler(mocker)
    older_may_answer = asyncio.Event()
    older_asked = asyncio.Event()

    async def older(**_) -> list[bool]:
        older_asked.set()
        await older_may_answer.wait()
        return [False]

    scheduler.execution_schedules_exist.side_effect = older
    events = [_schedule_event("recreated")]

    older_load = asyncio.create_task(
        _without_deleted_schedules(
            user_id="user-1", organization_id=None, events=events, schedules=[]
        )
    )
    await older_asked.wait()
    assert (
        await _without_deleted_schedules(
            user_id="user-1",
            organization_id=None,
            events=events,
            schedules=[_graph_schedule("recreated")],
        )
        == events
    )
    older_may_answer.set()
    await older_load
    assert _deleted_at("recreated") not in home_service._SCHEDULE_DELETIONS

    scheduler.execution_schedules_exist.side_effect = RuntimeError("unavailable")
    assert (
        await _without_deleted_schedules(
            user_id="user-1", organization_id=None, events=events, schedules=[]
        )
        == events
    )


@pytest.mark.asyncio
async def test_recent_work_applies_deletion_evidence_when_the_schedule_read_fails(
    mocker: MockerFixture,
):
    """A schedule read that fails starts no lookup, but a row confirmed
    deleted earlier stays hidden; rows without evidence, and another
    workspace's rows, stay as they were."""
    scheduler = _scheduler(mocker)
    scheduler.execution_schedules_exist.side_effect = _answer(lambda _: False)
    await _without_deleted_schedules(
        user_id="user-1",
        organization_id="org-1",
        events=[_schedule_event("deleted")],
        schedules=[],
    )
    scheduler.execution_schedules_exist.reset_mock()
    events = [
        _schedule_event("deleted"),
        _schedule_event("unknown"),
        _schedule_event("deleted", organization_id="org-2"),
        _schedule_event("chat", session_id="session-1"),
    ]

    kept = await _without_deleted_schedules(
        user_id="user-1", organization_id="org-1", events=events, schedules=None
    )

    assert kept == events[1:]
    scheduler.execution_schedules_exist.assert_not_awaited()
    assert _deleted_at("unknown") not in home_service._SCHEDULE_CHECKS


@pytest.mark.asyncio
async def test_recent_work_rotates_confirmed_deleted_rows_with_the_rest(
    mocker: MockerFixture,
):
    """A row answered deleted takes its turn by check age like any other: it
    stays hidden whether or not it is checked, and when its id has been
    reused for a paused schedule, the check shows it again."""
    scheduler = _scheduler(mocker)
    names = ["reused"] + [f"paused-{index:02}" for index in range(20)]
    events = [_schedule_event(name) for name in names]
    scheduler.execution_schedules_exist.side_effect = _answer(
        lambda schedule_id: schedule_id != "reused"
    )

    async def load() -> list[ActivityEvent]:
        return await _without_deleted_schedules(
            user_id="user-1", organization_id=None, events=events, schedules=[]
        )

    first = await load()
    assert "event-reused" not in [event.id for event in first]
    # Now stored again, paused, under the same id.
    scheduler.execution_schedules_exist.side_effect = _answer(lambda _: True)
    second = await load()

    [_, second_call] = scheduler.execution_schedules_exist.await_args_list
    # The row never checked leads, then the oldest check: the deleted row.
    assert [key for key, _ in second_call.kwargs["schedules"]] == [
        "paused-19",
        "reused",
    ] + [f"paused-{index:02}" for index in range(18)]
    assert [event.id for event in second] == [f"event-{name}" for name in names]
    assert not home_service._SCHEDULE_DELETIONS


@pytest.mark.asyncio
async def test_recent_work_shows_a_replacement_created_after_the_deletion(
    mocker: MockerFixture,
):
    """Evidence speaks for the schedule it was confirmed for: a replacement
    created under the same id afterwards shows, before any check reaches it,
    while the old creation row stays hidden."""
    scheduler = _scheduler(mocker)
    original = _schedule_event("reused")
    scheduler.execution_schedules_exist.side_effect = _answer(lambda _: False)
    assert (
        await _without_deleted_schedules(
            user_id="user-1", organization_id=None, events=[original], schedules=[]
        )
        == []
    )
    confirmed_at = home_service._SCHEDULE_DELETIONS[_deleted_at("reused")]
    replacement = original.model_copy(
        update={
            "id": "event-replacement",
            "created_at": confirmed_at + timedelta(seconds=1),
        }
    )
    scheduler.execution_schedules_exist.side_effect = RuntimeError("unavailable")

    kept = await _without_deleted_schedules(
        user_id="user-1",
        organization_id=None,
        events=[replacement, original],
        schedules=[],
    )

    assert [event.id for event in kept] == ["event-replacement"]
    assert _deleted_at("reused") in home_service._SCHEDULE_DELETIONS
