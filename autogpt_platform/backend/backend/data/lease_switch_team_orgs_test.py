"""Under ``team_orgs``, each caller names the orgs its lease covers, so the
lease on a team org's work is held and the lease on a personal org's isn't
(`backend.data.lease_policy`).

Each test runs one caller's work on a replica that can route leases, in a team
org and in a personal org, and checks which of the leases it took were held.
A team org's lease not held would let a member's removal from that team go
ahead without waiting for the work. A personal org's lease held would be
refused by a replica with no address to route it by, the case ``team_orgs``
exists for. So a caller that names the wrong org fails its team-org case, and
one that names none, which holds the lease (`holds_lease`), fails its
personal-org case. An OWNER grant's run names none on purpose and is held in
both. The leases are taken for real by the database manager code in this
process, against the membership tables; what the work does besides is stood in
for.
"""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from prisma.enums import BriefingFrequency, NotificationType
from prisma.models import AgentGraph, Profile, StoreListing, StoreListingVersion

from backend.api.features.orgs.db import create_org, get_user_default_team
from backend.copilot.model import ChatSession
from backend.copilot.tools.run_agent import RunAgentTool
from backend.data import db_manager, lease_holder
from backend.data.db import prisma
from backend.data.execution import ExecutionContext, NodeExecutionEntry
from backend.data.lease_mode import is_unheld
from backend.data.notifications import NotificationScope
from backend.executor import manager
from backend.notifications import alerts, briefing, briefing_runner, notifications
from backend.notifications import tenancy as notification_tenancy
from backend.notifications.notifications import NotificationManager
from backend.util.settings import LiveLeaseMode

pytestmark = [
    pytest.mark.integration,
    pytest.mark.asyncio(loop_scope="session"),
    pytest.mark.usefixtures("server", "team_org_leases_held"),
]

NOW = datetime(2026, 12, 11, 7, 0, tzinfo=timezone.utc)
RUN_AGENT = "backend.copilot.tools.run_agent"


@pytest.fixture
def team_org_leases_held(monkeypatch, set_live_leases) -> None:
    """``team_orgs``, on a replica with an address to route leases by."""
    monkeypatch.setattr(lease_holder, "_refusing_leases", False)
    set_live_leases(LiveLeaseMode.TEAM_ORGS)


@pytest.mark.parametrize("run_in", ["team_org", "personal_org"])
async def test_a_run_on_an_owner_grant_holds_its_attachment_lease(
    mocker, monkeypatch, run_in: str
) -> None:
    """An OWNER grant is in a team org, whatever org the run is in."""
    owner_id, team_org_id, team_id = await _team_org("grant-run")
    consumer_id = f"grant-consumer-{uuid4()}"
    await prisma.user.create(
        data={"id": consumer_id, "email": f"{consumer_id}@example.com"}
    )
    org_id, team = (
        (team_org_id, team_id)
        if run_in == "team_org"
        else await get_user_default_team(consumer_id)
    )
    acquire = mocker.spy(db_manager, "acquire_agent_graph_attachment_lease")
    release = mocker.spy(db_manager, "release_agent_graph_attachment_lease")
    monkeypatch.setattr(manager, "get_db_async_client", lambda: db_manager)
    monkeypatch.setattr(manager, "_revalidate_owner_credentials", AsyncMock())
    monkeypatch.setattr(manager, "_execute_node_authorized", _one_output)
    entry = NodeExecutionEntry(
        user_id=consumer_id,
        graph_exec_id=str(uuid4()),
        graph_id=str(uuid4()),
        graph_version=1,
        node_exec_id=str(uuid4()),
        node_id=str(uuid4()),
        block_id=str(uuid4()),
        inputs={},
        execution_context=ExecutionContext(
            organization_id=org_id,
            team_id=team,
            credentials_owner_id=owner_id,
            credentials_grant_id=str(uuid4()),
        ),
    )

    outputs = [
        output async for output in manager.execute_node(MagicMock(), entry, MagicMock())
    ]

    assert outputs == [("result", "done")]
    assert _held(acquire)
    assert release.spy_return is True


@pytest.mark.parametrize(
    ("team_org_is", "held"), [("workflow", True), ("chat", True), (None, False)]
)
async def test_scheduling_a_workflow_holds_its_attachment_lease_in_a_team_org(
    mocker, team_org_is: str | None, held: bool
) -> None:
    """Otto names the workflow's org and the chat's: the lease is held when
    either is a team org, and not when both are personal."""
    user_id, team_org_id, team_id = await _team_org("schedule")
    personal_org_id, personal_team_id = await get_user_default_team(user_id)
    workflow_org_id = team_org_id if team_org_is == "workflow" else personal_org_id
    chat_org_id, chat_team_id = (
        (team_org_id, team_id)
        if team_org_is == "chat"
        else (personal_org_id, personal_team_id)
    )
    session = ChatSession.new(
        user_id, dry_run=False, organization_id=chat_org_id, team_id=chat_team_id
    )
    acquire = mocker.spy(db_manager, "acquire_agent_graph_attachment_lease")
    scheduler = MagicMock(
        get_execution_schedules=AsyncMock(return_value=[]),
        add_execution_schedule=AsyncMock(side_effect=_Scheduled()),
    )
    library_agent = MagicMock(graph_id="graph", graph_version=1)

    with (
        patch(
            f"{RUN_AGENT}.get_or_create_library_agent",
            AsyncMock(return_value=library_agent),
        ),
        patch(f"{RUN_AGENT}.emit_tool_display_name"),
        patch(f"{RUN_AGENT}.get_scheduler_client", return_value=scheduler),
        pytest.raises(_Scheduled),
    ):
        await RunAgentTool()._schedule_agent(
            user_id,
            session,
            MagicMock(id=str(uuid4()), version=1, organization_id=workflow_org_id),
            {},
            {},
            "Morning check",
            "0 9 * * *",
            "UTC",
        )

    scheduler.add_execution_schedule.assert_awaited_once()
    assert _held(acquire) is held


@pytest.mark.parametrize("org_kind", ["team", "personal"])
@pytest.mark.parametrize("send", ["briefing", "alert_email"])
async def test_a_notification_holds_its_leases_in_a_team_org(
    mocker, send: str, org_kind: str
) -> None:
    """A briefing, or an alert email, about a run and an alert condition: its
    lease on the user's scopes, its source workflows and its conditions, held
    in a team org and not in a personal one."""
    user_id, org_id, team_id = await _account(f"lease-{send}", org_kind)
    scope = NotificationScope(organization_id=org_id, team_id=team_id)
    scopes = mocker.spy(db_manager, "acquire_live_resource_scopes_lease")
    attachment = mocker.spy(db_manager, "acquire_agent_graph_attachment_lease")
    conditions = mocker.spy(db_manager, "acquire_alert_condition_delivery_lease")
    db = SimpleNamespace(
        get_briefing_candidate=AsyncMock(
            return_value=SimpleNamespace(
                briefing_frequency=BriefingFrequency.DAILY, timezone="UTC"
            )
        ),
        get_briefing_resource_scopes=AsyncMock(return_value=[scope]),
        get_briefing_alert_condition_scopes=AsyncMock(return_value=[]),
        get_user_notification_preference=AsyncMock(
            return_value=SimpleNamespace(alerts_enabled=True)
        ),
        get_pending_alert_condition_scopes=AsyncMock(return_value=[scope]),
        resolve_alert_conditions_for_scopes=AsyncMock(),
        get_alert_condition_source_graph_ids=AsyncMock(return_value=[str(uuid4())]),
        get_stale_alert_condition_ids=AsyncMock(return_value=[]),
        finalize_briefing_delivery=AsyncMock(),
        finalize_alert_delivery=AsyncMock(),
    )
    deliver = AsyncMock(return_value=True)

    async def built(user_id: str, *args):
        return SimpleNamespace(
            data=MagicMock(),
            attention_condition_ids=[str(uuid4())],
            condition_ids=[str(uuid4())],
            authorization_scopes=args[-1],
        )

    with (
        patch.object(briefing_runner, "_db", lambda: db),
        patch.object(briefing, "build_briefing", side_effect=built),
        patch.object(briefing, "briefing_event", return_value=MagicMock()),
        patch.object(alerts, "build_alert_email", side_effect=built),
        patch.object(alerts, "alert_event", return_value=MagicMock()),
        # The briefing service has no Prisma connection: its scopes lease goes
        # to the database manager, here this process.
        patch.object(
            notification_tenancy,
            "get_database_manager_async_client",
            lambda **_: db_manager,
        ),
    ):
        if send == "briefing":
            await briefing_runner._build_and_send_briefing(
                user_id, NOW, f"briefing-{uuid4()}", deliver
            )
        else:
            await briefing_runner._flush_user_alerts(
                user_id, f"alerts-{uuid4()}", deliver
            )

    deliver.assert_awaited_once()
    held = org_kind == "team"
    assert _scopes_held(scopes) is held
    assert _held(attachment) is held
    assert _held(conditions) is held


@pytest.mark.parametrize("org_kind", ["team", "personal"])
async def test_a_verdict_holds_its_leases_in_a_team_org(
    mocker, monkeypatch, org_kind: str
) -> None:
    """A review verdict on a listing of an org's workflow: its lease on the
    user's scope, the workflow and the listing version, held in a team org
    and not in a personal one."""
    user_id, org_id, team_id = await _account("lease-verdict", org_kind)
    graph_id, version_id = await _listing_version(user_id, org_id)
    scopes = mocker.spy(db_manager, "acquire_live_resource_scopes_lease")
    attachment = mocker.spy(db_manager, "acquire_agent_graph_attachment_lease")
    version = mocker.spy(db_manager, "acquire_store_listing_version_delivery_lease")
    event = SimpleNamespace(
        type=NotificationType.VERDICT,
        user_id=user_id,
        authorization_scopes=[
            NotificationScope(organization_id=org_id, team_id=team_id)
        ],
        source_store_listing_version_id=version_id,
        expected_store_listing_status="APPROVED",
        expected_store_listing_reviewed_at=NOW,
    )
    sources = SimpleNamespace(
        get_verdict_notification_source_graph_id=AsyncMock(return_value=graph_id),
        is_verdict_notification_source_live=AsyncMock(return_value=True),
    )
    notification_manager = NotificationManager()
    deliver = AsyncMock(return_value=True)
    monkeypatch.setattr(
        notifications.settings.config, "enable_user_notifications", True
    )

    with (
        patch.object(notification_manager, "_parse_message", return_value=event),
        patch.object(notification_manager, "_deliver_user_notification", deliver),
        patch.object(
            notifications, "get_database_manager_async_client", lambda **_: sources
        ),
        patch.object(
            notification_tenancy,
            "get_database_manager_async_client",
            lambda **_: db_manager,
        ),
    ):
        assert await notification_manager._process_user_notification("verdict")

    deliver.assert_awaited_once()
    held = org_kind == "team"
    assert _scopes_held(scopes) is held
    assert _held(attachment) is held
    assert _held(version) is held


class _Scheduled(Exception):
    """The schedule was asked for, with the workflow attached under its lease."""


async def _one_output(*_args, **_kwargs):
    yield "result", "done"


def _held(acquire: MagicMock) -> bool:
    """Whether the one lease *acquire* was asked for is held."""
    assert acquire.call_count == 1
    return not is_unheld(acquire.spy_return)


def _scopes_held(acquire: MagicMock) -> bool:
    """`_held` for the multi-scope acquire, which returns its lease's id with
    the scopes the lease covers."""
    assert acquire.call_count == 1
    lease_id, _ = acquire.spy_return
    return not is_unheld(lease_id)


async def _account(prefix: str, org_kind: str) -> tuple[str, str, str]:
    """A new user, the org their work is in and its default team: a team org
    they own (*org_kind* "team"), or their personal org."""
    if org_kind == "team":
        return await _team_org(prefix)
    user_id = f"{prefix}-{uuid4()}"
    await prisma.user.create(data={"id": user_id, "email": f"{user_id}@example.com"})
    org_id, team_id = await get_user_default_team(user_id)
    assert org_id is not None and team_id is not None
    return user_id, org_id, team_id


async def _team_org(prefix: str) -> tuple[str, str, str]:
    """A new team org's owner, the org and its default team."""
    owner_id = f"{prefix}-owner-{uuid4()}"
    await prisma.user.create(data={"id": owner_id, "email": f"{owner_id}@example.com"})
    org = await create_org(prefix, f"{prefix}-{uuid4()}", owner_id)
    team = await prisma.team.find_first(where={"orgId": org.id, "isDefault": True})
    assert team is not None
    return owner_id, org.id, team.id


async def _listing_version(user_id: str, org_id: str) -> tuple[str, str]:
    """A workflow in *org_id* and a version of its store listing, listed by
    *user_id*."""
    await Profile.prisma().create(
        data={
            "userId": user_id,
            "name": "Lister",
            "username": f"lease-lister-{uuid4().hex[:12]}",
            "description": "",
            "links": [],
        }
    )
    graph = await AgentGraph.prisma().create(
        data={
            "userId": user_id,
            "createdByUserId": user_id,
            "name": "Reviewed",
            "organizationId": org_id,
        }
    )
    listing = await StoreListing.prisma().create(
        data={
            "slug": f"lease-verdict-{uuid4().hex}",
            "agentGraphId": graph.id,
            "owningUserId": user_id,
            "owningOrgId": org_id,
        }
    )
    version = await StoreListingVersion.prisma().create(
        data={
            "storeListingId": listing.id,
            "organizationId": org_id,
            "agentGraphId": graph.id,
            "agentGraphVersion": graph.version,
            "name": "Reviewed",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
        }
    )
    return graph.id, version.id
