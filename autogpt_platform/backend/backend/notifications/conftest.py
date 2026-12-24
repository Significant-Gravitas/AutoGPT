"""Shared fixtures for the notification service's tests.

The important one is `db_client`. Everything this service reads or writes goes
through the DatabaseManager RPC, so that client is the boundary these tests
should mock — and mocking it is what keeps them honest.

The suite previously mocked `User.prisma()` directly. That looked equivalent
and was not: it meant the tests supplied a working database to a process that
has no connection to one, so a hundred-plus green tests sat on top of a service
whose scheduled passes failed on every single tick. Mocking here instead means
a module that reaches past the RPC fails its test rather than passing it.
"""

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from prisma.enums import (
    BriefingFrequency,
    NotificationType,
    SubmissionStatus,
    SubscriptionTier,
)

from backend.data.alerts import MaturedAlertPage
from backend.data.notifications import NotificationPreference, NotificationScope
from backend.data.product_mail_audience import ProductMailStanding
from backend.notifications import notifications as delivery
from backend.notifications import trial as trial_notices

NOW = datetime(2026, 8, 3, 7, 30, tzinfo=timezone.utc)


@pytest.fixture(scope="session")
def server() -> None:
    """The notification suite is pure logic; it needs no live stack."""
    return None


def make_db_client(**overrides) -> SimpleNamespace:
    """A stand-in `DatabaseManagerAsyncClient`.

    Defaults are the empty/no-op answer for every method the notification
    service calls, so a test overrides only what it is actually about. Passing
    an unknown name is deliberately allowed — a new RPC method should not
    require touching every test that predates it.
    """
    client = SimpleNamespace(
        # Preferences and users
        # The whole model, not just the fields one test happened to read:
        # the consumer gates on `daily_limit` and `wants_notification` reads
        # the frequency and the verdict switch, so a partial stub turns a real
        # regression into an AttributeError somewhere unrelated.
        get_user_notification_preference=AsyncMock(
            return_value=NotificationPreference(
                user_id="user-1",
                email="sam@example.com",
                briefing_frequency=BriefingFrequency.WEEKLY,
                alerts_enabled=True,
                store_verdicts_enabled=True,
                daily_limit=3,
            )
        ),
        get_user_by_id=AsyncMock(return_value=None),
        is_marketing_opted_out=AsyncMock(return_value=False),
        get_user_email_verification=AsyncMock(return_value=True),
        # A paying account, so product mail is inside the audience unless a
        # test says otherwise.
        get_product_mail_standing=AsyncMock(
            return_value=ProductMailStanding(
                email="sam@example.com",
                subscription_tier=SubscriptionTier.PRO,
                subscription_ended_at=None,
                trial_ends_at=None,
            )
        ),
        # Alert conditions
        get_users_with_matured_alerts=AsyncMock(
            return_value=MaturedAlertPage(user_ids=[], exhausted=True)
        ),
        get_pending_alert_conditions=AsyncMock(return_value=[]),
        get_pending_alert_condition_scopes=AsyncMock(return_value=[]),
        get_briefing_alert_condition_scopes=AsyncMock(return_value=[]),
        resolve_alert_conditions_for_scopes=AsyncMock(),
        count_alerts_sent_since=AsyncMock(return_value=0),
        finalize_alert_delivery=AsyncMock(),
        finalize_briefing_delivery=AsyncMock(),
        get_alert_condition_source_graph_ids=AsyncMock(return_value=[]),
        alert_condition_sources_are_live=AsyncMock(return_value=True),
        get_stale_alert_condition_ids=AsyncMock(return_value=[]),
        resolve_alert_conditions_by_ids=AsyncMock(),
        mark_alert_conditions_deferred=AsyncMock(),
        get_briefing_alert_conditions=AsyncMock(return_value=[]),
        raise_alert_condition=AsyncMock(),
        resolve_alert_condition=AsyncMock(return_value=True),
        # Briefing assembly
        get_agent_period_stats=AsyncMock(return_value=[]),
        get_top_scored_runs=AsyncMock(return_value=[]),
        count_active_agents=AsyncMock(return_value=0),
        get_briefing_credit_balance=AsyncMock(return_value=0.0),
        get_briefing_resource_scopes=AsyncMock(return_value=[]),
        get_briefing_candidates=AsyncMock(return_value=[]),
        get_briefing_candidate=AsyncMock(return_value=None),
        get_graph_execution=AsyncMock(return_value=None),
        # A verdict's reviewed source, still the revision it was raised for
        get_verdict_notification_source_graph_id=AsyncMock(return_value="graph-1"),
        is_verdict_notification_source_live=AsyncMock(return_value=True),
    )
    for name, value in overrides.items():
        setattr(client, name, value)
    return client


def user_event(notification_type: NotificationType, **fields) -> SimpleNamespace:
    """A queued user notification as the consumer parses it: a personal one
    (no organization's access gates it) and, for a verdict, the reviewed
    revision it was raised for."""
    event = SimpleNamespace(
        id="event-1",
        type=notification_type,
        user_id="user-1",
        data=MagicMock(),
        authorization_scopes=[NotificationScope()],
        source_store_listing_version_id="version-1",
        expected_store_listing_status=SubmissionStatus.APPROVED,
        expected_store_listing_reviewed_at=NOW,
    )
    for name, value in fields.items():
        setattr(event, name, value)
    return event


@pytest.fixture
def db_client() -> SimpleNamespace:
    return make_db_client()


@pytest.fixture(autouse=True)
def audience_consent(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The audience consumer re-reads the opt-out before every MailerLite
    write. Opted in unless a test says otherwise, so the suites about what
    MailerLite receives need no database; set `is_marketing_opted_out` on the
    returned client to change it."""
    client = make_db_client()
    monkeypatch.setattr(
        delivery, "get_database_manager_async_client", lambda **_: client
    )
    return client


@pytest.fixture(autouse=True)
def stored_marketing_consent(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """The trial events Meta is sent read the account's cookie marketing
    answer through the database manager (`trial._marketing_consent_properties`).
    None stored unless a test says otherwise, so no test reaches for the RPC;
    set the returned mock's return value or side effect to change it."""
    read = AsyncMock(return_value=None)
    monkeypatch.setattr(
        trial_notices,
        "cookie_consent_db",
        lambda: SimpleNamespace(get_cookie_marketing_consent=read),
    )
    return read


@pytest.fixture(autouse=True)
def lifecycle_resync(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """A group join asks the database manager for one more lifecycle sync
    (`lifecycle_audience.resync_after_group_change`). Stubbed so no test
    reaches for the RPC; assert on the returned mock to check the request."""
    from backend.notifications import lifecycle_audience

    request = AsyncMock()
    monkeypatch.setattr(
        lifecycle_audience,
        "posthog_lifecycle_db",
        lambda: SimpleNamespace(request_posthog_lifecycle_sync=request),
    )
    return request
