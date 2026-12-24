"""A finalize's ``revisions`` across a deploy: a notification service that
sends them to a database manager from before them is answered as before,
since an exposed method's body model ignores what it doesn't know
(`backend.util.service.AppService`). The other direction, a service from
before them calling a database manager that takes them, is pinned against
Postgres (`finalize_revisions_db_test`)."""

from datetime import datetime, timezone

import pytest

from backend.data.alerts import _still_these_revisions
from backend.data.checked_writes_test_support import served
from backend.data.db_manager import DatabaseManager, DatabaseManagerAsyncClient
from backend.data.notifications import NotificationScope
from backend.data.scoped_writes_test import AnotherProcess
from backend.util.service import expose

NOW = datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc)

_finalized: list[tuple[str, list[str]]] = []


async def finalize_alert_delivery(
    user_id: str,
    condition_ids: list[str],
    authorization_scopes: list[NotificationScope],
    delivered_at: datetime,
) -> None:
    """The alert finalize as a database manager from before revisions
    serves it."""
    _finalized.append(("alert", condition_ids))


async def finalize_briefing_delivery(
    user_id: str,
    condition_ids: list[str],
    authorization_scopes: list[NotificationScope],
    delivered_at: datetime,
    scheduled_for: datetime,
) -> None:
    """The briefing finalize as a database manager from before revisions
    serves it."""
    _finalized.append(("briefing", condition_ids))


class _ManagerFromBeforeRevisions(DatabaseManager):
    finalize_alert_delivery = expose(finalize_alert_delivery)
    finalize_briefing_delivery = expose(finalize_briefing_delivery)


async def test_a_database_manager_from_before_revisions_ignores_them(
    monkeypatch: pytest.MonkeyPatch,
):
    _finalized.clear()
    transport = AnotherProcess(_ManagerFromBeforeRevisions().build_fastapi_app())

    async with served(monkeypatch, DatabaseManagerAsyncClient, transport) as client:
        await client.finalize_alert_delivery(
            "user-1", ["c-1"], [NotificationScope()], NOW, revisions={"c-1": NOW}
        )
        await client.finalize_briefing_delivery(
            "user-1", ["c-2"], [NotificationScope()], NOW, NOW, revisions={"c-2": NOW}
        )

    assert {"answers": transport.statuses, "finalized": _finalized} == {
        "answers": [200, 200],
        "finalized": [("alert", ["c-1"]), ("briefing", ["c-2"])],
    }


def test_a_condition_given_no_revision_is_matched_by_its_id_alone():
    """No builder leaves one out, but one would still be finalized, as with
    no revisions at all, rather than never."""
    assert _still_these_revisions(["c-1", "c-2"], {"c-1": NOW}) == {
        "OR": [{"id": "c-1", "updatedAt": NOW}, {"id": "c-2"}]
    }
