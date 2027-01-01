"""What a live alert says can change without telling anyone again."""

import uuid

import pytest
from prisma.enums import AlertCause, AlertConditionStatus
from prisma.models import AlertCondition

from backend.data.alerts import raise_alert_condition, update_alert_data
from backend.data.user import get_or_create_user
from backend.util.test import SpinTestServer

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.mark.parametrize(
    "status, says",
    [
        (AlertConditionStatus.PENDING, "new"),
        (AlertConditionStatus.SENT, "new"),
        (AlertConditionStatus.DEFERRED, "new"),
        (AlertConditionStatus.RESOLVED, "old"),
    ],
)
async def test_only_what_it_says_changes_and_only_while_it_lives(
    server: SpinTestServer, status: AlertConditionStatus, says: str
):
    owner = str(uuid.uuid4())
    await get_or_create_user({"sub": owner, "email": f"{owner}@example.com"})
    try:
        for key in ("this", "another"):
            await raise_alert_condition(
                owner, AlertCause.SCHEDULE_SKIPPED, key, {"cta_path": "old"}
            )
        await AlertCondition.prisma().update_many(
            where={"userId": owner}, data={"status": status}
        )

        await update_alert_data(owner, "this", {"cta_path": "new"})

        kept = await AlertCondition.prisma().find_many(
            where={"userId": owner}, order={"causeKey": "desc"}
        )
        assert [(row.causeKey, row.data, row.status) for row in kept] == [
            ("this", {"cta_path": says}, status),
            ("another", {"cta_path": "old"}, status),
        ]
    finally:
        await AlertCondition.prisma().delete_many(where={"userId": owner})
