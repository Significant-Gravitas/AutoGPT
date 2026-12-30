"""Giving one's own connection to a team needs the organization's plan, as adding one to
the team does, through the real app and Postgres. Without one the connection stays its
person's."""

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from pydantic import SecretStr

from backend.api.request_path.conftest import Accounts
from backend.data.db import prisma
from backend.data.model import APIKeyCredentials
from backend.data.org_plan import forget_org_plan
from backend.integrations.creds_manager import IntegrationCredentialsManager

pytestmark = pytest.mark.asyncio(loop_scope="session")

ACTIVE: dict[str, Any] = {"planTier": "BUSINESS", "status": "active", "seats": 6}


@pytest.mark.parametrize(
    ("plan", "allowed"),
    [
        (ACTIVE, True),
        ({**ACTIVE, "endsAt": datetime.now(UTC) - timedelta(days=30)}, False),
        ({**ACTIVE, "status": "canceled"}, False),
        (None, False),
    ],
    ids=["active", "ended", "canceled", "none"],
)
async def test_giving_a_connection_needs_a_plan_as_adding_one_does(
    api: httpx.AsyncClient,
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    real_entitlement: None,
    set_platform_payment: Callable[[bool], None],
    plan: dict[str, Any] | None,
    allowed: bool,
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    set_platform_payment(True)
    owner = await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    # A plan of the person's own counts for nothing in the organization.
    await prisma.user.update(
        where={"id": owner.user_id}, data={"subscriptionTier": "BUSINESS"}
    )
    if plan is not None:
        await prisma.organizationsubscription.create(
            data={"organizationId": org_id, **plan}
        )
    forget_org_plan(org_id)
    own = _key()
    manager = IntegrationCredentialsManager().scoped(org_id)
    await manager.create(owner.user_id, own)
    headers = owner.headers(org_id, team_id)

    given = await api.post(
        f"/api/integrations/credentials/{own.id}/give",
        json={"team_id": team_id},
        headers=headers,
    )

    row = await prisma.integrationcredential.find_unique_or_raise(where={"id": own.id})
    if allowed:
        assert given.status_code == 200, given.text
        assert (str(row.ownerType), row.teamId) == ("TEAM", team_id)
        return
    assert (str(row.ownerType), row.teamId) == ("USER", None)
    added = await api.post(
        "/api/integrations/openai/shared-credentials",
        json={
            "team_id": team_id,
            "credentials": {**_key().model_dump(mode="json"), "api_key": "sk-other"},
        },
        headers=headers,
    )
    assert given.status_code == added.status_code == 402
    assert given.json()["detail"] == added.json()["detail"]


def _key() -> APIKeyCredentials:
    return APIKeyCredentials(
        provider="openai", title="Mine", api_key=SecretStr("sk-mine")
    )
