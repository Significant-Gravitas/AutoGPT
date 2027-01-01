"""Who ``GET /api/credits/transactions`` names, end to end through the real app
and Postgres: whoever gave an organization credits only while they are in it,
and whoever worked in it also once they left.
"""

import uuid
from typing import Any

import httpx
import pytest
from prisma.enums import CreditTransactionType

from backend.api.request_path.conftest import Account, Accounts
from backend.data import credit
from backend.data.db import prisma
from backend.util.json import SafeJson

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture(autouse=True)
def organizations_and_credits_on(
    monkeypatch: pytest.MonkeyPatch, no_schedules: None
) -> None:
    monkeypatch.setenv("FORCE_FLAG_SHOW_ORG_SETTINGS", "true")
    monkeypatch.setattr(credit.settings.config, "enable_credit", True)


async def test_credits_name_their_giver_only_while_a_member_and_work_its_doer_always(
    api: httpx.AsyncClient, accounts: Accounts
) -> None:
    owner = await _named(accounts, "Olive Owner")
    member = await _named(accounts, "Mia Member")
    leaver = await _named(accounts, "Lou Leaver")
    outsider = await _named(accounts, "Pat Platform")
    org_id, general = await accounts.team_org(owner)
    for person in (member, leaver):
        await accounts.join(person, org_id, general)
    given, used = CreditTransactionType.GRANT, CreditTransactionType.USAGE
    try:
        for person, amount, kind in (
            (outsider, 1000, given),
            (member, 2000, given),
            (leaver, 3000, given),
            (leaver, -40, used),
        ):
            await _add_row(org_id, person, amount, kind)
        assert await _names(api, owner, org_id, general) == {
            1000: None,
            2000: "Mia Member",
            3000: "Lou Leaver",
            -40: "Lou Leaver",
        }

        removed = await api.delete(
            f"/api/orgs/{org_id}/members/{leaver.user_id}",
            headers=owner.headers(org_id, general),
        )
        assert removed.status_code == 204, removed.text
        assert await _names(api, owner, org_id, general) == {
            1000: None,
            2000: "Mia Member",
            3000: None,
            -40: "Lou Leaver",
        }
    finally:
        await prisma.orgcredittransaction.delete_many(where={"orgId": org_id})


async def _named(accounts: Accounts, name: str) -> Account:
    person = await accounts.personal()
    await prisma.user.update(where={"id": person.user_id}, data={"name": name})
    return person


async def _add_row(
    org_id: str, person: Account, amount: int, kind: CreditTransactionType
) -> None:
    metadata: dict[str, Any] = {"graph_exec_id": str(uuid.uuid4())}
    await prisma.orgcredittransaction.create(
        data={
            "orgId": org_id,
            "transactionKey": f"charge-{uuid.uuid4()}",
            "initiatedByUserId": person.user_id,
            "amount": amount,
            "type": kind,
            "metadata": SafeJson(
                metadata if kind == CreditTransactionType.USAGE else {}
            ),
        }
    )


async def _names(
    api: httpx.AsyncClient, reader: Account, org_id: str, team_id: str
) -> dict[int, str | None]:
    listed = await api.get(
        "/api/credits/transactions", headers=reader.headers(org_id, team_id)
    )
    assert listed.status_code == 200, listed.text
    return {
        charge["amount"]: charge["initiated_by_name"]
        for charge in listed.json()["transactions"]
    }
