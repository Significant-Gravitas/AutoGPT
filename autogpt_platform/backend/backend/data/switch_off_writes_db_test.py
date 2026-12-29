"""A run's writes once its org is switched off, against Postgres, through the
database manager's own app and the retrying client the executor uses.

A switch-off stops what starts next (`backend.api.org_rollout.
background_start_allowed`), never a run under way: the run's checked writes
and its close-out writes land as before, and none of them reads the rollout.
Membership still decides each checked write (`backend.data.scoped_writes`),
whatever the rollout says."""

from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import pytest
import pytest_asyncio
from prisma.enums import OrgMemberStatus
from prisma.models import OrgBalance, OrgCreditTransaction

from backend.api import org_rollout
from backend.api.features.orgs import rollout
from backend.api.request_path.conftest import Account, Accounts
from backend.data import credit, org_access
from backend.data.acting_for import acting_for
from backend.data.checked_spend_db_test import SPEND
from backend.data.checked_writes_test_support import database_manager
from backend.data.db import prisma
from backend.data.org_credit import get_org_credits
from backend.data.scoped_writes import ScopedWriteRefused

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest_asyncio.fixture(loop_scope="session")
async def accounts() -> AsyncIterator[Accounts]:
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    made = Accounts()
    try:
        yield made
    finally:
        try:
            await made.clean_up()
        finally:
            if connected_here:
                await prisma.disconnect()


@pytest.fixture(autouse=True)
def credits_on(monkeypatch: pytest.MonkeyPatch) -> None:
    # A spend is free where credits are off.
    monkeypatch.setattr(credit.settings.config, "enable_credit", True)


@pytest.fixture
def rollout_reads(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Every read of the rollout, wherever it would be asked from, answering
    no: a write that asked would be refused."""
    reads = AsyncMock(return_value=False)

    async def answer(user_id: str) -> tuple[bool, bool]:
        return await reads(user_id), True

    monkeypatch.setattr(rollout, "org_collaboration_enabled", reads)
    monkeypatch.setattr(rollout, "has_org_access", reads)
    monkeypatch.setattr(org_rollout, "org_collaboration_enabled", reads)
    monkeypatch.setattr(org_rollout, "org_collaboration_answer", answer)
    monkeypatch.setattr(org_access, "has_org_access", reads)
    return reads


async def _org_with_a_member(accounts: Accounts) -> tuple[Account, str, str]:
    owner, member = await accounts.personal(), await accounts.personal()
    org_id, team_id = await accounts.team_org(owner)
    await accounts.join(member, org_id, team_id)
    await OrgBalance.prisma().upsert(
        where={"orgId": org_id},
        data={
            "create": {"orgId": org_id, "balance": 1000},
            "update": {"balance": 1000},
        },
    )
    return member, org_id, team_id


async def _clean_up_the_ledger(org_id: str) -> None:
    await OrgCreditTransaction.prisma().delete_many(where={"orgId": org_id})
    await OrgBalance.prisma().delete_many(where={"orgId": org_id})


async def test_a_runs_writes_after_its_org_is_switched_off_land_and_read_no_rollout(
    accounts: Accounts,
    monkeypatch: pytest.MonkeyPatch,
    rollout_reads: AsyncMock,
):
    """The org was on and is now off, and the member has organizations no
    other way. Their run, under way, is charged for its next node in a call
    that names its scope, and refunded in one that names none, as a
    close-out: both land, and neither asks the rollout."""
    member, org_id, team_id = await _org_with_a_member(accounts)
    await prisma.organizationaccess.create(
        data={"organizationId": org_id, "grantedByUserId": member.user_id}
    )
    await prisma.organizationaccess.delete_many(where={"organizationId": org_id})
    try:
        async with database_manager(monkeypatch) as (client, transport):
            with acting_for(member.user_id, org_id, team_id, "execute"):
                charged = await client.spend_org_credits(
                    org_id=org_id,
                    user_id=member.user_id,
                    cost=100,
                    metadata=SPEND,
                    team_id=team_id,
                )
            refunded = await client.spend_org_credits(
                org_id=org_id,
                user_id=member.user_id,
                cost=-50,
                metadata=SPEND,
                team_id=team_id,
            )

        assert {
            "answers": transport.statuses,
            "after the charge": charged,
            "after the refund": refunded,
            "rollout reads": rollout_reads.await_count,
        } == {
            "answers": [200, 200],
            "after the charge": 900,
            "after the refund": 950,
            "rollout reads": 0,
        }
    finally:
        await _clean_up_the_ledger(org_id)


async def test_a_removed_member_with_their_own_grant_is_still_refused_per_write(
    accounts: Accounts, monkeypatch: pytest.MonkeyPatch
):
    """Their own grant lets them use organizations, so a start would pass
    the gate; the write itself is checked against their membership, which
    is gone, and refused with nothing debited."""
    member, org_id, team_id = await _org_with_a_member(accounts)
    await prisma.orgaccessgrant.create(
        data={"userId": member.user_id, "grantedByUserId": member.user_id}
    )
    await prisma.orgmember.update(
        where={"orgId_userId": {"orgId": org_id, "userId": member.user_id}},
        data={"status": OrgMemberStatus.SUSPENDED},
    )
    try:
        async with database_manager(monkeypatch) as (client, transport):
            with pytest.raises(ScopedWriteRefused):
                with acting_for(member.user_id, org_id, team_id, "execute"):
                    await client.spend_org_credits(
                        org_id=org_id,
                        user_id=member.user_id,
                        cost=100,
                        metadata=SPEND,
                        team_id=team_id,
                    )

        assert (transport.statuses, await get_org_credits(org_id)) == ([403], 1000)
    finally:
        await _clean_up_the_ledger(org_id)
