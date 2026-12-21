"""Data step 1 runs again in the release with data steps 3 and 4, for what an
older server wrote while this release rolled out. A second run fills only
what is still empty: a row this release's code placed keeps its
organization, a row written without one takes the one the first run would
have given it, and the memory rows already there are kept, without an error.
Run twice, in a transaction rolled back, on the test database."""

from datetime import timedelta
from uuid import uuid4

import pytest

from backend.data.db import prisma
from backend.data.org_migration import personal_org_tenancy
from backend.util.test import SpinTestServer
from backend.util.testing import migration_sql, sql_statements

STEP_1 = "20261219130000_data_step_1"


class _Rollback(Exception):
    pass


@pytest.mark.asyncio(loop_scope="session")
async def test_data_step_1_runs_twice_and_fills_only_what_is_empty(
    server: SpinTestServer,
):
    user_id = str(uuid4())
    await prisma.user.create(
        data={"id": user_id, "email": f"{user_id}@example.invalid", "name": "R"}
    )
    personal, _ = await personal_org_tenancy(user_id)
    try:
        with pytest.raises(_Rollback):
            async with prisma.tx(timeout=timedelta(seconds=120)) as tx:
                company = await tx.organization.create(
                    data={"name": "Rerun", "slug": f"rerun-{uuid4()}"}
                )
                await tx.orgmember.create(
                    data={"orgId": company.id, "userId": user_id, "status": "ACTIVE"}
                )
                await tx.personalmemoryorganization.upsert(
                    where={"userId": user_id},
                    data={
                        "create": {"userId": user_id, "organizationId": personal},
                        "update": {},
                    },
                )
                # Written by this release's code in a team organization.
                await tx.skillhead.create(
                    data={
                        "userId": user_id,
                        "organizationId": company.id,
                        "ownerKey": f"org:{company.id}:personal",
                        "skillName": "placed",
                    }
                )
                # Written without an organization, as an older server writes.
                unplaced = await tx.skillhead.create(
                    data={"userId": user_id, "ownerKey": "personal", "skillName": "old"}
                )
                await tx.execute_raw(
                    'UPDATE "SkillHead" SET "organizationId" = NULL WHERE id = $1',
                    unplaced.id,
                )

                for _ in range(2):
                    for statement in sql_statements(migration_sql(STEP_1)):
                        await tx.execute_raw(statement)

                heads = {
                    row.skillName: row.organizationId
                    for row in await tx.skillhead.find_many(where={"userId": user_id})
                }
                # Read after both runs: the placed row kept its organization.
                assert heads == {"placed": company.id, "old": personal}
                memory = await tx.personalmemoryorganization.find_many(
                    where={"userId": user_id}
                )
                assert [row.organizationId for row in memory] == [personal]
                raise _Rollback
    finally:
        # The user first: their memory row refuses their organization's delete.
        await prisma.user.delete_many(where={"id": user_id})
        await prisma.organization.delete_many(where={"id": personal})
