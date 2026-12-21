from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
import pytest_asyncio
from prisma import Prisma

from backend.data.db import prisma
from backend.util.testing import (
    migration_sql,
    moved_migration_sql,
    sql_statements,
    without_commits,
)

pytestmark = pytest.mark.asyncio

# The backfill of the two retired migrations, which the later steps now hold:
# the fills in data step 1, the skill files' move in data step 2 and the owner
# keys in 20261222120100 and 20261222120101: the merge with the heads' and
# suppressions' keys, then the other four tables' keys in batches, which
# commit between them and so run whole here, without their COMMITs.
_BACKFILL = sql_statements(
    moved_migration_sql(
        "20261016173000_private_experts_skills_org",
        "20261219130000_data_step_1",
        "20261219140000_data_step_2",
        "20261222120100_skill_owner_keys_merge",
    )
) + sql_statements(
    moved_migration_sql(
        "20261016173500_skill_submission_org", "20261219130000_data_step_1"
    )
)
_OWNER_KEYS_REWRITE = without_commits(
    migration_sql("20261222120101_skill_owner_keys_rewrite")
)


class _Rollback(Exception):
    pass


@pytest_asyncio.fixture
async def migration_db():
    # The client is shared with the rest of the session: leave it as found.
    connected_here = not prisma.is_connected()
    if connected_here:
        await prisma.connect()
    try:
        with pytest.raises(_Rollback):
            async with prisma.tx(timeout=timedelta(seconds=30)) as tx:
                yield tx
                raise _Rollback
    finally:
        if connected_here:
            await prisma.disconnect()


@pytest.mark.parametrize(
    "other_membership", ["foreign", "deleted", "newer", "tied", "foreign_only"]
)
async def test_backfills_choose_original_owned_personal_org(
    migration_db, other_membership
):
    db = migration_db
    user = str(uuid4())
    await db.user.create(data={"id": user, "email": f"{user}@example.invalid"})
    wrong_org, _ = await _membership(db, user, other_membership, preferred=False)
    expected_org, expected_team = (
        await _membership(db, user, "original", preferred=True)
        if other_membership != "foreign_only"
        else (None, None)
    )
    file_id = await _legacy_resources(db, user)

    await _apply_backfill(db)

    for table in (
        "Expert",
        "ExpertPod",
        "SkillHead",
        "SkillVersion",
        "SkillLearningSource",
        "SkillLearningReview",
        "SkillSuppression",
        "SkillUseEvent",
        "SkillListing",
    ):
        owner = (
            "ownerUserId"
            if table == "Expert"
            else "owningUserId" if table == "SkillListing" else "userId"
        )
        rows = await db.query_raw(
            f'SELECT "organizationId" FROM "{table}" WHERE "{owner}" = $1', user
        )
        assert len(rows) == 1
        assert rows[0]["organizationId"] == expected_org, table
        assert rows[0]["organizationId"] != wrong_org, table

    file = await db.userworkspacefile.find_unique(where={"id": file_id})
    assert file is not None
    assert (file.organizationId, file.teamId) == (expected_org, expected_team)
    assert file.isUserGlobalConfig == (expected_org is None)
    assert file.storagePath == "migration-test/legacy/SKILL.md"
    if expected_org:
        assert file.scopeKey == f"{expected_org}:{expected_team}"
    for table in (
        "SkillHead",
        "SkillVersion",
        "SkillLearningSource",
        "SkillLearningReview",
        "SkillSuppression",
        "SkillUseEvent",
    ):
        rows = await db.query_raw(
            f'SELECT "ownerKey" FROM "{table}" WHERE "userId" = $1', user
        )
        assert rows[0]["ownerKey"] == (
            f"org:{expected_org}:personal" if expected_org else "personal"
        ), table


async def _membership(db: Prisma, user: str, kind: str, *, preferred: bool):
    org = await db.organization.create(
        data={
            "name": kind,
            "slug": str(uuid4()),
            "isPersonal": True,
            "deletedAt": (
                datetime(2020, 1, 1, tzinfo=UTC) if kind == "deleted" else None
            ),
        }
    )
    team = await db.team.create(
        data={"name": "Home", "orgId": org.id, "isDefault": True}
    )
    # Insert the competing membership first; timestamps and ids, not row order,
    # must select the original owner. Tied timestamps exercise the id tie-break.
    year = 2021 if kind == "newer" else 2020 if preferred or kind == "tied" else 2019
    await db.orgmember.create(
        data={
            "id": ("a-" if preferred else "z-") + str(uuid4()),
            "orgId": org.id,
            "userId": user,
            "isOwner": kind not in ("foreign", "foreign_only"),
            "createdAt": datetime(year, 1, 1, tzinfo=UTC),
        }
    )
    if kind != "deleted":
        await db.teammember.create(
            data={"teamId": team.id, "userId": user, "isAdmin": True}
        )
    if kind in ("foreign", "foreign_only"):
        other = str(uuid4())
        await db.user.create(data={"id": other, "email": f"{other}@example.invalid"})
        await db.orgmember.create(
            data={"orgId": org.id, "userId": other, "isOwner": True}
        )
    return org.id, team.id


async def _legacy_resources(db: Prisma, user: str) -> str:
    workspace = await db.userworkspace.create(data={"userId": user})
    file = await db.userworkspacefile.create(
        data={
            "workspaceId": workspace.id,
            "name": "SKILL.md",
            "path": "/skills/legacy/SKILL.md",
            "storagePath": "migration-test/legacy/SKILL.md",
            "mimeType": "text/markdown",
            "sizeBytes": 1,
            "isUserGlobalConfig": True,
        }
    )
    await db.expert.create(
        data={
            "ownerUserId": user,
            "name": "Legacy",
            "role": "Legacy",
            "identity": "Private",
        }
    )
    await db.expertpod.create(data={"userId": user, "name": "Legacy"})
    head = await db.skillhead.create(
        data={"userId": user, "ownerKey": "personal", "skillName": "legacy"}
    )
    await db.skillversion.create(
        data={
            "userId": user,
            "ownerKey": "personal",
            "skillName": "legacy",
            "headId": head.id,
            "version": 1,
            "content": "Private",
            "contentHash": "fake-hash",
            "description": "Private",
            "origin": "imported",
        }
    )
    source = await db.skilllearningsource.create(
        data={
            "userId": user,
            "ownerKey": "personal",
            "sourceKind": "chat_session",
            "sourceId": str(uuid4()),
            "revision": "1",
        }
    )
    await db.skilllearningreview.create(
        data={
            "userId": user,
            "ownerKey": "personal",
            "sourceId": source.id,
            "sourceRevision": "1",
            "policyVersion": 1,
            "runId": str(uuid4()),
            "disposition": "skipped",
        }
    )
    await db.skillsuppression.create(
        data={
            "userId": user,
            "ownerKey": "personal",
            "skillName": "legacy",
            "behaviorFingerprint": "fake",
        }
    )
    await db.skilluseevent.create(
        data={
            "userId": user,
            "ownerKey": "personal",
            "skillName": "legacy",
            "kind": "loaded",
        }
    )
    await db.profile.create(
        data={
            "userId": user,
            "name": "Owner",
            "username": str(uuid4()),
            "description": "",
            "links": [],
        }
    )
    await db.skilllisting.create(data={"owningUserId": user, "slug": str(uuid4())})
    return file.id


async def _apply_backfill(db: Prisma) -> None:
    """Run the backfill's updates, the rest of what it moved being schema. The
    skill files' move runs before data step 4 adds their guard, so the guard is
    off around it here."""
    for sql in _BACKFILL:
        if not sql.startswith("UPDATE"):
            continue
        unguarded = sql.startswith('UPDATE "UserWorkspaceFile"')
        if unguarded:
            await db.execute_raw(_WORKSPACE_FILE_GUARD.format("DISABLE"))
        await db.execute_raw(sql)
        if unguarded:
            await db.execute_raw(_WORKSPACE_FILE_GUARD.format("ENABLE"))
    await db.execute_raw(_OWNER_KEYS_REWRITE)


# The guard comes with data step 4: toggled only where it is.
_WORKSPACE_FILE_GUARD = """
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_trigger
        WHERE tgname = 'enforce_workspace_artifact_scope'
    ) THEN
        ALTER TABLE "UserWorkspaceFile" {} TRIGGER enforce_workspace_artifact_scope;
    END IF;
END $$;
"""
