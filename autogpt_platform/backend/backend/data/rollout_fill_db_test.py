"""The clean-up migration 20261222120000_fill_rows_the_rollout_left places
what a server older than the organization migrations wrote while they rolled
out and nothing placed, as 20261219130000_data_step_1 placed the rows it
found: a workspace row set aside while its owner had no personal
organization, and an expert, expert pod, skill listing, learned skill or
personal routine without an organization. It runs before the workspace
guards of 20261222120202_tenancy_guards make a row's scope immutable, so they
are off around it here, as the migrations' order has them. A second run fills
only what is still empty, and a row the current code placed keeps its place.
On the test database, in a transaction rolled back."""

from datetime import timedelta
from uuid import uuid4

import pytest
from prisma import Prisma

from backend.data.db import prisma
from backend.data.org_migration import personal_org_tenancy
from backend.data.workspace import _workspace_scope_where
from backend.util.test import SpinTestServer
from backend.util.testing import migration_sql, sql_statements

CLEAN_UP = "20261222120000_fill_rows_the_rollout_left"
# The workspace guards of 20261222120202_tenancy_guards, which stand once the
# migrations are in: toggled only where they are.
_WORKSPACE_GUARDS = """
DO $$
BEGIN
    IF EXISTS (
        SELECT 1 FROM pg_trigger WHERE tgname = 'enforce_workspace_artifact_scope'
    ) THEN
        ALTER TABLE "UserWorkspaceFile" {0} TRIGGER enforce_workspace_artifact_scope;
        ALTER TABLE "UserWorkspaceFolder" {0} TRIGGER enforce_workspace_folder_scope;
    END IF;
END $$;
"""
_SET_ASIDE = {"scopeResolved": False, "scopeKey": "__legacy_quarantine__"}


class _Rollback(Exception):
    pass


async def _clean_up_twice(tx: Prisma) -> None:
    await tx.execute_raw(_WORKSPACE_GUARDS.format("DISABLE"))
    for _ in range(2):
        for statement in sql_statements(migration_sql(CLEAN_UP)):
            await tx.execute_raw(statement)
    await tx.execute_raw(_WORKSPACE_GUARDS.format("ENABLE"))


@pytest.mark.asyncio(loop_scope="session")
async def test_the_clean_up_places_every_workspace_row_it_finds_set_aside(
    server: SpinTestServer,
):
    """A Files-page upload at the top level, a file in a folder, a file a
    workflow run wrote, a chat's file and a skill's file, each set aside as
    the placing trigger (20261219120000_base_keys_and_views) left it when the
    owner had no personal organization: each is placed where the owner's
    reads find it, the file in the folder still in its folder."""
    user_id = str(uuid4())
    await prisma.user.create(
        data={"id": user_id, "email": f"{user_id}@example.invalid", "name": "P"}
    )
    personal, default_team = await personal_org_tenancy(user_id)
    assert default_team is not None
    try:
        with pytest.raises(_Rollback):
            async with prisma.tx(timeout=timedelta(seconds=120)) as tx:
                workspace = await tx.userworkspace.create(data={"userId": user_id})
                chat = await tx.chatsession.create(
                    data={
                        "userId": user_id,
                        "organizationId": personal,
                        "teamId": default_team,
                    }
                )
                await tx.execute_raw(_WORKSPACE_GUARDS.format("DISABLE"))
                folder = await tx.userworkspacefolder.create(
                    data={"workspaceId": workspace.id, "name": "Docs", **_SET_ASIDE}
                )
                files = {}
                for kind, path, folder_id in (
                    ("upload", "/report.pdf", None),
                    ("in_folder", "/b.txt", folder.id),
                    ("run_output", "/run-output-3f2a.png", None),
                    ("chat", f"/sessions/{chat.id}/notes.txt", None),
                    ("skill", "/skills/weekly/SKILL.md", None),
                ):
                    row = await tx.userworkspacefile.create(
                        data={
                            "workspaceId": workspace.id,
                            "name": path.rsplit("/", 1)[-1],
                            "path": path,
                            "storagePath": f"local://test/{uuid4()}",
                            "mimeType": "text/plain",
                            "sizeBytes": 1,
                            "folderId": folder_id,
                            **_SET_ASIDE,
                        }
                    )
                    files[kind] = row.id
                await tx.execute_raw(_WORKSPACE_GUARDS.format("ENABLE"))

                await _clean_up_twice(tx)

                mine = _workspace_scope_where(personal, default_team)
                listed = {
                    row.id: row
                    for row in await tx.userworkspacefile.find_many(
                        where={"workspaceId": workspace.id, **mine}
                    )
                }
                assert set(listed) == set(files.values())
                assert listed[files["chat"]].sessionId == chat.id
                assert listed[files["in_folder"]].folderId == folder.id
                assert [
                    row.id
                    for row in await tx.userworkspacefile.find_many(
                        where={"folderId": folder.id, **mine}
                    )
                ] == [files["in_folder"]]
                placed_folder = await tx.userworkspacefolder.find_unique_or_raise(
                    where={"id": folder.id}
                )
                assert (
                    placed_folder.organizationId,
                    placed_folder.teamId,
                    placed_folder.scopeResolved,
                ) == (personal, default_team, True)
                assert all(
                    row.scopeKey == f"{personal}:{default_team}"
                    for row in listed.values()
                )
                assert not listed[files["skill"]].isUserGlobalConfig
                raise _Rollback
    finally:
        await prisma.user.delete_many(where={"id": user_id})
        await prisma.organization.delete_many(where={"id": personal})


@pytest.mark.asyncio(loop_scope="session")
async def test_the_clean_up_gives_rows_without_an_organization_the_owners(
    server: SpinTestServer,
):
    """An expert, an expert pod, a skill listing, learned skills and a
    personal routine written without an organization take the owner's
    personal one (an expert, its default team too); a row the current code
    placed in a team organization keeps its place; the memory rows the code
    adds on first use are added where missing and kept where there."""
    user_id = str(uuid4())
    await prisma.user.create(
        data={"id": user_id, "email": f"{user_id}@example.invalid", "name": "R"}
    )
    personal, default_team = await personal_org_tenancy(user_id)
    try:
        with pytest.raises(_Rollback):
            async with prisma.tx(timeout=timedelta(seconds=120)) as tx:
                company = await tx.organization.create(
                    data={"name": "Rerun", "slug": f"rerun-{uuid4()}"}
                )
                await tx.orgmember.create(
                    data={"orgId": company.id, "userId": user_id, "status": "ACTIVE"}
                )
                # Written while the owner had no personal memory row: the
                # routine's own trigger has nothing to fill it from.
                await tx.personalmemoryorganization.delete_many(
                    where={"userId": user_id}
                )
                routine = await tx.expertroutine.create(
                    data={"userId": user_id, "title": "Daily", "prompt": "Sum up"}
                )
                assert routine.organizationId is None
                expert = await tx.expert.create(
                    data={
                        "ownerUserId": user_id,
                        "name": "Old",
                        "role": "Old",
                        "identity": "Private",
                    }
                )
                pod = await tx.expertpod.create(data={"userId": user_id, "name": "Old"})
                await tx.profile.create(
                    data={
                        "userId": user_id,
                        "name": "Owner",
                        "username": str(uuid4()),
                        "description": "",
                        "links": [],
                    }
                )
                listing = await tx.skilllisting.create(
                    data={"owningUserId": user_id, "slug": str(uuid4())}
                )
                # Written by the current code in a team organization.
                await tx.skillhead.create(
                    data={
                        "userId": user_id,
                        "organizationId": company.id,
                        "ownerKey": f"org:{company.id}:personal",
                        "skillName": "placed",
                    }
                )
                # Written without an organization, as an older server writes;
                # fill_skill_row_organization fills it, so it is emptied again.
                unplaced = await tx.skillhead.create(
                    data={"userId": user_id, "ownerKey": "personal", "skillName": "old"}
                )
                for table, row_id in (
                    ("SkillHead", unplaced.id),
                    ("Expert", expert.id),
                    ("ExpertPod", pod.id),
                    ("SkillListing", listing.id),
                ):
                    await tx.execute_raw(
                        f'UPDATE "{table}" SET "organizationId" = NULL WHERE id = $1',
                        row_id,
                    )

                await _clean_up_twice(tx)

                heads = {
                    row.skillName: row.organizationId
                    for row in await tx.skillhead.find_many(where={"userId": user_id})
                }
                # Read after both runs: the placed row kept its organization.
                assert heads == {"placed": company.id, "old": personal}
                filled = await tx.expert.find_unique_or_raise(where={"id": expert.id})
                assert (filled.organizationId, filled.teamId) == (
                    personal,
                    default_team,
                )
                for found in (
                    await tx.expertpod.find_unique_or_raise(where={"id": pod.id}),
                    await tx.skilllisting.find_unique_or_raise(
                        where={"id": listing.id}
                    ),
                    await tx.expertroutine.find_unique_or_raise(
                        where={"id": routine.id}
                    ),
                ):
                    assert found.organizationId == personal
                memory = await tx.personalmemoryorganization.find_many(
                    where={"userId": user_id}
                )
                assert [row.organizationId for row in memory] == [personal]
                scopes = await tx.memoryscoperegistry.find_many(
                    where={"userId": user_id}
                )
                assert {row.expertId for row in scopes} == {None, expert.id}
                raise _Rollback
    finally:
        # The user first: their memory row refuses their organization's delete.
        await prisma.user.delete_many(where={"id": user_id})
        await prisma.organization.delete_many(where={"id": personal})


@pytest.mark.asyncio(loop_scope="session")
async def test_a_routine_saved_in_a_team_organization_survives_the_clean_up(
    server: SpinTestServer,
):
    """The code saves a routine with no expert in the team organization a
    request names, and once a routine has an organization its trigger
    (personal_routine_organization) refuses any change to it. The clean-up
    fills only routines without one: it runs through and leaves this one as
    it was."""
    user_id = str(uuid4())
    await prisma.user.create(
        data={"id": user_id, "email": f"{user_id}@example.invalid", "name": "T"}
    )
    personal, _ = await personal_org_tenancy(user_id)
    try:
        with pytest.raises(_Rollback):
            async with prisma.tx(timeout=timedelta(seconds=120)) as tx:
                company = await tx.organization.create(
                    data={"name": "Routines", "slug": f"routines-{uuid4()}"}
                )
                await tx.orgmember.create(
                    data={"orgId": company.id, "userId": user_id, "status": "ACTIVE"}
                )
                routine = await tx.expertroutine.create(
                    data={
                        "userId": user_id,
                        "organizationId": company.id,
                        "title": "Weekly",
                        "prompt": "Sum up the week",
                    }
                )

                await _clean_up_twice(tx)

                after = await tx.expertroutine.find_unique_or_raise(
                    where={"id": routine.id}
                )
                assert after.model_dump() == routine.model_dump()
                raise _Rollback
    finally:
        await prisma.user.delete_many(where={"id": user_id})
        await prisma.organization.delete_many(where={"id": personal})
