"""The clean-up migration 20261222120000_fill_rows_the_rollout_left clears
what names an organization that no longer exists. Erasing an account deleted
the organizations it was the last active member of, and until erasure
cleared the other members' parts first, what a suspended or removed member
had in one stayed, its team gone: a workflow someone outside still uses
moves, with the sub-workflow it runs, to its owner's personal organization
and default team, its store listing's versions with it; so does an OAuth app
someone holds a live token for, out of any team, its owner's own tokens and
codes for it revoked and deleted; the rest goes; nothing names
the organization after, and what the owner and the outsider have elsewhere
stays. A workflow or app in use that the clean-up has no person to give to
(a team's workflow, or an owner without a personal organization) stays as it
is. On the test database, in a transaction rolled back."""

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest
from prisma import Prisma

from backend.data.db import prisma
from backend.data.org_migration import personal_org_tenancy
from backend.util.json import SafeJson
from backend.util.test import SpinTestServer
from backend.util.testing import migration_sql, sql_statements

CLEAN_UP = "20261222120000_fill_rows_the_rollout_left"
_EXECUTOR_BLOCK = "e189baac-8c20-45a1-94a7-55177ea42565"  # AgentExecutorBlock
# The guards of 20261222120202_tenancy_guards, which stand once the migrations
# are in: off around rows only an older server wrote (a store listing an
# earlier erasure moved away from its workflow, and workspace rows), and
# around the clean-up, which runs before them.
_GUARDS = """
DO $$
BEGIN
    ALTER TABLE "StoreListing" {0} TRIGGER enforce_live_tenant_owner;
    ALTER TABLE "StoreListingVersion" {0} TRIGGER enforce_listing_version_tenancy;
    ALTER TABLE "UserWorkspaceFile" {0} TRIGGER enforce_workspace_artifact_scope;
    ALTER TABLE "UserWorkspaceFolder" {0} TRIGGER enforce_workspace_folder_scope;
END $$;
"""


class _Rollback(Exception):
    pass


@pytest.mark.asyncio(loop_scope="session")
async def test_the_clean_up_clears_what_names_an_organization_that_is_gone(
    server: SpinTestServer,
):
    member, outsider = str(uuid4()), str(uuid4())
    for user_id in (member, outsider):
        await prisma.user.create(
            data={"id": user_id, "email": f"{user_id}@example.invalid", "name": "G"}
        )
    home, home_team = await personal_org_tenancy(member)
    elsewhere, elsewhere_team = await personal_org_tenancy(outsider)
    try:
        with pytest.raises(_Rollback):
            async with prisma.tx(timeout=timedelta(seconds=120)) as tx:
                gone = await tx.organization.create(
                    data={"name": "Gone", "slug": f"gone-{uuid4()}"}
                )
                await tx.orgmember.create(
                    data={"orgId": gone.id, "userId": member, "status": "ACTIVE"}
                )
                kept, used, sub, run_from_outside = await _member_work(
                    tx,
                    member,
                    gone.id,
                    (home, home_team),
                    outsider,
                    (elsewhere, elsewhere_team),
                )
                deleted = await _member_part(tx, member, gone.id, used)
                kept_apps, unused_apps = await _member_apps(
                    tx, member, gone.id, outsider
                )
                # As an earlier erasure left it: the organization and its
                # teams deleted, the member's rows still naming it.
                await tx.organization.delete(where={"id": gone.id})

                await tx.execute_raw(_GUARDS.format("DISABLE"))
                for _ in range(2):
                    for statement in sql_statements(migration_sql(CLEAN_UP)):
                        await tx.execute_raw(statement)
                await tx.execute_raw(_GUARDS.format("ENABLE"))

                moved = await tx.agentgraph.find_many(
                    where={"id": {"in": [used, sub, run_from_outside]}},
                    order={"version": "asc"},
                )
                assert sorted((g.id, g.version) for g in moved) == sorted(
                    [(used, 1), (used, 2), (sub, 1), (run_from_outside, 1)]
                )
                assert {(g.userId, g.organizationId, g.teamId) for g in moved} == {
                    (member, home, home_team)
                }
                versions = await tx.storelistingversion.find_many(
                    where={"agentGraphId": used}
                )
                assert [(v.organizationId, v.teamId) for v in versions] == [
                    (home, home_team)
                ]
                assert await tx.libraryagent.count(
                    where={"agentGraphId": used, "userId": outsider}
                )
                assert await tx.agentgraph.count(where={"id": kept}) == 1
                apps = await tx.oauthapplication.find_many(
                    where={"id": {"in": kept_apps + unused_apps}}
                )
                assert {
                    (a.id, a.ownerId, a.organizationId, a.teamIdRestriction)
                    for a in apps
                } == {(app_id, member, home, None) for app_id in kept_apps}
                access = await tx.oauthaccesstoken.find_many(
                    where={"applicationId": {"in": kept_apps}}
                )
                refresh = await tx.oauthrefreshtoken.find_many(
                    where={"applicationId": {"in": kept_apps}}
                )
                # The outsider's still live; the owner's own revoked.
                assert sorted(
                    (t.userId == outsider, t.revokedAt is None) for t in access
                ) == [(False, False), (True, True)]
                assert [
                    (t.userId, t.revokedAt is None, t.familyRevokedAt is None)
                    for t in refresh
                ] == [(member, False, False)]
                assert not await tx.oauthauthorizationcode.count(
                    where={"applicationId": {"in": kept_apps}}
                )
                for table, row_id in deleted:
                    assert not await tx.query_raw(
                        f'SELECT 1 FROM "{table}" WHERE "id" = $1', row_id
                    ), table
                assert await _naming(tx, gone.id) == {}
                raise _Rollback
    finally:
        await prisma.user.delete_many(where={"id": {"in": [member, outsider]}})
        await prisma.organization.delete_many(where={"id": {"in": [home, elsewhere]}})


@pytest.mark.asyncio(loop_scope="session")
async def test_the_clean_up_leaves_what_it_cannot_rehome_as_it_is(
    server: SpinTestServer,
):
    """What someone outside uses but the clean-up has no person to give to
    stays as it is, still naming the organization that is gone: a team's
    workflow, which names no person; a workflow and an OAuth app whose owner
    has no personal organization; and an app with no owner. An outsider has
    each workflow in their library and holds a live token for each app. The
    read-only check counts such workflows in section D before a deploy."""
    homeless, outsider = str(uuid4()), str(uuid4())
    for user_id in (homeless, outsider):
        await prisma.user.create(
            data={"id": user_id, "email": f"{user_id}@example.invalid", "name": "L"}
        )
    elsewhere, elsewhere_team = await personal_org_tenancy(outsider)
    try:
        with pytest.raises(_Rollback):
            async with prisma.tx(timeout=timedelta(seconds=120)) as tx:
                gone = await tx.organization.create(
                    data={"name": "Gone", "slug": f"gone-{uuid4()}"}
                )
                await tx.orgmember.create(
                    data={"orgId": gone.id, "userId": homeless, "status": "ACTIVE"}
                )
                theirs = await tx.agentgraph.create(
                    data={
                        "name": "Theirs",
                        "userId": homeless,
                        "organizationId": gone.id,
                    }
                )
                await tx.organization.delete(where={"id": gone.id})
                graphs = [theirs.id, await _team_workflow_left(tx, gone.id)]
                for graph_id in graphs:
                    await tx.libraryagent.create(
                        data={
                            "userId": outsider,
                            "agentGraphId": graph_id,
                            "agentGraphVersion": 1,
                            "organizationId": elsewhere,
                            "teamId": elsewhere_team,
                        }
                    )
                apps = [
                    await _app_left(tx, owner, gone.id, outsider)
                    for owner in (homeless, None)
                ]
                before = await _as_they_stand(tx, graphs, apps)
                assert [len(rows) for rows in before.values()] == [2, 2, 2, 2]
                assert {
                    row["organizationId"] for row in before["graphs"] + before["apps"]
                } == {gone.id}

                await tx.execute_raw(_GUARDS.format("DISABLE"))
                for statement in sql_statements(migration_sql(CLEAN_UP)):
                    await tx.execute_raw(statement)
                await tx.execute_raw(_GUARDS.format("ENABLE"))

                assert await _as_they_stand(tx, graphs, apps) == before
                raise _Rollback
    finally:
        await prisma.user.delete_many(where={"id": {"in": [homeless, outsider]}})
        await prisma.organization.delete_many(where={"id": elsewhere})


async def _team_workflow_left(tx: Prisma, gone_id: str) -> str:
    """A workflow a team owned in the organization that is gone, its team NULL
    as the old team key's delete left it, so it names no person. The check
    that refuses such a row now goes for the transaction, and the guards for
    the insert. Returns its ID."""
    graph_id = str(uuid4())
    await tx.execute_raw(
        'ALTER TABLE "AgentGraph" DROP CONSTRAINT "AgentGraph_owner_matches_placement"'
    )
    await tx.execute_raw('ALTER TABLE "AgentGraph" DISABLE TRIGGER USER')
    await tx.execute_raw(
        'INSERT INTO "AgentGraph" ("id", "version", "name", "ownerType", "userId", '
        '"organizationId", "teamId") '
        "VALUES ($1, 1, 'Left by a team', 'TEAM', NULL, $2, NULL)",
        graph_id,
        gone_id,
    )
    await tx.execute_raw('ALTER TABLE "AgentGraph" ENABLE TRIGGER USER')
    return graph_id


async def _app_left(tx: Prisma, owner: str | None, gone_id: str, outsider: str) -> str:
    """An OAuth app of *owner* (None: no owner) in the organization that is
    gone, which *outsider* holds a live access token for. Returns its ID."""
    app = await tx.oauthapplication.create(
        data={
            "name": f"App {uuid4()}",
            "clientId": f"client-{uuid4()}",
            "redirectUris": [],
            "scopes": [],
            "organizationId": gone_id,
            **({"ownerId": owner} if owner else {}),
        }
    )
    await tx.oauthaccesstoken.create(
        data={
            "token": f"token-{uuid4()}",
            "expiresAt": datetime.now(UTC) + timedelta(hours=1),
            "applicationId": app.id,
            "userId": outsider,
            "scopes": [],
        }
    )
    return app.id


async def _as_they_stand(
    tx: Prisma, graph_ids: list[str], app_ids: list[str]
) -> dict[str, list[dict]]:
    """The workflows' and apps' owners and places, the outsider's library
    entries of the workflows and their tokens for the apps."""
    return {
        "graphs": await tx.query_raw(
            'SELECT "id", "version", "ownerType"::text AS "ownerType", "userId", '
            '"organizationId", "teamId" FROM "AgentGraph" '
            'WHERE "id" = ANY($1::text[]) ORDER BY "id", "version"',
            graph_ids,
        ),
        "entries": await tx.query_raw(
            'SELECT "id", "agentGraphId", "organizationId", "isDeleted" '
            'FROM "LibraryAgent" WHERE "agentGraphId" = ANY($1::text[]) '
            'ORDER BY "id"',
            graph_ids,
        ),
        "apps": await tx.query_raw(
            'SELECT "id", "ownerId", "organizationId", "teamIdRestriction", '
            '"isActive" FROM "OAuthApplication" WHERE "id" = ANY($1::text[]) '
            'ORDER BY "id"',
            app_ids,
        ),
        "tokens": await tx.query_raw(
            'SELECT "id", "userId", "revokedAt" FROM "OAuthAccessToken" '
            'WHERE "applicationId" = ANY($1::text[]) ORDER BY "id"',
            app_ids,
        ),
    }


async def _member_work(
    tx: Prisma,
    member: str,
    gone_id: str,
    home: tuple[str, str | None],
    outsider: str,
    elsewhere: tuple[str, str | None],
) -> tuple[str, str, str, str]:
    """A workflow of the member's at home, and three in the organization: one,
    in two versions, that an outsider installed in their own organization and
    the member lists from home (where an earlier erasure moved the listing),
    the sub-workflow it runs, and one a workflow of the outsider's runs as its
    sub-workflow. Returns their IDs: at home, used, sub, run from outside."""
    there = {"userId": member, "organizationId": gone_id}
    kept = await tx.agentgraph.create(
        data={
            "userId": member,
            "name": "At home",
            "organizationId": home[0],
            "teamId": home[1],
        }
    )
    sub = await tx.agentgraph.create(data={"name": "Sub", **there})
    used = await tx.agentgraph.create(data={"name": "Used", **there})
    await tx.agentgraph.create(
        data={"id": used.id, "version": 2, "name": "Used", **there}
    )
    await tx.agentnode.create(
        data={
            "agentBlockId": _EXECUTOR_BLOCK,
            "agentGraphId": used.id,
            "agentGraphVersion": 1,
            "constantInput": SafeJson({"graph_id": sub.id, "graph_version": 1}),
        }
    )
    await tx.libraryagent.create(
        data={
            "userId": outsider,
            "agentGraphId": used.id,
            "agentGraphVersion": 1,
            "organizationId": elsewhere[0],
            "teamId": elsewhere[1],
        }
    )
    run_from_outside = await tx.agentgraph.create(
        data={"name": "Run from outside", **there}
    )
    outside = await tx.agentgraph.create(
        data={
            "userId": outsider,
            "name": "Outside",
            "organizationId": elsewhere[0],
            "teamId": elsewhere[1],
        }
    )
    await tx.agentnode.create(
        data={
            "agentBlockId": _EXECUTOR_BLOCK,
            "agentGraphId": outside.id,
            "agentGraphVersion": 1,
            "constantInput": SafeJson(
                {"graph_id": run_from_outside.id, "graph_version": 1}
            ),
        }
    )
    await tx.profile.create(
        data={
            "userId": member,
            "name": "Member",
            "username": str(uuid4()),
            "description": "",
            "links": [],
        }
    )
    await tx.execute_raw(_GUARDS.format("DISABLE"))
    listing = await tx.storelisting.create(
        data={
            "slug": str(uuid4()),
            "agentGraphId": used.id,
            "owningUserId": member,
            "owningOrgId": home[0],
        }
    )
    await tx.storelistingversion.create(
        data={
            "agentGraphId": used.id,
            "agentGraphVersion": 1,
            "name": "Used",
            "subHeading": "",
            "description": "",
            "imageUrls": [],
            "categories": [],
            "storeListingId": listing.id,
            "organizationId": listing.owningOrgId,
            # The team it was listed from, deleted with the organization.
            "teamId": str(uuid4()),
        }
    )
    await tx.execute_raw(_GUARDS.format("ENABLE"))
    return kept.id, used.id, sub.id, run_from_outside.id


async def _member_part(
    tx: Prisma, member: str, gone_id: str, used: str
) -> list[tuple[str, str]]:
    """The rest of the member's part there, each row's table and ID: their
    unused workflow, their library entries in a folder, a preset with saved
    inputs, runs, a chat and its search entry, a webhook, an expert, an
    expert pod, workspace files in a folder, a learned skill, a skill listing,
    an API key and a notification batch with its event."""
    there = {"userId": member, "organizationId": gone_id}
    unused = await tx.agentgraph.create(data={"name": "Unused", **there})
    folder = await tx.libraryfolder.create(data={"name": "Folder", **there})
    entries = [
        await tx.libraryagent.create(
            data={
                "agentGraphId": graph_id,
                "agentGraphVersion": 1,
                "isCreatedByUser": True,
                "folderId": folder.id,
                **there,
            }
        )
        for graph_id in (used, unused.id)
    ]
    preset = await tx.agentpreset.create(
        data={
            "name": "Preset",
            "description": "",
            "agentGraphId": unused.id,
            "agentGraphVersion": 1,
            **there,
        }
    )
    saved = await tx.agentnodeexecutioninputoutput.create(
        data={"name": "topic", "agentPresetId": preset.id}
    )
    runs = [
        await tx.agentgraphexecution.create(
            data={"agentGraphId": graph_id, "agentGraphVersion": 1, **there}
        )
        for graph_id in (used, unused.id)
    ]
    chat = await tx.chatsession.create(data={"title": "Chat", **there})
    await tx.execute_raw(
        'INSERT INTO "UnifiedContentEmbedding" ("id", "contentType", "contentId", '
        '"userId", "embedding", "searchableText", "updatedAt") '
        "VALUES ($1, 'CHAT_SESSION', $2, $3, "
        "array_fill(0::real, ARRAY[1536])::vector, 'Chat', now())",
        str(uuid4()),
        chat.id,
        member,
    )
    embedding = await tx.query_raw(
        'SELECT "id" FROM "UnifiedContentEmbedding" WHERE "contentId" = $1', chat.id
    )
    webhook = await tx.integrationwebhook.create(
        data={
            "provider": "github",
            "credentialsId": str(uuid4()),
            "webhookType": "repo",
            "resource": "owner/repo",
            "events": ["created"],
            "config": SafeJson({}),
            "secret": uuid4().hex,
            "providerWebhookId": uuid4().hex,
            **there,
        }
    )
    expert = await tx.expert.create(
        data={
            "ownerUserId": member,
            "organizationId": gone_id,
            "name": "Helper",
            "role": "Helper",
            "identity": "Private",
        }
    )
    pod = await tx.expertpod.create(data={"name": "Pod", **there})
    workspace = await tx.userworkspace.create(data={"userId": member})
    scope = {
        "organizationId": gone_id,
        "scopeResolved": True,
        "scopeKey": f"{gone_id}:__org__",
    }
    await tx.execute_raw(_GUARDS.format("DISABLE"))
    files_folder = await tx.userworkspacefolder.create(
        data={"workspaceId": workspace.id, "name": "Docs", **scope}
    )
    file = await tx.userworkspacefile.create(
        data={
            "workspaceId": workspace.id,
            "name": "a.txt",
            "path": "/Docs/a.txt",
            "storagePath": f"local://test/{uuid4()}",
            "mimeType": "text/plain",
            "sizeBytes": 1,
            "folderId": files_folder.id,
            **scope,
        }
    )
    await tx.execute_raw(_GUARDS.format("ENABLE"))
    skill = await tx.skillhead.create(
        data={
            "userId": member,
            "organizationId": gone_id,
            "ownerKey": f"org:{gone_id}:{member}",
            "skillName": "weekly",
        }
    )
    skill_listing = await tx.skilllisting.create(
        data={"slug": str(uuid4()), "owningUserId": member, "organizationId": gone_id}
    )
    key = await tx.apikey.create(
        data={
            "name": "Key",
            "head": "agpt",
            "tail": "1234",
            "hash": uuid4().hex,
            "permissions": [],
            **there,
        }
    )
    batch = await tx.usernotificationbatch.create(data={"type": "ALERT", **there})
    event = await tx.notificationevent.create(
        data={
            "type": "ALERT",
            "data": SafeJson({}),
            "userNotificationBatchId": batch.id,
        }
    )
    return [
        ("AgentGraph", unused.id),
        ("LibraryFolder", folder.id),
        *(("LibraryAgent", entry.id) for entry in entries),
        ("AgentPreset", preset.id),
        ("AgentNodeExecutionInputOutput", saved.id),
        *(("AgentGraphExecution", run.id) for run in runs),
        ("ChatSession", chat.id),
        ("UnifiedContentEmbedding", embedding[0]["id"]),
        ("IntegrationWebhook", webhook.id),
        ("Expert", expert.id),
        ("ExpertPod", pod.id),
        ("UserWorkspaceFolder", files_folder.id),
        ("UserWorkspaceFile", file.id),
        ("SkillHead", skill.id),
        ("SkillListing", skill_listing.id),
        ("APIKey", key.id),
        ("UserNotificationBatch", batch.id),
        ("NotificationEvent", event.id),
    ]


async def _member_apps(
    tx: Prisma, member: str, gone_id: str, outsider: str
) -> tuple[list[str], list[str]]:
    """The member's OAuth apps there, restricted to one of its teams: two
    that someone holds a live token for (the outsider's access token, the
    member's own refresh token), which stay theirs, and two nobody can use
    any more (only an expired and a revoked token, or disabled), which go.
    The member also holds an access token and an authorization code for the
    first. Returns the IDs: kept, unused."""
    now = datetime.now(UTC)

    async def app(active: bool = True) -> str:
        created = await tx.oauthapplication.create(
            data={
                "name": f"App {uuid4()}",
                "clientId": f"client-{uuid4()}",
                "redirectUris": [],
                "scopes": [],
                "ownerId": member,
                "isActive": active,
                "organizationId": gone_id,
                # The team it was restricted to, deleted with the organization.
                "teamIdRestriction": str(uuid4()),
            }
        )
        return created.id

    used_by_another, used_by_its_owner, unused, disabled = (
        await app(),
        await app(),
        await app(),
        await app(active=False),
    )
    later, earlier = now + timedelta(hours=1), now - timedelta(minutes=1)
    for app_id, holder, expires in (
        (used_by_another, outsider, later),
        (used_by_another, member, later),
        (unused, outsider, earlier),
        (disabled, outsider, later),
    ):
        await tx.oauthaccesstoken.create(
            data={
                "token": f"token-{uuid4()}",
                "expiresAt": expires,
                "applicationId": app_id,
                "userId": holder,
                "scopes": [],
            }
        )
    for app_id, holder, revoked in (
        (used_by_its_owner, member, None),
        (unused, outsider, now),
    ):
        await tx.oauthrefreshtoken.create(
            data={
                "token": f"token-{uuid4()}",
                "expiresAt": now + timedelta(days=30),
                "revokedAt": revoked,
                "applicationId": app_id,
                "userId": holder,
                "scopes": [],
            }
        )
    await tx.oauthauthorizationcode.create(
        data={
            "code": f"code-{uuid4()}",
            "expiresAt": now + timedelta(minutes=10),
            "applicationId": used_by_another,
            "userId": member,
            "scopes": [],
            "redirectUri": "https://example.com/callback",
        }
    )
    return [used_by_another, used_by_its_owner], [unused, disabled]


async def _naming(tx: Prisma, organization_id: str) -> dict[str, int]:
    """Every table's rows that still name *organization_id*, by table."""
    columns = await tx.query_raw(
        "SELECT c.table_name, c.column_name FROM information_schema.columns c "
        "JOIN information_schema.tables t ON t.table_schema = c.table_schema "
        "AND t.table_name = c.table_name AND t.table_type = 'BASE TABLE' "
        "WHERE c.table_schema = current_schema() "
        "AND c.column_name IN ('organizationId', 'owningOrgId', 'orgId')"
    )
    found = {}
    for column in columns:
        rows = await tx.query_raw(
            f'SELECT count(*)::int AS n FROM "{column["table_name"]}" '
            f'WHERE "{column["column_name"]}" = $1',
            organization_id,
        )
        if rows[0]["n"]:
            found[column["table_name"]] = rows[0]["n"]
    return found
