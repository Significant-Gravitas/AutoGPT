"""What a member had in a shared organization, or in one of its teams,
deleted as they are removed.

Removing someone from an organization that isn't their personal one deletes
their part of it, as closing their account would: the workflows others there
use went to someone there first (`shared_agents.hand_over_in_org`), and the
rest goes here. Removing them from one team does the same for what they had
in that team, and leaves what is theirs across the organization: their own
memory and learned skills there, stored credentials, OAuth apps, skill
listings, routines and expert groups.

In order: their memory there (its graphs and crons) first, so an unreachable
memory store fails the removal before anything is deleted; then their
workspace files' contents; then their runs, in batches; then their other
rows, in one transaction, in an order the foreign keys accept. An OAuth app
another account still holds a live grant to goes to the organization's owner
instead. Their experts go too: only their owner can open one. What they have
in their other organizations stays.
"""

import logging

from backend.copilot.graphiti.scope import MemoryScope
from backend.copilot.session_files import delete_session_files
from backend.data.account_erasure.memory import delete_memory_graphs
from backend.data.account_erasure.models import (
    ERASURE_TRANSACTION_TIMEOUT,
    ReportableStepError,
    SoleOrgsHold,
)
from backend.data.db import execute_raw_with_schema, query_raw_with_schema, transaction
from backend.util.clients import get_scheduler_client
from backend.util.workspace_storage import get_workspace_storage

logger = logging.getLogger(__name__)

_EXECUTION_BATCH = 200

# In every statement: $1 = the member, $2 = the organization, $3 = the team,
# or NULL when they leave the whole organization.
_IN_SCOPE = (
    '"userId" = $1 AND "organizationId" = $2 AND ($3::text IS NULL OR "teamId" = $3)'
)
# What is theirs across the organization goes only with the organization.
_ORG_ONLY = '$3::text IS NULL AND "userId" = $1 AND "organizationId" = $2'
_THEIR_GRAPHS = f'(SELECT "id" FROM {{schema_prefix}}"AgentGraph" WHERE {_IN_SCOPE})'
_THEIR_EXPERTS = (
    '(SELECT "id" FROM {schema_prefix}"Expert" WHERE "ownerUserId" = $1 '
    'AND "organizationId" = $2 AND ($3::text IS NULL OR "teamId" = $3))'
)
# Memory scopes and learned skills: all of theirs in the organization, or
# those of their experts in the team.
_THEIRS_OR_THEIR_EXPERTS = (
    '"userId" = $1 AND "organizationId" = $2 '
    f'AND ($3::text IS NULL OR "expertId" IN {_THEIR_EXPERTS})'
)
_CHATS_IN_SCOPE = (
    '(SELECT "id" FROM {schema_prefix}"ChatSession" '
    'WHERE "organizationId" = $2 AND ($3::text IS NULL OR "teamId" = $3))'
)
_IN_THEIR_WORKSPACE = (
    '"organizationId" = $2 AND ($3::text IS NULL OR "teamId" = $3) '
    'AND "workspaceId" IN '
    '(SELECT "id" FROM {schema_prefix}"UserWorkspace" WHERE "userId" = $1)'
)
# Listings of the workflows that are deleted, even one listed outside the
# org, and with the organization, every listing of theirs in it.
_THEIR_LISTINGS = (
    '"owningUserId" = $1 AND (($3::text IS NULL AND "owningOrgId" = $2) '
    f'OR "agentGraphId" IN {_THEIR_GRAPHS})'
)
_MEMORY_SCOPES = f"""
    SELECT "userId" AS owner_user_id, "organizationId" AS organization_id,
           "expertId" AS expert_id, "groupId" AS group_id, "scopeKey" AS scope_key
      FROM {{schema_prefix}}"MemoryScopeRegistry"
     WHERE {_THEIRS_OR_THEIR_EXPERTS}
"""
_FILES = f"""
    SELECT "id", "storagePath" FROM {{schema_prefix}}"UserWorkspaceFile"
     WHERE {_IN_THEIR_WORKSPACE} AND NOT "isDeleted"
"""
_EXECUTIONS = f"""
    DELETE FROM {{schema_prefix}}"AgentGraphExecution" WHERE "id" IN (
        SELECT "id" FROM {{schema_prefix}}"AgentGraphExecution"
         WHERE {_IN_SCOPE}
         LIMIT {_EXECUTION_BATCH})
"""
# An OAuth app ("a") that an account other than $1, its owner, still holds a
# live grant to.
OAUTH_APP_OTHERS_USE = """
       a."isActive"
       AND (EXISTS (SELECT 1 FROM {schema_prefix}"OAuthAccessToken" t
                     WHERE t."applicationId" = a."id" AND t."userId" <> $1
                       AND t."revokedAt" IS NULL AND t."expiresAt" > NOW())
            OR EXISTS (SELECT 1 FROM {schema_prefix}"OAuthRefreshToken" t
                        WHERE t."applicationId" = a."id" AND t."userId" <> $1
                          AND t."revokedAt" IS NULL AND t."expiresAt" > NOW()))
"""
# An app another account still holds a live grant to keeps working: it goes
# to the organization's owner. The rest go with the member.
_OAUTH_APPS_TO_OWNER = f"""
    UPDATE {{schema_prefix}}"OAuthApplication" a
       SET "ownerId" = (
           SELECT m."userId" FROM {{schema_prefix}}"OrgMember" m
            WHERE m."orgId" = $2 AND m."isOwner" AND m."status" = 'ACTIVE'
              AND m."userId" <> $1)
     WHERE $3::text IS NULL AND a."ownerId" = $1 AND a."organizationId" = $2
       AND {OAUTH_APP_OTHERS_USE}
"""

# (label, table, condition), in order.
_ROWS: list[tuple[str, str, str]] = [
    # Their memory scopes; the graphs and crons went first. An expert's crons
    # schedule cascades with the expert, and their own across the
    # organization has none (`MemoryScopeSchedule` keeps the account's).
    ("memory_scopes", "MemoryScopeRegistry", _THEIRS_OR_THEIR_EXPERTS),
    # Learned skills: reviews cascade from their sources, versions from heads.
    ("skill_sources", "SkillLearningSource", _THEIRS_OR_THEIR_EXPERTS),
    ("skills", "SkillHead", _THEIRS_OR_THEIR_EXPERTS),
    ("skill_suppressions", "SkillSuppression", _THEIRS_OR_THEIR_EXPERTS),
    ("skill_uses", "SkillUseEvent", _THEIRS_OR_THEIR_EXPERTS),
    # Their search entries for what goes below, while it can still be found.
    (
        "search_entries",
        "UnifiedContentEmbedding",
        '"userId" = $1 AND ('
        f'("contentType" = \'CHAT_SESSION\' AND "contentId" IN {_CHATS_IN_SCOPE})'
        ' OR ("contentType" = \'WORKSPACE_FILE\' AND "contentId" IN '
        '(SELECT "id" FROM {schema_prefix}"UserWorkspaceFile" '
        'WHERE "organizationId" = $2 AND ($3::text IS NULL OR "teamId" = $3)))'
        ' OR ("contentType" = \'LIBRARY_AGENT\' AND "contentId" IN '
        '(SELECT "id" FROM {schema_prefix}"LibraryAgent" '
        'WHERE "organizationId" = $2 AND ($3::text IS NULL OR "teamId" = $3))))',
    ),
    (
        "listing_search_entries",
        "UnifiedContentEmbedding",
        '"contentType" = \'STORE_AGENT\' AND "contentId" IN '
        '(SELECT v."id" FROM {schema_prefix}"StoreListingVersion" v '
        'JOIN {schema_prefix}"StoreListing" l ON l."id" = v."storeListingId" '
        'WHERE l."owningUserId" = $1 AND (($3::text IS NULL AND '
        f'l."owningOrgId" = $2) OR l."agentGraphId" IN {_THEIR_GRAPHS}))',
    ),
    # Their place in other people's chats there; their own chats' goes with
    # those chats, whose messages, shared files and links cascade.
    (
        "chat_participations",
        "ChatSessionParticipant",
        f'"userId" = $1 AND "sessionId" IN {_CHATS_IN_SCOPE}',
    ),
    # `delete_org_segment` also takes the IDs of the chats this deletes, to
    # delete their Otto session files; it finds this entry by its table's name.
    ("chats", "ChatSession", _IN_SCOPE),
    (
        "credentials",
        "IntegrationCredential",
        '$3::text IS NULL AND "ownerType" = \'USER\' AND "ownerId" = $1 '
        'AND "organizationId" = $2',
    ),
    # Grants, library entries, presets and listing versions hold a workflow
    # (ON DELETE RESTRICT), so they go before the workflows.
    ("graph_grants", "AgentGraphGrant", f'"agentGraphId" IN {_THEIR_GRAPHS}'),
    ("library_agents", "LibraryAgent", _IN_SCOPE),
    # A preset's saved inputs would outlive it (ON DELETE SET NULL).
    (
        "preset_inputs",
        "AgentNodeExecutionInputOutput",
        '"agentPresetId" IN (SELECT "id" FROM {schema_prefix}"AgentPreset" '
        f"WHERE {_IN_SCOPE})",
    ),
    ("presets", "AgentPreset", _IN_SCOPE),
    (
        "notification_events",
        "NotificationEvent",
        '"userNotificationBatchId" IN (SELECT "id" FROM '
        f'{{schema_prefix}}"UserNotificationBatch" WHERE {_IN_SCOPE})',
    ),
    ("notification_batches", "UserNotificationBatch", _IN_SCOPE),
    ("webhooks", "IntegrationWebhook", _IN_SCOPE),
    ("listings", "StoreListing", _THEIR_LISTINGS),
    # Their nodes cascade; their runs went first.
    ("workflows", "AgentGraph", _IN_SCOPE),
    ("library_folders", "LibraryFolder", _IN_SCOPE),
    # An expert's routines, skills listings and credentials cascade with it.
    ("routines", "ExpertRoutine", _ORG_ONLY),
    (
        "experts",
        "Expert",
        '"ownerUserId" = $1 AND "organizationId" = $2 '
        'AND ($3::text IS NULL OR "teamId" = $3)',
    ),
    ("expert_pods", "ExpertPod", _ORG_ONLY),
    ("workspace_files", "UserWorkspaceFile", _IN_THEIR_WORKSPACE),
    ("workspace_folders", "UserWorkspaceFolder", _IN_THEIR_WORKSPACE),
    ("pending_reviews", "PendingHumanReview", _IN_SCOPE),
    ("alerts", "AlertCondition", _IN_SCOPE),
    ("builder_searches", "BuilderSearchHistory", _IN_SCOPE),
    ("activity", "ActivityEvent", _ORG_ONLY),
    # Versions, their files and the experts' installs cascade. An install
    # copied the files into the installer's own skills, as at account
    # deletion (`marketplace.py`).
    (
        "skill_listings",
        "SkillListing",
        '$3::text IS NULL AND "owningUserId" = $1 '
        'AND ("owningOrgId" = $2 OR "organizationId" = $2)',
    ),
    # Their tokens and codes cascade.
    (
        "oauth_apps",
        "OAuthApplication",
        '$3::text IS NULL AND "ownerId" = $1 AND "organizationId" = $2',
    ),
]


class StoredFilesNotDeletedError(ReportableStepError):
    """Some of a member's workspace files' contents couldn't be deleted from
    storage, so account erasure stops before their rows go: the next run
    finds those files again and tries once more. The message says how many,
    whose and in which organization, so the page about the stalled erasure
    does too."""


async def delete_org_segment(
    user_id: str,
    organization_id: str,
    team_id: str | None = None,
    *,
    hold: SoleOrgsHold | None = None,
) -> dict[str, int]:
    """Delete what the member still has in the organization, or in *team_id*
    there, once what others use has been handed over. Returns how much went,
    by kind.

    *hold* is account erasure's check that the organization still goes with
    the account. It starts each transaction here, the runs' batches and the
    rows', and runs on its own once more right before the stored files go,
    which no transaction holds. A member active again between that check and
    the files' deletion still has their files deleted: only the next
    transaction's check sees them. With *hold*, a file whose contents can't
    be deleted also stops the erasure before the rows go
    (`StoredFilesNotDeletedError`), where a removal goes on without it."""
    memory_graphs = await _delete_memory(user_id, organization_id, team_id)
    if hold is not None:
        async with transaction(timeout=ERASURE_TRANSACTION_TIMEOUT) as tx:
            await hold(tx)
    counts = {
        "memory_graphs": memory_graphs,
        "stored_files": await _delete_stored_files(
            user_id, organization_id, team_id, strict=hold is not None
        ),
        "runs": await _delete_runs(user_id, organization_id, team_id, hold),
    }
    chat_ids: list[str] = []
    async with transaction(timeout=ERASURE_TRANSACTION_TIMEOUT) as tx:
        if hold is not None:
            await hold(tx)
        counts["oauth_apps_handed_over"] = await execute_raw_with_schema(
            _OAUTH_APPS_TO_OWNER, user_id, organization_id, team_id, client=tx
        )
        for label, table, condition in _ROWS:
            statement = f'DELETE FROM {{schema_prefix}}"{table}" WHERE {condition}'
            if table == "ChatSession":
                rows = await query_raw_with_schema(
                    f'{statement} RETURNING "id"',
                    user_id,
                    organization_id,
                    team_id,
                    client=tx,
                )
                chat_ids = [row["id"] for row in rows]
                counts[label] = len(chat_ids)
                continue
            counts[label] = await execute_raw_with_schema(
                statement, user_id, organization_id, team_id, client=tx
            )
    if chat_ids:
        # Their Otto session files, once the chats are gone for good. Waited
        # for: the erase-account command ends when its last step does, and
        # would take a background task with it.
        await delete_session_files(user_id, chat_ids)
    return counts


async def _delete_memory(
    user_id: str, organization_id: str, team_id: str | None
) -> int:
    """Their memory scopes' crons and graphs; how many graphs there were. A
    scheduler or memory store that can't be reached raises, so the removal
    stops before anything else goes."""
    scopes = await query_raw_with_schema(
        _MEMORY_SCOPES, user_id, organization_id, team_id, model=MemoryScope
    )
    if not scopes:
        return 0
    scheduler = get_scheduler_client()
    for scope in scopes:
        await scheduler.remove_scope_memory_jobs(scope=scope)
    return await delete_memory_graphs({scope.group_id for scope in scopes})


async def _delete_stored_files(
    user_id: str, organization_id: str, team_id: str | None, *, strict: bool
) -> int:
    """Their workspace files' contents, before the rows that point at them.
    Each storage counts contents already gone as deleted (GCS's 404,
    `is_not_found_error`). One that can't be deleted is logged; a removal
    goes on without it, as deleting a single file does, while with *strict*
    the rest are tried and then `StoredFilesNotDeletedError` stops the
    caller before the rows that would find it again go."""
    files = await query_raw_with_schema(_FILES, user_id, organization_id, team_id)
    if not files:
        return 0
    storage = await get_workspace_storage()
    deleted = 0
    for file in files:
        try:
            await storage.delete(file["storagePath"])
            deleted += 1
        except Exception as e:
            logger.warning(
                f"Could not delete workspace file {file['id']} of removed member "
                f"{user_id} from storage: {type(e).__name__}"
            )
    if strict and deleted < len(files):
        raise StoredFilesNotDeletedError(
            f"{len(files) - deleted} of {len(files)} stored files of member "
            f"{user_id} in organization {organization_id} are still in storage"
        )
    return deleted


async def _delete_runs(
    user_id: str,
    organization_id: str,
    team_id: str | None,
    hold: SoleOrgsHold | None,
) -> int:
    """Their runs, a batch to a transaction, each started by *hold*."""
    deleted = 0
    while True:
        async with transaction(timeout=ERASURE_TRANSACTION_TIMEOUT) as tx:
            if hold is not None:
                await hold(tx)
            batch = await execute_raw_with_schema(
                _EXECUTIONS, user_id, organization_id, team_id, client=tx
            )
        deleted += batch
        if batch < _EXECUTION_BATCH:
            return deleted
