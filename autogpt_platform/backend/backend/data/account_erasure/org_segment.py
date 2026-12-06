"""What a member had in a shared organization, deleted as they are removed.

Removing someone from an organization that isn't their personal one deletes
their part of it, as closing their account would: the workflows others there
use went to someone there first (`shared_agents.hand_over_in_org`), and the
rest goes here. Their workspace files leave storage first, then their runs, in
batches, then their other rows there in one transaction, in an order the
foreign keys accept. Their experts go too: only their owner can open one.
What they have in their other organizations stays.

Not deleted here yet: their memory and learned skills in the organization,
and OAuth apps or skill listings they own there.
"""

import logging
from datetime import timedelta

from backend.data.db import execute_raw_with_schema, query_raw_with_schema, transaction
from backend.util.workspace_storage import get_workspace_storage

logger = logging.getLogger(__name__)

_TRANSACTION_TIMEOUT = timedelta(minutes=5)
_EXECUTION_BATCH = 200

# In every statement: $1 = the member, $2 = the organization.
_IN_ORG = '"userId" = $1 AND "organizationId" = $2'
_THEIR_GRAPHS = (
    '(SELECT "id" FROM {schema_prefix}"AgentGraph" '
    'WHERE "userId" = $1 AND "organizationId" = $2)'
)
_CHATS_IN_ORG = (
    '(SELECT "id" FROM {schema_prefix}"ChatSession" WHERE "organizationId" = $2)'
)
_IN_THEIR_WORKSPACE = (
    '"organizationId" = $2 AND "workspaceId" IN '
    '(SELECT "id" FROM {schema_prefix}"UserWorkspace" WHERE "userId" = $1)'
)
# Listings of the workflows that are deleted, even one listed outside the org.
_THEIR_LISTINGS = (
    '"owningUserId" = $1 AND ("owningOrgId" = $2 '
    f'OR "agentGraphId" IN {_THEIR_GRAPHS})'
)
_FILES = """
    SELECT f."id", f."storagePath"
      FROM {schema_prefix}"UserWorkspaceFile" f
      JOIN {schema_prefix}"UserWorkspace" w ON w."id" = f."workspaceId"
     WHERE w."userId" = $1 AND f."organizationId" = $2 AND NOT f."isDeleted"
"""
_EXECUTIONS = f"""
    DELETE FROM {{schema_prefix}}"AgentGraphExecution" WHERE "id" IN (
        SELECT "id" FROM {{schema_prefix}}"AgentGraphExecution"
         WHERE "userId" = $1 AND "organizationId" = $2
         LIMIT {_EXECUTION_BATCH})
"""

# (label, table, condition), in order.
_ROWS: list[tuple[str, str, str]] = [
    # Their search entries for what goes below, while it can still be found.
    (
        "search_entries",
        "UnifiedContentEmbedding",
        '"userId" = $1 AND ('
        f'("contentType" = \'CHAT_SESSION\' AND "contentId" IN {_CHATS_IN_ORG})'
        ' OR ("contentType" = \'WORKSPACE_FILE\' AND "contentId" IN '
        '(SELECT "id" FROM {schema_prefix}"UserWorkspaceFile" '
        'WHERE "organizationId" = $2))'
        ' OR ("contentType" = \'LIBRARY_AGENT\' AND "contentId" IN '
        '(SELECT "id" FROM {schema_prefix}"LibraryAgent" '
        'WHERE "organizationId" = $2)))',
    ),
    (
        "listing_search_entries",
        "UnifiedContentEmbedding",
        '"contentType" = \'STORE_AGENT\' AND "contentId" IN '
        '(SELECT v."id" FROM {schema_prefix}"StoreListingVersion" v '
        'JOIN {schema_prefix}"StoreListing" l ON l."id" = v."storeListingId" '
        'WHERE l."owningUserId" = $1 AND (l."owningOrgId" = $2 '
        f'OR l."agentGraphId" IN {_THEIR_GRAPHS}))',
    ),
    # Their place in other people's chats there; their own chats' goes with
    # those chats, whose messages, shared files and links cascade.
    (
        "chat_participations",
        "ChatSessionParticipant",
        f'"userId" = $1 AND "sessionId" IN {_CHATS_IN_ORG}',
    ),
    ("chats", "ChatSession", _IN_ORG),
    (
        "credentials",
        "IntegrationCredential",
        '"ownerType" = \'USER\' AND "ownerId" = $1 AND "organizationId" = $2',
    ),
    # Grants, library entries, presets and listing versions hold a workflow
    # (ON DELETE RESTRICT), so they go before the workflows.
    ("graph_grants", "AgentGraphGrant", f'"agentGraphId" IN {_THEIR_GRAPHS}'),
    ("library_agents", "LibraryAgent", _IN_ORG),
    # A preset's saved inputs would outlive it (ON DELETE SET NULL).
    (
        "preset_inputs",
        "AgentNodeExecutionInputOutput",
        '"agentPresetId" IN (SELECT "id" FROM {schema_prefix}"AgentPreset" '
        f"WHERE {_IN_ORG})",
    ),
    ("presets", "AgentPreset", _IN_ORG),
    (
        "notification_events",
        "NotificationEvent",
        '"userNotificationBatchId" IN (SELECT "id" FROM '
        f'{{schema_prefix}}"UserNotificationBatch" WHERE {_IN_ORG})',
    ),
    ("notification_batches", "UserNotificationBatch", _IN_ORG),
    ("webhooks", "IntegrationWebhook", _IN_ORG),
    ("listings", "StoreListing", _THEIR_LISTINGS),
    # Their nodes cascade; their runs went first.
    ("workflows", "AgentGraph", _IN_ORG),
    ("library_folders", "LibraryFolder", _IN_ORG),
    ("experts", "Expert", '"ownerUserId" = $1 AND "organizationId" = $2'),
    ("expert_pods", "ExpertPod", _IN_ORG),
    ("workspace_files", "UserWorkspaceFile", _IN_THEIR_WORKSPACE),
    ("workspace_folders", "UserWorkspaceFolder", _IN_THEIR_WORKSPACE),
    ("pending_reviews", "PendingHumanReview", _IN_ORG),
    ("alerts", "AlertCondition", _IN_ORG),
    ("builder_searches", "BuilderSearchHistory", _IN_ORG),
    ("activity", "ActivityEvent", _IN_ORG),
]


async def delete_org_segment(user_id: str, organization_id: str) -> dict[str, int]:
    """Delete what the member still has in the organization once what others
    use there has been handed over. Returns how much went, by kind."""
    counts = {
        "stored_files": await _delete_stored_files(user_id, organization_id),
        "runs": await _delete_runs(user_id, organization_id),
    }
    async with transaction(timeout=_TRANSACTION_TIMEOUT) as tx:
        for label, table, condition in _ROWS:
            counts[label] = await execute_raw_with_schema(
                f'DELETE FROM {{schema_prefix}}"{table}" WHERE {condition}',
                user_id,
                organization_id,
                client=tx,
            )
    return counts


async def _delete_stored_files(user_id: str, organization_id: str) -> int:
    """Their workspace files' contents, before the rows that point at them.
    One that can't be deleted is logged and left: the removal goes on, as
    deleting a single file does."""
    files = await query_raw_with_schema(_FILES, user_id, organization_id)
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
    return deleted


async def _delete_runs(user_id: str, organization_id: str) -> int:
    deleted = 0
    while True:
        batch = await execute_raw_with_schema(_EXECUTIONS, user_id, organization_id)
        deleted += batch
        if batch < _EXECUTION_BATCH:
            return deleted
