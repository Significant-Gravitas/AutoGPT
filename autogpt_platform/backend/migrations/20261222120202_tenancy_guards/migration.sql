-- The tenancy guard triggers on low-write tables. Each refuses a row whose
-- owner is not a live member where the row lives, or whose place disagrees with
-- what it hangs off (its workflow, listing, chat, run, folder or source run);
-- the workspace guards also make a workspace row's scope immutable. A server
-- older than the code that writes every row in its place writes rows they
-- refuse, so they come only once no such server runs. AgentGraphExecution and
-- ChatSession, high-write tables, get no guard: the app creates their rows
-- behind the tenancy locks.
--
-- Each guard function ships once, in its final form, with its search path set
-- to the app schema as 20260827130000 and 20260827140000 set it.
--
-- 20261222120000_fill_rows_the_rollout_left placed every workspace row it
-- could first: once enforce_workspace_artifact_scope stands, a row's scope
-- can't change, so nothing could place one afterwards.
--
-- The file is one transaction, so each table it adds a trigger to stays closed
-- to writes (not reads: CREATE OR REPLACE TRIGGER takes a SHARE ROW EXCLUSIVE
-- lock) until the end. The least written tables come first and the busiest
-- last, so those are closed the shortest time.

-- Each try waits at most half a second for a lock, well under Postgres's 1 s
-- deadlock check, so that when the file and a write of the app's wait on each
-- other, the file gives way and the write goes on. A lock not granted in time
-- rolls the try back, which frees what it locked, and the file tries again half
-- a second later. After 40 tries, about 40 s, it stops with nothing changed:
-- end the transaction that holds the table, mark this migration rolled back
-- (prisma migrate resolve --rolled-back) and deploy again.
DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN
SET LOCAL lock_timeout = '500ms';

-- From 20260826120000_org_single_owner, lines 197-265 and 290-394.
-- enforce_store_listing_version_tenancy (lines 267-288) is defined below in
-- its final form, from 20260826210000_scope_execution_notifications.

-- lock_org_member_tenancy_change and lock_team_member_tenancy_change are
-- defined in 20261219140200_membership_tenancy_locks.


CREATE OR REPLACE FUNCTION enforce_agent_graph_grant_tenancy()
RETURNS TRIGGER AS $$
DECLARE
    graph_org_id TEXT;
    principal_org_id TEXT;
BEGIN
    SELECT "organizationId" INTO graph_org_id
    FROM "AgentGraph"
    WHERE id = NEW."agentGraphId"
    ORDER BY version DESC
    LIMIT 1
    FOR UPDATE;
    IF NEW."principalType" = 'TEAM' THEN
        SELECT "orgId" INTO principal_org_id
        FROM "Team"
        WHERE id = NEW."principalId" AND "archivedAt" IS NULL
        FOR UPDATE;
    END IF;
    IF graph_org_id IS DISTINCT FROM NEW."organizationId"
       OR (NEW."principalType" = 'TEAM'
           AND principal_org_id IS DISTINCT FROM NEW."organizationId") THEN
        RAISE EXCEPTION 'grant tenancy must match its graph and principal'
            USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

CREATE OR REPLACE FUNCTION enforce_owned_library_agent_tenancy()
RETURNS TRIGGER AS $$
DECLARE
    graph_user_id TEXT;
    graph_org_id TEXT;
    graph_team_id TEXT;
BEGIN
    IF NOT NEW."isCreatedByUser" THEN
        RETURN NEW;
    END IF;
    SELECT "userId", "organizationId", "teamId"
    INTO graph_user_id, graph_org_id, graph_team_id
    FROM "AgentGraph"
    WHERE id = NEW."agentGraphId" AND version = NEW."agentGraphVersion"
    FOR UPDATE;
    IF graph_user_id IS DISTINCT FROM NEW."userId"
       OR graph_org_id IS DISTINCT FROM NEW."organizationId"
       OR graph_team_id IS DISTINCT FROM NEW."teamId" THEN
        RAISE EXCEPTION 'owned library entry tenancy must match its graph'
            USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

CREATE OR REPLACE FUNCTION lock_expert_workflow_graph()
RETURNS TRIGGER AS $$
DECLARE
    graph_lock_id TEXT;
BEGIN
    IF NEW."libraryAgentId" IS NULL THEN
        RETURN NEW;
    END IF;
    SELECT "agentGraphId" INTO graph_lock_id
    FROM "LibraryAgent"
    WHERE id = NEW."libraryAgentId"
    FOR UPDATE;
    IF graph_lock_id IS NOT NULL THEN
        PERFORM 1 FROM "AgentGraph" WHERE id = graph_lock_id FOR UPDATE;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

CREATE OR REPLACE FUNCTION enforce_live_team_member_owner()
RETURNS TRIGGER AS $$
DECLARE
    owner_org_id TEXT;
BEGIN
    IF NEW.status <> 'ACTIVE' THEN
        RETURN NEW;
    END IF;

    PERFORM 1 FROM "User" WHERE id = NEW."userId" FOR UPDATE;
    SELECT "orgId" INTO owner_org_id FROM "Team" WHERE id = NEW."teamId";
    PERFORM 1 FROM "Organization" WHERE id = owner_org_id FOR UPDATE;
    PERFORM 1 FROM "Team"
    WHERE id = NEW."teamId" AND "orgId" = owner_org_id FOR UPDATE;
    IF owner_org_id IS NULL OR NOT EXISTS (
        SELECT 1
        FROM "OrgMember" member
        JOIN "Organization" org ON org.id = member."orgId"
        WHERE member."orgId" = owner_org_id
          AND member."userId" = NEW."userId"
          AND member.status = 'ACTIVE'
          AND org."deletedAt" IS NULL
    ) THEN
        RAISE EXCEPTION 'workspace member lacks an active organization membership'
            USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

-- From 20260827140000_harden_tenant_owner_trigger, lines 1-98: the final
-- enforce_live_tenant_resource_owner, which also holds a row a team or the
-- organization owns (it names no person, so no membership check reaches it)
-- to a team of its own organization, and a restricted API key's other team
-- column to one too.

CREATE OR REPLACE FUNCTION enforce_live_tenant_resource_owner()
RETURNS TRIGGER AS $$
DECLARE
    graph_lock_id TEXT;
    owner_org_id TEXT;
    owner_user_id TEXT;
    owner_team_id TEXT;
BEGIN
    IF TG_TABLE_NAME = 'AgentGraphExecution'
       AND TG_OP = 'UPDATE'
       AND to_jsonb(NEW)->>'executionStatus' IN (
           'COMPLETED', 'FAILED', 'TERMINATED'
       )
       AND to_jsonb(NEW)->>'userId'
           IS NOT DISTINCT FROM to_jsonb(OLD)->>'userId'
       AND to_jsonb(NEW)->>'organizationId'
           IS NOT DISTINCT FROM to_jsonb(OLD)->>'organizationId'
       AND to_jsonb(NEW)->>'teamId'
           IS NOT DISTINCT FROM to_jsonb(OLD)->>'teamId' THEN
        RETURN NEW;
    END IF;

    owner_org_id := COALESCE(
        to_jsonb(NEW)->>'organizationId',
        to_jsonb(NEW)->>'owningOrgId'
    );
    owner_team_id := COALESCE(
        to_jsonb(NEW)->>'teamIdRestriction',
        to_jsonb(NEW)->>'teamId'
    );
    IF owner_org_id IS NULL AND owner_team_id IS NOT NULL THEN
        RAISE EXCEPTION 'team-scoped resource requires organization tenancy'
            USING ERRCODE = '23514';
    END IF;
    IF owner_org_id IS NULL THEN
        RETURN NEW;
    END IF;

    owner_user_id := COALESCE(
        to_jsonb(NEW)->>'userId',
        to_jsonb(NEW)->>'ownerUserId',
        to_jsonb(NEW)->>'owningUserId'
    );
    IF owner_user_id IS NULL THEN
        IF owner_team_id IS NOT NULL THEN
            PERFORM 1 FROM "Team"
            WHERE id = owner_team_id AND "orgId" = owner_org_id
            FOR SHARE;
            IF NOT FOUND THEN
                RAISE EXCEPTION 'resource team must belong to its organization'
                    USING ERRCODE = '23514';
            END IF;
        END IF;
        RETURN NEW;
    END IF;

    PERFORM 1 FROM "User" WHERE id = owner_user_id FOR SHARE;
    PERFORM 1 FROM "Organization" WHERE id = owner_org_id FOR SHARE;
    IF NOT EXISTS (
        SELECT 1
        FROM "OrgMember" member
        JOIN "Organization" org ON org.id = member."orgId"
        WHERE member."orgId" = owner_org_id
          AND member."userId" = owner_user_id
          AND member.status = 'ACTIVE'
          AND org."deletedAt" IS NULL
    ) THEN
        RAISE EXCEPTION 'resource owner lacks an active organization membership'
            USING ERRCODE = '23514';
    END IF;

    IF owner_team_id IS NOT NULL THEN
        PERFORM 1 FROM "Team"
        WHERE id = owner_team_id AND "orgId" = owner_org_id
        FOR SHARE;
    END IF;
    IF owner_team_id IS NOT NULL AND NOT EXISTS (
        SELECT 1
        FROM "TeamMember" member
        JOIN "Team" team ON team.id = member."teamId"
        WHERE member."teamId" = owner_team_id
          AND member."userId" = owner_user_id
          AND member.status = 'ACTIVE'
          AND team."orgId" = owner_org_id
          AND team."archivedAt" IS NULL
    ) THEN
        RAISE EXCEPTION 'resource owner lacks an active workspace membership'
            USING ERRCODE = '23514';
    END IF;
    -- An API key names a team twice, the same one as the code writes it: a
    -- restricted key's other team must be a team of its organization too.
    IF TG_TABLE_NAME = 'APIKey'
       AND to_jsonb(NEW)->>'teamIdRestriction' IS NOT NULL
       AND to_jsonb(NEW)->>'teamId' IS NOT NULL
       AND to_jsonb(NEW)->>'teamId' <> to_jsonb(NEW)->>'teamIdRestriction' THEN
        PERFORM 1 FROM "Team"
        WHERE id = to_jsonb(NEW)->>'teamId' AND "orgId" = owner_org_id
        FOR SHARE;
        IF NOT FOUND THEN
            RAISE EXCEPTION 'resource team must belong to its organization'
                USING ERRCODE = '23514';
        END IF;
    END IF;

    graph_lock_id := COALESCE(
        to_jsonb(NEW)->>'agentGraphId',
        CASE WHEN TG_TABLE_NAME = 'AgentGraph' THEN to_jsonb(NEW)->>'id' END
    );
    IF graph_lock_id IS NOT NULL THEN
        PERFORM 1 FROM "AgentGraph" WHERE id = graph_lock_id FOR SHARE;
    END IF;
    IF TG_TABLE_NAME = 'StoreListing' AND NOT EXISTS (
        SELECT 1 FROM "AgentGraph"
        WHERE id = graph_lock_id AND "organizationId" = owner_org_id
    ) THEN
        RAISE EXCEPTION 'store listing tenancy must match its graph'
            USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- From 20260826210000_scope_execution_notifications, lines 32-55.

CREATE OR REPLACE FUNCTION enforce_store_listing_version_tenancy()
RETURNS TRIGGER AS $$
DECLARE
    graph_org_id TEXT;
    graph_team_id TEXT;
    listing_org_id TEXT;
BEGIN
    SELECT "organizationId", "teamId" INTO graph_org_id, graph_team_id
    FROM "AgentGraph"
    WHERE id = NEW."agentGraphId" AND version = NEW."agentGraphVersion"
    FOR UPDATE;
    SELECT "owningOrgId" INTO listing_org_id
    FROM "StoreListing"
    WHERE id = NEW."storeListingId";
    IF NEW."organizationId" IS DISTINCT FROM graph_org_id
       OR NEW."teamId" IS DISTINCT FROM graph_team_id
       OR NEW."organizationId" IS DISTINCT FROM listing_org_id THEN
        RAISE EXCEPTION 'listing version tenancy must match its graph and listing'
            USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

-- From 20260826180000_scope_workspace_artifacts, lines 98-380.

CREATE OR REPLACE FUNCTION enforce_workspace_artifact_scope()
RETURNS TRIGGER AS $$
DECLARE
    owner_user_id TEXT;
    source_user_id TEXT;
    source_org_id TEXT;
    source_team_id TEXT;
    folder_workspace_id TEXT;
    folder_org_id TEXT;
    folder_team_id TEXT;
    folder_scope_resolved BOOLEAN;
BEGIN
    IF TG_OP = 'UPDATE' AND (
        NEW."workspaceId" IS DISTINCT FROM OLD."workspaceId"
        OR NEW."organizationId" IS DISTINCT FROM OLD."organizationId"
        OR NEW."teamId" IS DISTINCT FROM OLD."teamId"
        OR NEW."sessionId" IS DISTINCT FROM OLD."sessionId"
        OR NEW."executionId" IS DISTINCT FROM OLD."executionId"
        OR NEW."scopeResolved" IS DISTINCT FROM OLD."scopeResolved"
        OR NEW."isUserGlobalConfig" IS DISTINCT FROM OLD."isUserGlobalConfig"
    ) THEN
        RAISE EXCEPTION 'workspace artifact scope is immutable'
            USING ERRCODE = '23514';
    END IF;

    IF NOT NEW."scopeResolved" THEN
        IF TG_OP = 'INSERT' THEN
            RAISE EXCEPTION 'new workspace artifacts require resolved scope'
                USING ERRCODE = '23514';
        END IF;
        NEW."scopeKey" := '__legacy_quarantine__';
        RETURN NEW;
    END IF;

    IF NEW."isUserGlobalConfig" THEN
        IF NEW."organizationId" IS NOT NULL
           OR NEW."teamId" IS NOT NULL
           OR NEW."sessionId" IS NOT NULL
           OR NEW."executionId" IS NOT NULL
           OR NEW."folderId" IS NOT NULL THEN
            RAISE EXCEPTION 'user-global config cannot carry tenant scope'
                USING ERRCODE = '23514';
        END IF;
        NEW."scopeKey" := '__user_global__';
        RETURN NEW;
    END IF;

    IF NEW."teamId" IS NOT NULL AND NEW."organizationId" IS NULL THEN
        RAISE EXCEPTION 'workspace artifact team requires organization'
            USING ERRCODE = '23514';
    END IF;
    IF NEW."sessionId" IS NOT NULL AND NEW."executionId" IS NOT NULL THEN
        RAISE EXCEPTION 'workspace artifact cannot have two sources'
            USING ERRCODE = '23514';
    END IF;

    SELECT "userId" INTO owner_user_id
    FROM "UserWorkspace"
    WHERE id = NEW."workspaceId"
    FOR KEY SHARE;
    IF owner_user_id IS NULL THEN
        RAISE EXCEPTION 'workspace artifact requires an owning workspace'
            USING ERRCODE = '23503';
    END IF;

    IF NEW."organizationId" IS NOT NULL THEN
        PERFORM pg_advisory_xact_lock_shared(hashtextextended(
            'tenancy:org-user:' || NEW."organizationId" || ':' || owner_user_id, 0
        ));
        PERFORM pg_advisory_xact_lock_shared(hashtextextended(
            'tenancy:org:' || NEW."organizationId", 0
        ));
        IF NEW."teamId" IS NOT NULL THEN
            PERFORM pg_advisory_xact_lock_shared(hashtextextended(
                'tenancy:team:' || NEW."teamId", 0
            ));
        END IF;
        IF NOT EXISTS (
            SELECT 1
            FROM "OrgMember" member
            JOIN "Organization" org ON org.id = member."orgId"
            WHERE member."orgId" = NEW."organizationId"
              AND member."userId" = owner_user_id
              AND member.status = 'ACTIVE'
              AND org."deletedAt" IS NULL
        ) THEN
            RAISE EXCEPTION 'workspace artifact owner lacks live organization access'
                USING ERRCODE = '23514';
        END IF;
        IF NEW."teamId" IS NOT NULL AND NOT EXISTS (
            SELECT 1
            FROM "TeamMember" member
            JOIN "Team" team ON team.id = member."teamId"
            WHERE member."teamId" = NEW."teamId"
              AND member."userId" = owner_user_id
              AND member.status = 'ACTIVE'
              AND team."orgId" = NEW."organizationId"
              AND team."archivedAt" IS NULL
        ) THEN
            RAISE EXCEPTION 'workspace artifact owner lacks live workspace access'
                USING ERRCODE = '23514';
        END IF;
    END IF;

    IF NEW."sessionId" IS NOT NULL THEN
        SELECT "userId", "organizationId", "teamId"
        INTO source_user_id, source_org_id, source_team_id
        FROM "ChatSession"
        WHERE id = NEW."sessionId"
        FOR KEY SHARE;
        IF (source_user_id, source_org_id, source_team_id) IS DISTINCT FROM
           (owner_user_id, NEW."organizationId", NEW."teamId") THEN
            RAISE EXCEPTION 'workspace artifact session scope mismatch'
                USING ERRCODE = '23514';
        END IF;
    END IF;

    IF NEW."executionId" IS NOT NULL THEN
        SELECT "userId", "organizationId", "teamId"
        INTO source_user_id, source_org_id, source_team_id
        FROM "AgentGraphExecution"
        WHERE id = NEW."executionId"
        FOR KEY SHARE;
        IF (source_user_id, source_org_id, source_team_id) IS DISTINCT FROM
           (owner_user_id, NEW."organizationId", NEW."teamId") THEN
            RAISE EXCEPTION 'workspace artifact execution scope mismatch'
                USING ERRCODE = '23514';
        END IF;
    END IF;

    IF NEW."folderId" IS NOT NULL THEN
        SELECT "workspaceId", "organizationId", "teamId", "scopeResolved"
        INTO folder_workspace_id, folder_org_id, folder_team_id, folder_scope_resolved
        FROM "UserWorkspaceFolder"
        WHERE id = NEW."folderId" AND "isDeleted" = false
        FOR KEY SHARE;
        IF NOT COALESCE(folder_scope_resolved, false)
           OR (folder_workspace_id, folder_org_id, folder_team_id) IS DISTINCT FROM
              (NEW."workspaceId", NEW."organizationId", NEW."teamId") THEN
            RAISE EXCEPTION 'workspace artifact folder scope mismatch'
                USING ERRCODE = '23514';
        END IF;
    END IF;

    NEW."scopeKey" := COALESCE(NEW."organizationId", '__personal__')
        || ':' || COALESCE(NEW."teamId", '__org__');
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

CREATE OR REPLACE FUNCTION enforce_workspace_folder_scope()
RETURNS TRIGGER AS $$
DECLARE
    owner_user_id TEXT;
    parent_workspace_id TEXT;
    parent_org_id TEXT;
    parent_team_id TEXT;
    parent_scope_resolved BOOLEAN;
BEGIN
    IF TG_OP = 'UPDATE' AND (
        NEW."workspaceId" IS DISTINCT FROM OLD."workspaceId"
        OR NEW."organizationId" IS DISTINCT FROM OLD."organizationId"
        OR NEW."teamId" IS DISTINCT FROM OLD."teamId"
        OR NEW."scopeResolved" IS DISTINCT FROM OLD."scopeResolved"
    ) THEN
        RAISE EXCEPTION 'workspace folder scope is immutable'
            USING ERRCODE = '23514';
    END IF;
    IF NOT NEW."scopeResolved" THEN
        IF TG_OP = 'INSERT' THEN
            RAISE EXCEPTION 'new workspace folders require resolved scope'
                USING ERRCODE = '23514';
        END IF;
        NEW."scopeKey" := '__legacy_quarantine__';
        RETURN NEW;
    END IF;
    IF NEW."teamId" IS NOT NULL AND NEW."organizationId" IS NULL THEN
        RAISE EXCEPTION 'workspace folder team requires organization'
            USING ERRCODE = '23514';
    END IF;
    SELECT "userId" INTO owner_user_id
    FROM "UserWorkspace"
    WHERE id = NEW."workspaceId"
    FOR KEY SHARE;
    IF owner_user_id IS NULL THEN
        RAISE EXCEPTION 'workspace folder requires an owning workspace'
            USING ERRCODE = '23503';
    END IF;
    IF NEW."organizationId" IS NOT NULL THEN
        PERFORM pg_advisory_xact_lock_shared(hashtextextended(
            'tenancy:org-user:' || NEW."organizationId" || ':' || owner_user_id, 0
        ));
        PERFORM pg_advisory_xact_lock_shared(hashtextextended(
            'tenancy:org:' || NEW."organizationId", 0
        ));
        IF NEW."teamId" IS NOT NULL THEN
            PERFORM pg_advisory_xact_lock_shared(hashtextextended(
                'tenancy:team:' || NEW."teamId", 0
            ));
        END IF;
        IF NOT EXISTS (
            SELECT 1
            FROM "OrgMember" member
            JOIN "Organization" org ON org.id = member."orgId"
            WHERE member."orgId" = NEW."organizationId"
              AND member."userId" = owner_user_id
              AND member.status = 'ACTIVE'
              AND org."deletedAt" IS NULL
        ) THEN
            RAISE EXCEPTION 'workspace folder owner lacks live organization access'
                USING ERRCODE = '23514';
        END IF;
        IF NEW."teamId" IS NOT NULL AND NOT EXISTS (
            SELECT 1
            FROM "TeamMember" member
            JOIN "Team" team ON team.id = member."teamId"
            WHERE member."teamId" = NEW."teamId"
              AND member."userId" = owner_user_id
              AND member.status = 'ACTIVE'
              AND team."orgId" = NEW."organizationId"
              AND team."archivedAt" IS NULL
        ) THEN
            RAISE EXCEPTION 'workspace folder owner lacks live workspace access'
                USING ERRCODE = '23514';
        END IF;
    END IF;
    IF NEW."parentId" IS NOT NULL THEN
        SELECT "workspaceId", "organizationId", "teamId", "scopeResolved"
        INTO parent_workspace_id, parent_org_id, parent_team_id, parent_scope_resolved
        FROM "UserWorkspaceFolder"
        WHERE id = NEW."parentId" AND "isDeleted" = false
        FOR KEY SHARE;
        IF NOT COALESCE(parent_scope_resolved, false)
           OR (parent_workspace_id, parent_org_id, parent_team_id) IS DISTINCT FROM
              (NEW."workspaceId", NEW."organizationId", NEW."teamId") THEN
            RAISE EXCEPTION 'workspace folder parent scope mismatch'
                USING ERRCODE = '23514';
        END IF;
    END IF;
    NEW."scopeKey" := COALESCE(NEW."organizationId", '__personal__')
        || ':' || COALESCE(NEW."teamId", '__org__');
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

CREATE OR REPLACE FUNCTION enforce_shared_workspace_file_scope()
RETURNS TRIGGER AS $$
DECLARE
    parent_user_id TEXT;
    parent_org_id TEXT;
    parent_team_id TEXT;
    file_user_id TEXT;
    file_org_id TEXT;
    file_team_id TEXT;
    file_scope_resolved BOOLEAN;
BEGIN
    IF TG_TABLE_NAME = 'SharedChatFile' THEN
        SELECT "userId", "organizationId", "teamId"
        INTO parent_user_id, parent_org_id, parent_team_id
        FROM "ChatSession" WHERE id = NEW."sessionId" FOR KEY SHARE;
    ELSE
        SELECT "userId", "organizationId", "teamId"
        INTO parent_user_id, parent_org_id, parent_team_id
        FROM "AgentGraphExecution" WHERE id = NEW."executionId" FOR KEY SHARE;
    END IF;
    SELECT workspace."userId", file."organizationId", file."teamId", file."scopeResolved"
    INTO file_user_id, file_org_id, file_team_id, file_scope_resolved
    FROM "UserWorkspaceFile" file
    JOIN "UserWorkspace" workspace ON workspace.id = file."workspaceId"
    WHERE file.id = NEW."fileId" AND file."isDeleted" = false
    FOR KEY SHARE OF file;
    IF NOT COALESCE(file_scope_resolved, false)
       OR (file_user_id, file_org_id, file_team_id) IS DISTINCT FROM
          (parent_user_id, parent_org_id, parent_team_id) THEN
        RAISE EXCEPTION 'shared workspace file scope mismatch'
            USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

-- From 20260826210000_scope_execution_notifications, lines 73-122.

CREATE OR REPLACE FUNCTION enforce_alert_condition_scope()
RETURNS TRIGGER AS $$
DECLARE
    execution_user_id TEXT;
    execution_organization_id TEXT;
    execution_team_id TEXT;
BEGIN
    IF TG_OP = 'UPDATE' AND (
        OLD."organizationId" IS DISTINCT FROM NEW."organizationId"
        OR OLD."teamId" IS DISTINCT FROM NEW."teamId"
        OR OLD."sourceGraphExecutionId" IS DISTINCT FROM NEW."sourceGraphExecutionId"
        OR OLD."userId" IS DISTINCT FROM NEW."userId"
    ) THEN
        RAISE EXCEPTION 'alert authorization provenance is immutable';
    END IF;

    IF NEW."teamId" IS NOT NULL AND NEW."organizationId" IS NULL THEN
        RAISE EXCEPTION 'alert team scope requires an organization';
    END IF;

    IF NEW."organizationId" IS NOT NULL
       AND NEW."sourceGraphExecutionId" IS NULL THEN
        RAISE EXCEPTION 'organization alert requires a source execution';
    END IF;

    IF TG_OP = 'UPDATE' OR NEW."sourceGraphExecutionId" IS NULL THEN
        RETURN NEW;
    END IF;

    SELECT "userId", "organizationId", "teamId"
    INTO execution_user_id, execution_organization_id, execution_team_id
    FROM "AgentGraphExecution"
    WHERE "id" = NEW."sourceGraphExecutionId"
      AND "isDeleted" = FALSE
    FOR SHARE;

    IF NOT FOUND THEN
        RAISE EXCEPTION 'alert source execution does not exist';
    END IF;

    IF NEW."userId" IS DISTINCT FROM execution_user_id
       OR NEW."organizationId" IS DISTINCT FROM execution_organization_id
       OR NEW."teamId" IS DISTINCT FROM execution_team_id THEN
        RAISE EXCEPTION 'alert source execution scope mismatch';
    END IF;

    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

-- From 20260827130000_schema_safe_trigger_search_paths, lines 1-29, for the
-- functions above.

DO $$
DECLARE
    app_schema TEXT := current_schema();
    function_name TEXT;
BEGIN
    FOREACH function_name IN ARRAY ARRAY[
        'enforce_live_tenant_resource_owner',
        'lock_org_member_tenancy_change',
        'lock_team_member_tenancy_change',
        'enforce_store_listing_version_tenancy',
        'enforce_agent_graph_grant_tenancy',
        'enforce_owned_library_agent_tenancy',
        'lock_expert_workflow_graph',
        'enforce_live_team_member_owner',
        'enforce_workspace_artifact_scope',
        'enforce_workspace_folder_scope',
        'enforce_shared_workspace_file_scope',
        'enforce_alert_condition_scope'
    ]
    LOOP
        EXECUTE format(
            'ALTER FUNCTION %I.%I() SET search_path = pg_catalog, %I, pg_temp',
            app_schema,
            function_name,
            app_schema
        );
    END LOOP;
END $$;

-- The triggers, from 20260826120000_org_single_owner lines 396-421 and
-- 428-476, 20260826180000_scope_workspace_artifacts lines 382-400 and
-- 20260826210000_scope_execution_notifications lines 57-60 and 124-126, in
-- their final forms. The membership lock triggers are in
-- 20261219140200_membership_tenancy_locks.

CREATE OR REPLACE TRIGGER "AlertCondition_execution_scope_guard"
BEFORE INSERT OR UPDATE ON "AlertCondition"
FOR EACH ROW EXECUTE FUNCTION enforce_alert_condition_scope();

CREATE OR REPLACE TRIGGER enforce_listing_version_tenancy
BEFORE INSERT OR UPDATE OF "agentGraphId", "agentGraphVersion", "storeListingId", "organizationId", "teamId"
ON "StoreListingVersion" FOR EACH ROW EXECUTE FUNCTION enforce_store_listing_version_tenancy();

CREATE OR REPLACE TRIGGER enforce_live_tenant_owner
BEFORE INSERT OR UPDATE OF "owningUserId", "owningOrgId"
ON "StoreListing" FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner();

CREATE OR REPLACE TRIGGER enforce_graph_grant_tenancy
BEFORE INSERT OR UPDATE OF "agentGraphId", "principalType", "principalId", "organizationId"
ON "AgentGraphGrant" FOR EACH ROW EXECUTE FUNCTION enforce_agent_graph_grant_tenancy();

CREATE OR REPLACE TRIGGER lock_agent_graph
BEFORE INSERT OR UPDATE OF "libraryAgentId"
ON "ExpertWorkflow" FOR EACH ROW EXECUTE FUNCTION lock_expert_workflow_graph();

CREATE OR REPLACE TRIGGER enforce_shared_workspace_file_scope
BEFORE INSERT OR UPDATE OF "executionId", "fileId"
ON "SharedExecutionFile" FOR EACH ROW EXECUTE FUNCTION enforce_shared_workspace_file_scope();

CREATE OR REPLACE TRIGGER enforce_shared_workspace_file_scope
BEFORE INSERT OR UPDATE OF "sessionId", "fileId"
ON "SharedChatFile" FOR EACH ROW EXECUTE FUNCTION enforce_shared_workspace_file_scope();

CREATE OR REPLACE TRIGGER enforce_live_org_owner
BEFORE INSERT OR UPDATE OF "userId", "teamId", status
ON "TeamMember" FOR EACH ROW EXECUTE FUNCTION enforce_live_team_member_owner();

CREATE OR REPLACE TRIGGER enforce_live_tenant_owner
BEFORE INSERT OR UPDATE OF "userId", "organizationId", "teamId"
ON "IntegrationWebhook" FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner();

CREATE OR REPLACE TRIGGER enforce_live_tenant_owner
BEFORE INSERT OR UPDATE OF "userId", "organizationId", "teamId"
ON "AgentPreset" FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner();

CREATE OR REPLACE TRIGGER enforce_live_tenant_owner
BEFORE INSERT OR UPDATE OF "userId", "organizationId", "teamId"
ON "LibraryFolder" FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner();

CREATE OR REPLACE TRIGGER enforce_live_tenant_owner
BEFORE INSERT OR UPDATE OF "ownerUserId", "organizationId", "teamId"
ON "Expert" FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner();

CREATE OR REPLACE TRIGGER enforce_workspace_folder_scope
BEFORE INSERT OR UPDATE OF "workspaceId", "organizationId", "teamId", "scopeKey", "scopeResolved", "parentId"
ON "UserWorkspaceFolder" FOR EACH ROW EXECUTE FUNCTION enforce_workspace_folder_scope();

CREATE OR REPLACE TRIGGER enforce_live_tenant_owner
BEFORE INSERT OR UPDATE OF "userId", "organizationId", "teamId"
ON "AgentGraph" FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner();

CREATE OR REPLACE TRIGGER enforce_live_tenant_owner
BEFORE INSERT OR UPDATE OF "userId", "organizationId", "teamId"
ON "LibraryAgent" FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner();

CREATE OR REPLACE TRIGGER enforce_owned_library_agent_tenancy
BEFORE INSERT OR UPDATE OF "userId", "agentGraphId", "agentGraphVersion", "organizationId", "teamId", "isCreatedByUser"
ON "LibraryAgent" FOR EACH ROW EXECUTE FUNCTION enforce_owned_library_agent_tenancy();

CREATE OR REPLACE TRIGGER enforce_live_tenant_owner
BEFORE INSERT OR UPDATE OF "userId", "organizationId", "teamId", "teamIdRestriction"
ON "APIKey" FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner();

CREATE OR REPLACE TRIGGER enforce_workspace_artifact_scope
BEFORE INSERT OR UPDATE OF "workspaceId", "organizationId", "teamId", "sessionId", "executionId", "scopeKey", "scopeResolved", "isUserGlobalConfig", "folderId"
ON "UserWorkspaceFile" FOR EACH ROW EXECUTE FUNCTION enforce_workspace_artifact_scope();

RETURN;
EXCEPTION WHEN lock_not_available OR deadlock_detected THEN
  IF attempt = 40 THEN RAISE; END IF;
END;
PERFORM pg_sleep(0.5);
END LOOP; END $retry$;
