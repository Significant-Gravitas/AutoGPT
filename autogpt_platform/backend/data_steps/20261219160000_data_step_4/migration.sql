-- Data step 4: a required column, checks and keys validated, the guard
-- triggers on low-write tables, and General's memberships.
--
-- Moved here from the branch's own migrations when it took the landed
-- additive schema (20261218120000 to 20261218120313). Each part names the
-- branch migration it came from; the statements are that migration's own,
-- except where a comment says what changed.
--
-- Each guard function ships once, in its final form, with its search path set
-- to the app schema as 20260827130000 and 20260827140000 set it.
--
-- Before this step is cut into its own pull request into dev: validate each
-- key and check added NOT VALID in a file of its own, and fill any
-- LibraryAgent.scopeKey still null before making it required.
--
-- Before enforce_workspace_artifact_scope is created below, every workspace
-- file and folder must be placed: re-run data step 1's workspace placement
-- (20261219130000_data_step_1, which touches only rows still unplaced) for
-- rows an older server wrote during the rollout, or clean up anything still
-- set aside ("__legacy_quarantine__"). Once the guard stands, a row's scope
-- can't change, so nothing could place such a row afterwards.

-- From 20260826120000_org_single_owner, lines 71 and 73.

ALTER TABLE "LibraryAgent"
ALTER COLUMN "scopeKey" SET NOT NULL;

-- From 20260826120000_org_single_owner, lines 197-265 and 290-394.
-- enforce_store_listing_version_tenancy (lines 267-288) is defined below in
-- its final form, from 20260826210000_scope_execution_notifications.

CREATE OR REPLACE FUNCTION lock_org_member_tenancy_change()
RETURNS TRIGGER AS $$
DECLARE
    member_org_id TEXT;
    member_user_id TEXT;
BEGIN
    IF TG_OP = 'DELETE' THEN
        member_org_id := OLD."orgId";
        member_user_id := OLD."userId";
    ELSE
        member_org_id := NEW."orgId";
        member_user_id := NEW."userId";
    END IF;
    PERFORM pg_advisory_xact_lock(
        hashtextextended(
            'tenancy:org-user:' || member_org_id || ':' || member_user_id,
            0
        )
    );
    PERFORM pg_advisory_xact_lock(
        hashtextextended('tenancy:org:' || member_org_id, 0)
    );
    PERFORM 1 FROM "User" WHERE id = member_user_id FOR UPDATE;
    PERFORM 1 FROM "Organization" WHERE id = member_org_id FOR UPDATE;
    IF TG_OP = 'DELETE' THEN
        RETURN OLD;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

CREATE OR REPLACE FUNCTION lock_team_member_tenancy_change()
RETURNS TRIGGER AS $$
DECLARE
    member_org_id TEXT;
    member_team_id TEXT;
    member_user_id TEXT;
BEGIN
    IF TG_OP = 'DELETE' THEN
        member_team_id := OLD."teamId";
        member_user_id := OLD."userId";
    ELSE
        member_team_id := NEW."teamId";
        member_user_id := NEW."userId";
    END IF;
    SELECT "orgId" INTO member_org_id FROM "Team" WHERE id = member_team_id;
    PERFORM pg_advisory_xact_lock(
        hashtextextended(
            'tenancy:org-user:' || member_org_id || ':' || member_user_id,
            0
        )
    );
    PERFORM pg_advisory_xact_lock(
        hashtextextended('tenancy:org:' || member_org_id, 0)
    );
    PERFORM pg_advisory_xact_lock(
        hashtextextended('tenancy:team:' || member_team_id, 0)
    );
    PERFORM 1 FROM "User" WHERE id = member_user_id FOR UPDATE;
    PERFORM 1 FROM "Organization" WHERE id = member_org_id FOR UPDATE;
    PERFORM 1 FROM "Team" WHERE id = member_team_id FOR UPDATE;
    IF TG_OP = 'DELETE' THEN
        RETURN OLD;
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
SET search_path = pg_catalog, platform, pg_temp;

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
-- enforce_live_tenant_resource_owner.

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

-- From 20260826120000_org_single_owner, lines 396-421.
-- Without AgentGraphExecution and ChatSession, high-write tables whose
-- guard stays on the branch (20261219180000_branch_only_run_and_chat_guards).

DO $$
DECLARE
    table_name TEXT;
BEGIN
    FOREACH table_name IN ARRAY ARRAY[
        'AgentGraph',
        'LibraryAgent',
        'LibraryFolder',
        'AgentPreset',
        'IntegrationWebhook'
    ] LOOP
        EXECUTE format(
            'DROP TRIGGER IF EXISTS enforce_live_tenant_owner ON %I',
            table_name
        );
        EXECUTE format(
            'CREATE TRIGGER enforce_live_tenant_owner '
            'BEFORE INSERT OR UPDATE OF "userId", "organizationId", "teamId" '
            'ON %I FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner()',
            table_name
        );
    END LOOP;
END;
$$;

-- From 20260826120000_org_single_owner, lines 428-446.

DROP TRIGGER IF EXISTS a_lock_live_tenancy_change ON "OrgMember";
CREATE TRIGGER a_lock_live_tenancy_change
BEFORE INSERT OR UPDATE OR DELETE
ON "OrgMember" FOR EACH ROW EXECUTE FUNCTION lock_org_member_tenancy_change();

DROP TRIGGER IF EXISTS a_lock_live_tenancy_change ON "TeamMember";
CREATE TRIGGER a_lock_live_tenancy_change
BEFORE INSERT OR UPDATE OR DELETE
ON "TeamMember" FOR EACH ROW EXECUTE FUNCTION lock_team_member_tenancy_change();

DROP TRIGGER IF EXISTS enforce_live_tenant_owner ON "Expert";
CREATE TRIGGER enforce_live_tenant_owner
BEFORE INSERT OR UPDATE OF "ownerUserId", "organizationId", "teamId"
ON "Expert" FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner();

DROP TRIGGER IF EXISTS enforce_live_tenant_owner ON "StoreListing";
CREATE TRIGGER enforce_live_tenant_owner
BEFORE INSERT OR UPDATE OF "owningUserId", "owningOrgId"
ON "StoreListing" FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner();

-- From 20260826210000_scope_execution_notifications, lines 57-60: the final
-- enforce_listing_version_tenancy.

DROP TRIGGER IF EXISTS enforce_listing_version_tenancy ON "StoreListingVersion";
CREATE TRIGGER enforce_listing_version_tenancy
BEFORE INSERT OR UPDATE OF "agentGraphId", "agentGraphVersion", "storeListingId", "organizationId", "teamId"
ON "StoreListingVersion" FOR EACH ROW EXECUTE FUNCTION enforce_store_listing_version_tenancy();

-- From 20260826120000_org_single_owner, lines 453-476.

DROP TRIGGER IF EXISTS enforce_graph_grant_tenancy ON "AgentGraphGrant";
CREATE TRIGGER enforce_graph_grant_tenancy
BEFORE INSERT OR UPDATE OF "agentGraphId", "principalType", "principalId", "organizationId"
ON "AgentGraphGrant" FOR EACH ROW EXECUTE FUNCTION enforce_agent_graph_grant_tenancy();

DROP TRIGGER IF EXISTS enforce_owned_library_agent_tenancy ON "LibraryAgent";
CREATE TRIGGER enforce_owned_library_agent_tenancy
BEFORE INSERT OR UPDATE OF "userId", "agentGraphId", "agentGraphVersion", "organizationId", "teamId", "isCreatedByUser"
ON "LibraryAgent" FOR EACH ROW EXECUTE FUNCTION enforce_owned_library_agent_tenancy();

DROP TRIGGER IF EXISTS lock_agent_graph ON "ExpertWorkflow";
CREATE TRIGGER lock_agent_graph
BEFORE INSERT OR UPDATE OF "libraryAgentId"
ON "ExpertWorkflow" FOR EACH ROW EXECUTE FUNCTION lock_expert_workflow_graph();

DROP TRIGGER IF EXISTS enforce_live_tenant_owner ON "APIKey";
CREATE TRIGGER enforce_live_tenant_owner
BEFORE INSERT OR UPDATE OF "userId", "organizationId", "teamId", "teamIdRestriction"
ON "APIKey" FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner();

DROP TRIGGER IF EXISTS enforce_live_org_owner ON "TeamMember";
CREATE TRIGGER enforce_live_org_owner
BEFORE INSERT OR UPDATE OF "userId", "teamId", status
ON "TeamMember" FOR EACH ROW EXECUTE FUNCTION enforce_live_team_member_owner();

-- From 20260826180000_scope_workspace_artifacts, lines 382-400.

DROP TRIGGER IF EXISTS enforce_workspace_artifact_scope ON "UserWorkspaceFile";
CREATE TRIGGER enforce_workspace_artifact_scope
BEFORE INSERT OR UPDATE OF "workspaceId", "organizationId", "teamId", "sessionId", "executionId", "scopeKey", "scopeResolved", "isUserGlobalConfig", "folderId"
ON "UserWorkspaceFile" FOR EACH ROW EXECUTE FUNCTION enforce_workspace_artifact_scope();

DROP TRIGGER IF EXISTS enforce_workspace_folder_scope ON "UserWorkspaceFolder";
CREATE TRIGGER enforce_workspace_folder_scope
BEFORE INSERT OR UPDATE OF "workspaceId", "organizationId", "teamId", "scopeKey", "scopeResolved", "parentId"
ON "UserWorkspaceFolder" FOR EACH ROW EXECUTE FUNCTION enforce_workspace_folder_scope();

DROP TRIGGER IF EXISTS enforce_shared_workspace_file_scope ON "SharedChatFile";
CREATE TRIGGER enforce_shared_workspace_file_scope
BEFORE INSERT OR UPDATE OF "sessionId", "fileId"
ON "SharedChatFile" FOR EACH ROW EXECUTE FUNCTION enforce_shared_workspace_file_scope();

DROP TRIGGER IF EXISTS enforce_shared_workspace_file_scope ON "SharedExecutionFile";
CREATE TRIGGER enforce_shared_workspace_file_scope
BEFORE INSERT OR UPDATE OF "executionId", "fileId"
ON "SharedExecutionFile" FOR EACH ROW EXECUTE FUNCTION enforce_shared_workspace_file_scope();

-- From 20260826210000_scope_execution_notifications, lines 124-126.

CREATE TRIGGER "AlertCondition_execution_scope_guard"
BEFORE INSERT OR UPDATE ON "AlertCondition"
FOR EACH ROW EXECUTE FUNCTION enforce_alert_condition_scope();

-- From 20260827180000_assert_tenant_integrity, lines 176-207, added NOT VALID,
-- then validated.

ALTER TABLE "ChatSession"
  DROP CONSTRAINT "ChatSession_teamId_fkey",
  ADD CONSTRAINT "ChatSession_teamId_fkey"
    FOREIGN KEY ("teamId") REFERENCES "Team"("id") ON DELETE RESTRICT ON UPDATE CASCADE NOT VALID;
ALTER TABLE "AgentGraph"
  DROP CONSTRAINT "AgentGraph_teamId_fkey",
  ADD CONSTRAINT "AgentGraph_teamId_fkey"
    FOREIGN KEY ("teamId") REFERENCES "Team"("id") ON DELETE RESTRICT ON UPDATE CASCADE NOT VALID;
ALTER TABLE "AgentPreset"
  DROP CONSTRAINT "AgentPreset_teamId_fkey",
  ADD CONSTRAINT "AgentPreset_teamId_fkey"
    FOREIGN KEY ("teamId") REFERENCES "Team"("id") ON DELETE RESTRICT ON UPDATE CASCADE NOT VALID;
ALTER TABLE "LibraryAgent"
  DROP CONSTRAINT "LibraryAgent_teamId_fkey",
  ADD CONSTRAINT "LibraryAgent_teamId_fkey"
    FOREIGN KEY ("teamId") REFERENCES "Team"("id") ON DELETE RESTRICT ON UPDATE CASCADE NOT VALID;
ALTER TABLE "LibraryFolder"
  DROP CONSTRAINT "LibraryFolder_teamId_fkey",
  ADD CONSTRAINT "LibraryFolder_teamId_fkey"
    FOREIGN KEY ("teamId") REFERENCES "Team"("id") ON DELETE RESTRICT ON UPDATE CASCADE NOT VALID;
ALTER TABLE "Expert"
  DROP CONSTRAINT "Expert_teamId_fkey",
  ADD CONSTRAINT "Expert_teamId_fkey"
    FOREIGN KEY ("teamId") REFERENCES "Team"("id") ON DELETE RESTRICT ON UPDATE CASCADE NOT VALID;
ALTER TABLE "AgentGraphExecution"
  DROP CONSTRAINT "AgentGraphExecution_teamId_fkey",
  ADD CONSTRAINT "AgentGraphExecution_teamId_fkey"
    FOREIGN KEY ("teamId") REFERENCES "Team"("id") ON DELETE RESTRICT ON UPDATE CASCADE NOT VALID;
ALTER TABLE "IntegrationWebhook"
  DROP CONSTRAINT "IntegrationWebhook_teamId_fkey",
  ADD CONSTRAINT "IntegrationWebhook_teamId_fkey"
    FOREIGN KEY ("teamId") REFERENCES "Team"("id") ON DELETE RESTRICT ON UPDATE CASCADE NOT VALID;

ALTER TABLE "ChatSession" VALIDATE CONSTRAINT "ChatSession_teamId_fkey";
ALTER TABLE "AgentGraph" VALIDATE CONSTRAINT "AgentGraph_teamId_fkey";
ALTER TABLE "AgentPreset" VALIDATE CONSTRAINT "AgentPreset_teamId_fkey";
ALTER TABLE "LibraryAgent" VALIDATE CONSTRAINT "LibraryAgent_teamId_fkey";
ALTER TABLE "LibraryFolder" VALIDATE CONSTRAINT "LibraryFolder_teamId_fkey";
ALTER TABLE "Expert" VALIDATE CONSTRAINT "Expert_teamId_fkey";
ALTER TABLE "AgentGraphExecution" VALIDATE CONSTRAINT "AgentGraphExecution_teamId_fkey";
ALTER TABLE "IntegrationWebhook" VALIDATE CONSTRAINT "IntegrationWebhook_teamId_fkey";

-- From 20261207120000_team_owned_workflows, lines 40-66, and
-- 20261207120001_validate_team_owned_workflows lines 6-8.

-- Owner and placement agree: a person's row names its person; a team's row
-- lives in that team and names no person; the organization's lives in the
-- org's home. Validated in 20261207120001, like the key above.
ALTER TABLE "AgentGraph"
    ADD CONSTRAINT "AgentGraph_owner_matches_placement" CHECK (
        ("ownerType" = 'USER' AND "userId" IS NOT NULL)
        OR ("ownerType" = 'TEAM' AND "userId" IS NULL
            AND "organizationId" IS NOT NULL AND "teamId" IS NOT NULL)
        OR ("ownerType" = 'ORG' AND "userId" IS NULL
            AND "organizationId" IS NOT NULL AND "teamId" IS NULL)
    ) NOT VALID;

ALTER TABLE "LibraryAgent"
    ADD CONSTRAINT "LibraryAgent_owner_matches_placement" CHECK (
        ("ownerType" = 'USER' AND "userId" IS NOT NULL)
        OR ("ownerType" = 'TEAM' AND "userId" IS NULL
            AND "organizationId" IS NOT NULL AND "teamId" IS NOT NULL)
        OR ("ownerType" = 'ORG' AND "userId" IS NULL
            AND "organizationId" IS NOT NULL AND "teamId" IS NULL)
    ) NOT VALID;

-- Folders are a person's. A team's entry in one would block the folder's
-- delete with its person's account (LibraryAgent_folderId_fkey is RESTRICT).
ALTER TABLE "LibraryAgent"
    ADD CONSTRAINT "LibraryAgent_shared_entry_has_no_folder" CHECK (
        "ownerType" = 'USER' OR "folderId" IS NULL
    ) NOT VALID;

ALTER TABLE "AgentGraph" VALIDATE CONSTRAINT "AgentGraph_owner_matches_placement";
ALTER TABLE "LibraryAgent" VALIDATE CONSTRAINT "LibraryAgent_owner_matches_placement";
ALTER TABLE "LibraryAgent" VALIDATE CONSTRAINT "LibraryAgent_shared_entry_has_no_folder";

-- From 20261214130000_general_team_name, lines 1-215.

-- A company's default team is General (`api/features/orgs/general_team.py`):
-- everyone in the company is in it, with their organization role. Personal
-- organizations are left alone.
--
-- 1. The name. New companies call it General, and so does converting a personal
--    organization. Rename the live default team of an existing company that
--    isn't deleted from "Default". A default team an admin already renamed
--    keeps its name. So does one whose company already has a team called
--    General, compared as `general_team.is_reserved_name` compares (in NFKC,
--    without invisible characters or the spaces around it, lowercased, with
--    the pattern and the spaces `general_team` holds), so no company has two
--    teams whose names differ only so; each of those is listed in a notice.
--    Every team counts, an archived one too: archiving renames a team with a
--    "[deleted ...]" suffix, so one never matches, and an archived team keeps
--    its name under the unique constraint.
-- 2. The roles. Each member of a company's live default team holds their
--    organization role there: the organization's owner and admins are its
--    admins, and its billing managers its billing managers. The writes keep them
--    so from now on.
-- 3. The members. Everyone active in a company is in its live default team, with
--    their organization role.
--
-- Locks. Every write to "TeamMember" fires a_lock_live_tenancy_change, which
-- takes the exclusive side of the row's org-user, org and team locks. Row by
-- row, a bulk write would take them out of the order the app takes them in
-- (every org-user lock, then the org's, then the team's), and a live check
-- holding one of those org-user locks while it waits for the org's could
-- deadlock with it. So the rows each write touches are fixed first, and their
-- locks taken up front in the app's order: every org-user lock, then every
-- org's, then every team's, each in key order (`backend.data.tenancy`). The
-- writes then find them held. How many of each it takes is noted before it
-- takes any, so a deploy shows its size first: each is held until the
-- migration commits. The trigger stays on, unlike the bulk moves of
-- 20261104140000_one_personal_team_slot: these writes change who is in a team
-- and with which role, which is what its locks keep live checks in step with.
-- A lock is waited for at most 10 s, as the app's checked calls outside a
-- request wait; past that the migration fails rather than holding the app up,
-- and the deploy can retry it.
DO $$
DECLARE
    name_invisible_characters CONSTANT text :=
        '[\U00000000-\U0000001F\U0000007F-\U0000009F\U000000AD-\U000000AD'
        '\U0000034F-\U0000034F\U00000600-\U00000605\U0000061C-\U0000061C'
        '\U000006DD-\U000006DD\U0000070F-\U0000070F\U00000890-\U00000891'
        '\U000008E2-\U000008E2\U0000115F-\U00001160\U000017B4-\U000017B5'
        '\U0000180B-\U0000180F\U0000200B-\U0000200F\U0000202A-\U0000202E'
        '\U00002060-\U0000206F\U00002800-\U00002800\U00003164-\U00003164'
        '\U0000FE00-\U0000FE0F\U0000FEFF-\U0000FEFF\U0000FFA0-\U0000FFA0'
        '\U0000FFF0-\U0000FFFB\U000110BD-\U000110BD\U000110CD-\U000110CD'
        '\U00013430-\U0001343F\U0001BCA0-\U0001BCA3\U0001D173-\U0001D17A'
        '\U000E0000-\U000E0FFF]';
    name_spaces CONSTANT text :=
        chr(32) || chr(5760) || chr(8232) || chr(8233);
    kept RECORD;
    lock_name text;
    org_user_locks bigint;
    org_locks bigint;
    team_locks bigint;
    renamed integer;
    changed integer;
    added integer;
BEGIN
    PERFORM set_config('lock_timeout', '10s', true);

    -- What each write touches, fixed before any lock is taken.
    -- The name is compared with General the same way in all three statements
    -- of this file that do it, and in `general_team._NAME_GENERAL`.
    CREATE TEMP TABLE general_team_renamed ON COMMIT DROP AS
    SELECT t."id" AS team_id, t."orgId" AS org_id
    FROM "Team" t
    JOIN "Organization" o ON o."id" = t."orgId"
    WHERE o."isPersonal" = false
      AND o."deletedAt" IS NULL
      AND t."isDefault" = true
      AND t."archivedAt" IS NULL
      AND t."name" = 'Default'
      AND NOT EXISTS (
          SELECT 1 FROM "Team" named
          WHERE named."orgId" = t."orgId"
            AND lower(btrim(regexp_replace(normalize(named."name", NFKC), name_invisible_characters, '', 'g'), name_spaces)) = 'general'
      );

    CREATE TEMP TABLE general_team_roles ON COMMIT DROP AS
    SELECT m."id" AS member_id, t."orgId" AS org_id, t."id" AS team_id, m."userId" AS user_id
    FROM "TeamMember" m
    JOIN "Team" t ON t."id" = m."teamId"
    JOIN "Organization" o ON o."id" = t."orgId"
    JOIN "OrgMember" om ON om."orgId" = t."orgId" AND om."userId" = m."userId"
    WHERE t."isDefault" = true
      AND t."archivedAt" IS NULL
      AND o."isPersonal" = false
      AND o."deletedAt" IS NULL
      AND (
          m."isAdmin" <> (om."isOwner" OR om."isAdmin")
          OR m."isBillingManager" <> om."isBillingManager"
      );

    CREATE TEMP TABLE general_team_missing ON COMMIT DROP AS
    SELECT t."orgId" AS org_id, t."id" AS team_id, om."userId" AS user_id
    FROM "OrgMember" om
    JOIN "Organization" o ON o."id" = om."orgId"
    JOIN "Team" t ON t."orgId" = om."orgId"
    WHERE om."status" = 'ACTIVE'
      AND o."isPersonal" = false
      AND o."deletedAt" IS NULL
      AND t."isDefault" = true
      AND t."archivedAt" IS NULL
      AND NOT EXISTS (
          SELECT 1 FROM "TeamMember" m
          WHERE m."teamId" = t."id" AND m."userId" = om."userId"
      );

    -- Their locks, in the app's order: every org-user lock (step 1), then every
    -- org's (step 2), then every team's (step 3), each step in key order.
    CREATE TEMP TABLE general_team_locks ON COMMIT DROP AS
    SELECT 1 AS step, ('tenancy:org-user:' || people.org_id || ':' || people.user_id) COLLATE "C" AS k
    FROM (
        SELECT org_id, user_id FROM general_team_roles
        UNION SELECT org_id, user_id FROM general_team_missing
    ) people
    UNION
    SELECT 2, ('tenancy:org:' || orgs.org_id) COLLATE "C"
    FROM (
        SELECT org_id FROM general_team_renamed
        UNION SELECT org_id FROM general_team_roles
        UNION SELECT org_id FROM general_team_missing
    ) orgs
    UNION
    SELECT 3, ('tenancy:team:' || teams.team_id) COLLATE "C"
    FROM (
        SELECT team_id FROM general_team_renamed
        UNION SELECT team_id FROM general_team_roles
        UNION SELECT team_id FROM general_team_missing
    ) teams;

    SELECT count(*) FILTER (WHERE step = 1),
           count(*) FILTER (WHERE step = 2),
           count(*) FILTER (WHERE step = 3)
    INTO org_user_locks, org_locks, team_locks
    FROM general_team_locks;
    RAISE NOTICE 'general_team_name: % org-user, % org and % team locks to take', org_user_locks, org_locks, team_locks;

    FOR lock_name IN SELECT k FROM general_team_locks ORDER BY step, k LOOP
        PERFORM pg_advisory_xact_lock(hashtextextended(lock_name, 0));
    END LOOP;

    -- The writes, each checked again under the locks. The name comparison
    -- is general_team_renamed's.
    UPDATE "Team" t
    SET "name" = 'General', "updatedAt" = now() AT TIME ZONE 'UTC'
    FROM general_team_renamed r
    WHERE t."id" = r.team_id
      AND t."name" = 'Default'
      AND NOT EXISTS (
          SELECT 1 FROM "Team" taken
          WHERE taken."orgId" = t."orgId"
            AND lower(btrim(regexp_replace(normalize(taken."name", NFKC), name_invisible_characters, '', 'g'), name_spaces)) = 'general'
      );
    GET DIAGNOSTICS renamed = ROW_COUNT;
    RAISE NOTICE 'general_team_name: % default teams renamed General', renamed;

    -- The name comparison is general_team_renamed's.
    FOR kept IN
        SELECT t."orgId"
        FROM "Team" t
        JOIN "Organization" o ON o."id" = t."orgId"
        WHERE o."isPersonal" = false
          AND o."deletedAt" IS NULL
          AND t."isDefault" = true
          AND t."archivedAt" IS NULL
          AND t."name" = 'Default'
          AND EXISTS (
              SELECT 1 FROM "Team" other
              WHERE other."orgId" = t."orgId"
                AND lower(btrim(regexp_replace(normalize(other."name", NFKC), name_invisible_characters, '', 'g'), name_spaces)) = 'general'
          )
    LOOP
        RAISE NOTICE 'organization % keeps its default team named Default: another of its teams is called General', kept."orgId";
    END LOOP;

    UPDATE "TeamMember" m
    SET "isAdmin" = (om."isOwner" OR om."isAdmin"),
        "isBillingManager" = om."isBillingManager",
        "updatedAt" = now() AT TIME ZONE 'UTC'
    FROM general_team_roles r, "OrgMember" om
    WHERE m."id" = r.member_id
      AND om."orgId" = r.org_id
      AND om."userId" = r.user_id
      AND (
          m."isAdmin" <> (om."isOwner" OR om."isAdmin")
          OR m."isBillingManager" <> om."isBillingManager"
      );
    GET DIAGNOSTICS changed = ROW_COUNT;
    RAISE NOTICE 'general_team_name: % default-team memberships given their organization role', changed;

    INSERT INTO "TeamMember"
        ("id", "teamId", "userId", "isAdmin", "isBillingManager", "status", "updatedAt")
    SELECT
        gen_random_uuid()::text,
        x.team_id,
        x.user_id,
        om."isOwner" OR om."isAdmin",
        om."isBillingManager",
        'ACTIVE'::"OrgMemberStatus",
        now() AT TIME ZONE 'UTC'
    FROM general_team_missing x
    JOIN "OrgMember" om ON om."orgId" = x.org_id AND om."userId" = x.user_id
    WHERE om."status" = 'ACTIVE'
      AND NOT EXISTS (
          SELECT 1 FROM "TeamMember" m
          WHERE m."teamId" = x.team_id AND m."userId" = x.user_id
      );
    GET DIAGNOSTICS added = ROW_COUNT;
    RAISE NOTICE 'general_team_name: % company members put back in their default team', added;
END $$;

-- From 20261219130100_resolve_unscoped_workspace_rows: no older server writes
-- a workspace row without its scope any more, and this step's checks refuse
-- one, so the rollout's placing of such rows goes.
DROP TRIGGER IF EXISTS b_resolve_unscoped_workspace_file ON "UserWorkspaceFile";
DROP TRIGGER IF EXISTS b_resolve_unscoped_workspace_folder ON "UserWorkspaceFolder";
DROP FUNCTION IF EXISTS resolve_unscoped_workspace_file();
DROP FUNCTION IF EXISTS resolve_unscoped_workspace_folder();
DROP FUNCTION IF EXISTS personal_default_scope_of_workspace(TEXT);
