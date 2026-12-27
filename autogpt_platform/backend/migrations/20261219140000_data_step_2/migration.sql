-- Data step 2: personal rows into each personal organization's default team.
--
-- Moved here from the branch's own migrations when it took the landed
-- additive schema (20261218120000 to 20261218120313). Each part names the
-- branch migration it came from; the statements are that migration's own,
-- except where a comment says what changed.
--
-- The move of the rows already at org-home (20261104140000 lines 139-409)
-- follows in 20261219140100 to 20261219140102, the large tables in batches.
--
-- The file is one transaction, so each table it adds a trigger to stays
-- closed to writes until the end. A short lock timeout bounds the wait for
-- any one table: a table busy past it fails the migration, which rolls all of
-- it back and can run again. The busiest tables come last, so they are
-- closed the shortest time.

-- Fail rather than queue every write to the tables already locked.
SET LOCAL lock_timeout = '2s';
SET LOCAL statement_timeout = '30min';

-- From 20260826210000_scope_execution_notifications, lines 23-27.

UPDATE "StoreListingVersion" AS version
SET "teamId" = graph."teamId"
FROM "AgentGraph" AS graph
WHERE graph."id" = version."agentGraphId"
  AND graph."version" = version."agentGraphVersion";

-- From 20261016173000_private_experts_skills_org, lines 23-34.
-- It no longer turns enforce_workspace_artifact_scope off and on around
-- the update (lines 20-22 and 36): that trigger arrives in data step 4.

UPDATE "UserWorkspaceFile" f
SET "organizationId" = m."orgId", "teamId" = t."id", "isUserGlobalConfig" = false,
    "scopeKey" = m."orgId" || ':' || t."id", "scopeResolved" = true
FROM "UserWorkspace" w JOIN (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m ON m."userId" = w."userId"
JOIN "Team" t ON t."orgId" = m."orgId" AND t."isDefault"
WHERE f."workspaceId" = w."id" AND f."isUserGlobalConfig"
AND (f."path" LIKE '/skills/%' OR f."path" ~ '^/experts/[^/]+/skills/');

-- From 20261104140000_one_personal_team_slot, lines 9-15 and 22-134.

-- Trigger order: PostgreSQL fires same-event row triggers in name order (C
-- collation) and hands each the row the previous one returned, so
-- a0_normalize_personal_team runs before a_lock_*, enforce_* and
-- sync_library_agent_scope, which then check and key the normalized row.
-- Uppercase names sort first: "AlertCondition_execution_scope_guard" still
-- runs before it, so an alert must name its source execution's exact scope,
-- which the alert writer already does.

CREATE OR REPLACE FUNCTION personal_default_team_id(org_id TEXT)
RETURNS TEXT AS $$
    SELECT team.id
    FROM "Organization" AS org
    JOIN "Team" AS team
      ON team."orgId" = org.id
     AND team."isDefault"
     AND team."archivedAt" IS NULL
    WHERE org.id = org_id
      AND org."isPersonal"
      AND org."deletedAt" IS NULL
    ORDER BY team."createdAt", team.id
    LIMIT 1;
$$ LANGUAGE sql STABLE;

CREATE OR REPLACE FUNCTION normalize_personal_team()
RETURNS TRIGGER AS $$
BEGIN
    IF NEW."organizationId" IS NOT NULL AND NEW."teamId" IS NULL THEN
        NEW."teamId" := personal_default_team_id(NEW."organizationId");
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- A key acts in its restriction, so a personal key's restriction and team are
-- both the slot it lives in.
CREATE OR REPLACE FUNCTION normalize_personal_api_key_team()
RETURNS TRIGGER AS $$
DECLARE
    default_team_id TEXT;
BEGIN
    IF NEW."organizationId" IS NULL
       OR (NEW."teamIdRestriction" IS NOT NULL
           AND NEW."teamId" IS NOT DISTINCT FROM NEW."teamIdRestriction") THEN
        RETURN NEW;
    END IF;
    default_team_id := personal_default_team_id(NEW."organizationId");
    IF default_team_id IS NULL THEN
        RETURN NEW;
    END IF;
    NEW."teamIdRestriction" := COALESCE(
        NEW."teamIdRestriction", NEW."teamId", default_team_id
    );
    NEW."teamId" := NEW."teamIdRestriction";
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

DO $search_path$
DECLARE
    app_schema TEXT := current_schema();
BEGIN
    EXECUTE format(
        'ALTER FUNCTION %I.personal_default_team_id(TEXT) '
        'SET search_path = pg_catalog, %I, pg_temp',
        app_schema,
        app_schema
    );
    EXECUTE format(
        'ALTER FUNCTION %I.normalize_personal_team() '
        'SET search_path = pg_catalog, %I, pg_temp',
        app_schema,
        app_schema
    );
    EXECUTE format(
        'ALTER FUNCTION %I.normalize_personal_api_key_team() '
        'SET search_path = pg_catalog, %I, pg_temp',
        app_schema,
        app_schema
    );
END
$search_path$;

DROP TRIGGER IF EXISTS a0_normalize_personal_team ON "APIKey";
CREATE TRIGGER a0_normalize_personal_team
BEFORE INSERT OR UPDATE OF "organizationId", "teamId", "teamIdRestriction"
ON "APIKey" FOR EACH ROW EXECUTE FUNCTION normalize_personal_api_key_team();

DO $triggers$
DECLARE
    tenant_table TEXT;
BEGIN
    -- The least written first; the busiest last.
    FOREACH tenant_table IN ARRAY ARRAY[
        'AlertCondition',
        'StoreListingVersion',
        'LibraryFolder',
        'AgentPreset',
        'IntegrationWebhook',
        'Expert',
        'UserWorkspaceFolder',
        'BuilderSearchHistory',
        'AgentGraph',
        'LibraryAgent',
        'PendingHumanReview',
        'UserNotificationBatch',
        'UserWorkspaceFile',
        'ChatSession',
        'AgentGraphExecution'
    ] LOOP
        EXECUTE format(
            'DROP TRIGGER IF EXISTS a0_normalize_personal_team ON %I',
            tenant_table
        );
        EXECUTE format(
            'CREATE TRIGGER a0_normalize_personal_team '
            'BEFORE INSERT OR UPDATE OF "organizationId", "teamId" '
            'ON %I FOR EACH ROW EXECUTE FUNCTION normalize_personal_team()',
            tenant_table
        );
    END LOOP;
END
$triggers$;
