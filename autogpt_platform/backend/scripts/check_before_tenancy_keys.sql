-- A read-only check to run before migrations 20261222120000 to
-- 20261222120400 (the organization data clean-up, the owner-key rewrite, the
-- General team, the tenancy guards and the team keys) are applied, on the
-- database those migrations will run on, and again (section A2) once every
-- server runs them. Nothing here writes: the transaction is READ ONLY and
-- rolled back. Each line it prints is (section, item, n). Every line whose
-- item starts with "must be 0:" must be 0 before the migrations run: each
-- names a migration it would stop (one in section D stops
-- 20261222120300_tenancy_keys_validate). The other lines are information.
--
-- It reads tables that autogpt-platform-beta-v0.12.7 added (migration
-- 20261219120000_base_keys_and_views), so it can't check an older database:
-- there it stops at its first query, with "relation ... does not exist" on
-- one without 20260404000000_add_org_team_tables and "column ... does not
-- exist" on one with it. Which of the two it has, not its newest migration,
-- tells which (migrations don't arrive in name order). Upgrade such a
-- database to v0.12.12 first, then run this check; for one from before
-- v0.7.0, still on the Supabase stack, ask for help first
-- (docs/platform/getting-started.md, "Upgrading from a release before
-- v0.12.7").
--
-- It reads the schema that holds _prisma_migrations ("platform" first, if
-- more than one does), not DB_SCHEMA, and its first env line names it:
-- compare it with DB_SCHEMA. A database without that table prints no such
-- line (0 rows) and isn't the platform's. To read another schema, name it
-- with PGOPTIONS='-c autogpt.check_schema=<schema>' (with Docker Compose:
-- docker compose exec -T -e PGOPTIONS='-c autogpt.check_schema=<schema>' db
-- psql ...); without that table there, it prints no such line either.
--
-- With psql and the database's URL (without Prisma's ?schema= parameter):
--   psql "$URL" -v ON_ERROR_STOP=1 -f check_before_tenancy_keys.sql
-- Docker Compose, from autogpt_platform/, with the stack stopped and the new
-- version checked out (--wait: until the database accepts connections):
--   docker compose up -d --wait db
--   docker compose exec -T db psql -U postgres -d postgres \
--     -v ON_ERROR_STOP=1 < backend/scripts/check_before_tenancy_keys.sql
-- The single container, while the version you have still runs (before you
-- stop it to upgrade), with this file from the new image:
--   docker run --rm --entrypoint cat NEW_IMAGE \
--     /app/autogpt_platform/backend/scripts/check_before_tenancy_keys.sql \
--     | docker exec -i -u postgres autogpt /usr/lib/postgresql/15/bin/psql \
--       --host=/run/postgresql --dbname=postgres --set=ON_ERROR_STOP=1
--
-- The largest scans are of AgentGraphExecution, in A2, D and F, by its
-- organizationId and teamId indexes where it can.

BEGIN TRANSACTION READ ONLY;
SET LOCAL statement_timeout = '10min';
SET LOCAL lock_timeout = '5s';

-- The platform's tables are in the schema where Prisma keeps
-- _prisma_migrations. The check reads that schema ("platform" first, if more
-- than one has the table, then the first by name) and prints its name for the
-- reader to compare with DB_SCHEMA, an app setting SQL can't read; the
-- setting autogpt.check_schema, when the reader gives it, names the only one
-- it may read. A database without the table prints no line here (0 rows): it
-- isn't the platform's, and the check stops at its first table, "relation
-- ... does not exist".
SELECT 'env' AS section,
       'tables read with search_path ' || set_config(
           'search_path', quote_ident(app.nspname) || ', public', true
       ) AS item,
       0 AS n
FROM (
    SELECT s.nspname
    FROM pg_class c JOIN pg_namespace s ON s.oid = c.relnamespace
    WHERE c.relname = '_prisma_migrations' AND c.relkind = 'r'
      AND s.nspname = coalesce(
          nullif(current_setting('autogpt.check_schema', true), ''), s.nspname)
    ORDER BY s.nspname <> 'platform', s.nspname
    LIMIT 1
) app;

-- 20261222120201_general_team compares team names in normalize(..., NFKC),
-- which needs a UTF8 database. On another encoding it would stop the upgrade
-- there, after the clean-up (20261222120000) had already deleted rows.
SELECT 'env' AS section, 'must be 0: server_encoding is not UTF8 (20261222120201 compares team names in NFKC)' AS item,
       (current_setting('server_encoding') <> 'UTF8')::int AS n
UNION ALL SELECT 'env', 'server_version_num', current_setting('server_version_num')::int;

-- A. The clean-up (20261222120000_fill_rows_the_rollout_left): what it fills.
-- "placed" counts rows whose owner has a personal organization with a live
-- default team (the fills need one); "stays" those that keep waiting.
WITH personal AS (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId",
           (SELECT t."id" FROM "Team" t
            WHERE t."orgId" = m."orgId" AND t."isDefault" AND t."archivedAt" IS NULL
            ORDER BY t."createdAt", t."id" LIMIT 1) AS team_id
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
),
unplaced_files AS (
    SELECT f."id", f."path", w."userId",
           EXISTS (SELECT 1 FROM "ChatSession" c
                   WHERE c."id" = substring(f."path" FROM '^/sessions/([^/]+)/')
                     AND c."userId" = w."userId") AS has_chat
    FROM "UserWorkspaceFile" f JOIN "UserWorkspace" w ON w."id" = f."workspaceId"
    WHERE NOT f."scopeResolved"
)
SELECT 'A clean-up' AS section, 'workspace files unplaced (all)' AS item, count(*) AS n FROM unplaced_files
UNION ALL SELECT 'A clean-up', 'workspace files unplaced: /skills/ (user config, then the personal default team)', count(*) FROM unplaced_files WHERE "path" LIKE '/skills/%'
UNION ALL SELECT 'A clean-up', 'workspace files unplaced: /sessions/<chat>/ with its chat (the chat''s scope)', count(*) FROM unplaced_files WHERE "path" ~ '^/sessions/[^/]+/' AND has_chat AND "path" NOT LIKE '/skills/%'
UNION ALL SELECT 'A clean-up', 'workspace files unplaced: other, placed (owner''s personal default team)', count(*) FROM unplaced_files u
    WHERE "path" NOT LIKE '/skills/%' AND NOT ("path" ~ '^/sessions/[^/]+/' AND has_chat)
      AND EXISTS (SELECT 1 FROM personal p WHERE p."userId" = u."userId" AND p.team_id IS NOT NULL)
UNION ALL SELECT 'A clean-up', 'workspace files unplaced: other, stays set aside (no personal org or default team)', count(*) FROM unplaced_files u
    WHERE "path" NOT LIKE '/skills/%' AND NOT ("path" ~ '^/sessions/[^/]+/' AND has_chat)
      AND NOT EXISTS (SELECT 1 FROM personal p WHERE p."userId" = u."userId" AND p.team_id IS NOT NULL)
UNION ALL SELECT 'A clean-up', 'workspace folders unplaced (all)', count(*) FROM "UserWorkspaceFolder" WHERE NOT "scopeResolved"
UNION ALL SELECT 'A clean-up', 'workspace folders unplaced, owner without a personal default team (stay)', count(*)
    FROM "UserWorkspaceFolder" f JOIN "UserWorkspace" w ON w."id" = f."workspaceId"
    WHERE NOT f."scopeResolved" AND NOT EXISTS (SELECT 1 FROM personal p WHERE p."userId" = w."userId" AND p.team_id IS NOT NULL)
UNION ALL SELECT 'A clean-up', 'user config files under /skills/ or /experts/*/skills/ moved into the personal default team', count(*)
    FROM "UserWorkspaceFile" f JOIN "UserWorkspace" w ON w."id" = f."workspaceId"
    WHERE f."isUserGlobalConfig" AND (f."path" LIKE '/skills/%' OR f."path" ~ '^/experts/[^/]+/skills/')
      AND EXISTS (SELECT 1 FROM personal p WHERE p."userId" = w."userId" AND p.team_id IS NOT NULL)
UNION ALL SELECT 'A clean-up', 'workspace files in a folder of another scope (moved to the top level)', count(*)
    FROM "UserWorkspaceFile" f JOIN "UserWorkspaceFolder" d ON d."id" = f."folderId"
    WHERE f."scopeKey" <> d."scopeKey"
UNION ALL SELECT 'A clean-up', 'experts without an organization (filled)', count(*)
    FROM "Expert" e WHERE e."organizationId" IS NULL AND NOT e."isTemplate"
      AND EXISTS (SELECT 1 FROM personal p WHERE p."userId" = e."ownerUserId" AND p.team_id IS NOT NULL)
UNION ALL SELECT 'A clean-up', 'experts without an organization (stay)', count(*)
    FROM "Expert" e WHERE e."organizationId" IS NULL AND NOT e."isTemplate"
      AND NOT EXISTS (SELECT 1 FROM personal p WHERE p."userId" = e."ownerUserId" AND p.team_id IS NOT NULL)
UNION ALL SELECT 'A clean-up', 'SkillLearningSource without an organization', count(*) FROM "SkillLearningSource" WHERE "organizationId" IS NULL
UNION ALL SELECT 'A clean-up', 'SkillLearningReview without an organization', count(*) FROM "SkillLearningReview" WHERE "organizationId" IS NULL
UNION ALL SELECT 'A clean-up', 'SkillHead without an organization', count(*) FROM "SkillHead" WHERE "organizationId" IS NULL
UNION ALL SELECT 'A clean-up', 'SkillVersion without an organization', count(*) FROM "SkillVersion" WHERE "organizationId" IS NULL
UNION ALL SELECT 'A clean-up', 'SkillSuppression without an organization', count(*) FROM "SkillSuppression" WHERE "organizationId" IS NULL
UNION ALL SELECT 'A clean-up', 'SkillUseEvent without an organization', count(*) FROM "SkillUseEvent" WHERE "organizationId" IS NULL
UNION ALL SELECT 'A clean-up', 'ExpertPod without an organization', count(*) FROM "ExpertPod" WHERE "organizationId" IS NULL
UNION ALL SELECT 'A clean-up', 'SkillListing without an organization', count(*) FROM "SkillListing" WHERE "organizationId" IS NULL
UNION ALL SELECT 'A clean-up', 'users with a personal org but no PersonalMemoryOrganization row (added)', count(*)
    FROM personal p WHERE NOT EXISTS (SELECT 1 FROM "PersonalMemoryOrganization" x WHERE x."userId" = p."userId")
UNION ALL SELECT 'A clean-up', 'personal routines without an organization (filled where the owner has a memory row)', count(*)
    FROM "ExpertRoutine" r WHERE r."expertId" IS NULL AND r."organizationId" IS NULL
UNION ALL SELECT 'A clean-up', 'LibraryAgent without a scope key (filled, then NOT NULL)', count(*) FROM "LibraryAgent" WHERE "scopeKey" IS NULL;

-- A2. Rows whose organization no longer exists (the clean-up's last part).
-- One line per table with any; nothing listed means none.
WITH gone AS (
    SELECT ids."id" FROM (
        SELECT DISTINCT "organizationId" AS "id" FROM "AgentGraph"
        UNION SELECT DISTINCT "organizationId" FROM "LibraryAgent"
        UNION SELECT DISTINCT "organizationId" FROM "LibraryFolder"
        UNION SELECT DISTINCT "organizationId" FROM "AgentPreset"
        UNION SELECT DISTINCT "organizationId" FROM "AgentGraphExecution"
        UNION SELECT DISTINCT "organizationId" FROM "ChatSession"
        UNION SELECT DISTINCT "organizationId" FROM "IntegrationWebhook"
        UNION SELECT DISTINCT "organizationId" FROM "Expert"
        UNION SELECT DISTINCT "organizationId" FROM "ExpertPod"
        UNION SELECT DISTINCT "organizationId" FROM "UserWorkspaceFile"
        UNION SELECT DISTINCT "organizationId" FROM "UserWorkspaceFolder"
        UNION SELECT DISTINCT "organizationId" FROM "PendingHumanReview"
        UNION SELECT DISTINCT "organizationId" FROM "AlertCondition"
        UNION SELECT DISTINCT "organizationId" FROM "BuilderSearchHistory"
        UNION SELECT DISTINCT "organizationId" FROM "ActivityEvent"
        UNION SELECT DISTINCT "organizationId" FROM "UserNotificationBatch"
        UNION SELECT DISTINCT "organizationId" FROM "APIKey"
        UNION SELECT DISTINCT "organizationId" FROM "OAuthApplication"
        UNION SELECT DISTINCT "organizationId" FROM "SkillHead"
        UNION SELECT DISTINCT "organizationId" FROM "SkillVersion"
        UNION SELECT DISTINCT "organizationId" FROM "SkillLearningSource"
        UNION SELECT DISTINCT "organizationId" FROM "SkillLearningReview"
        UNION SELECT DISTINCT "organizationId" FROM "SkillSuppression"
        UNION SELECT DISTINCT "organizationId" FROM "SkillUseEvent"
        UNION SELECT DISTINCT "organizationId" FROM "SkillListing"
        UNION SELECT DISTINCT "organizationId" FROM "SkillListingVersion"
        UNION SELECT DISTINCT "organizationId" FROM "StoreListingVersion"
    ) ids
    WHERE ids."id" IS NOT NULL
      AND NOT EXISTS (SELECT 1 FROM "Organization" o WHERE o."id" = ids."id")
),
apps_there AS (
    SELECT a."id",
           a."isActive" AND (
               EXISTS (SELECT 1 FROM "OAuthAccessToken" t WHERE t."applicationId" = a."id" AND t."revokedAt" IS NULL AND t."expiresAt" > now())
               OR EXISTS (SELECT 1 FROM "OAuthRefreshToken" t WHERE t."applicationId" = a."id" AND t."revokedAt" IS NULL AND t."expiresAt" > now())
           ) AS in_use,
           EXISTS (SELECT 1 FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
                   WHERE m."userId" = a."ownerId" AND m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL) AS has_home
    FROM "OAuthApplication" a
    WHERE a."organizationId" IN (SELECT "id" FROM gone)
),
counts AS (
    SELECT 'organizations gone, still named' AS item, (SELECT count(*) FROM gone) AS n
    UNION ALL SELECT 'AgentGraph', count(*) FROM "AgentGraph" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'LibraryAgent', count(*) FROM "LibraryAgent" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'LibraryFolder', count(*) FROM "LibraryFolder" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'AgentPreset', count(*) FROM "AgentPreset" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'AgentGraphExecution', count(*) FROM "AgentGraphExecution" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'AgentGraphExecution still QUEUED/RUNNING/REVIEW', count(*) FROM "AgentGraphExecution" WHERE "organizationId" IN (SELECT "id" FROM gone) AND "executionStatus"::text IN ('QUEUED', 'RUNNING', 'REVIEW', 'INCOMPLETE')
    UNION ALL SELECT 'AgentNodeExecution under those runs (deleted with them)', count(*) FROM "AgentNodeExecution" ne WHERE ne."agentGraphExecutionId" IN (SELECT "id" FROM "AgentGraphExecution" WHERE "organizationId" IN (SELECT "id" FROM gone))
    UNION ALL SELECT 'ChatSession', count(*) FROM "ChatSession" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'IntegrationWebhook', count(*) FROM "IntegrationWebhook" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'Expert', count(*) FROM "Expert" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'ExpertPod', count(*) FROM "ExpertPod" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'UserWorkspaceFile (stored contents stay in storage)', count(*) FROM "UserWorkspaceFile" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'UserWorkspaceFolder', count(*) FROM "UserWorkspaceFolder" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'PendingHumanReview', count(*) FROM "PendingHumanReview" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'AlertCondition', count(*) FROM "AlertCondition" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'BuilderSearchHistory', count(*) FROM "BuilderSearchHistory" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'ActivityEvent', count(*) FROM "ActivityEvent" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'UserNotificationBatch', count(*) FROM "UserNotificationBatch" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'APIKey', count(*) FROM "APIKey" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'OAuthApplication', count(*) FROM "OAuthApplication" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'SkillHead', count(*) FROM "SkillHead" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'SkillVersion', count(*) FROM "SkillVersion" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'SkillLearningSource', count(*) FROM "SkillLearningSource" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'SkillLearningReview', count(*) FROM "SkillLearningReview" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'SkillSuppression', count(*) FROM "SkillSuppression" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'SkillUseEvent', count(*) FROM "SkillUseEvent" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'SkillListing', count(*) FROM "SkillListing" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'SkillListingVersion', count(*) FROM "SkillListingVersion" WHERE "organizationId" IN (SELECT "id" FROM gone)
    UNION ALL SELECT 'StoreListingVersion', count(*) FROM "StoreListingVersion" WHERE "organizationId" IN (SELECT "id" FROM gone)
    -- The workflows there someone outside uses: kept, moved to the owner's
    -- personal org; one with no owner, or whose owner has no personal org,
    -- stays (and fails the owner check below if a team owned it).
    UNION ALL SELECT 'AgentGraph ids there someone outside uses (kept; the sub-workflows they run move too, not counted)', count(DISTINCT g."id")
        FROM "AgentGraph" g
        WHERE g."organizationId" IN (SELECT "id" FROM gone)
          AND (EXISTS (SELECT 1 FROM "LibraryAgent" la WHERE la."agentGraphId" = g."id" AND la."organizationId" NOT IN (SELECT "id" FROM gone))
               OR EXISTS (SELECT 1 FROM "AgentPreset" p WHERE p."agentGraphId" = g."id" AND p."organizationId" NOT IN (SELECT "id" FROM gone))
               OR EXISTS (SELECT 1 FROM "AgentGraphExecution" e WHERE e."agentGraphId" = g."id" AND e."organizationId" NOT IN (SELECT "id" FROM gone))
               OR EXISTS (SELECT 1 FROM "StoreListingVersion" v WHERE v."agentGraphId" = g."id")
               OR EXISTS (SELECT 1 FROM "AgentGraphGrant" gr WHERE gr."agentGraphId" = g."id")
               OR EXISTS (SELECT 1 FROM "AgentNode" n JOIN "AgentGraph" parent ON parent."id" = n."agentGraphId" AND parent."version" = n."agentGraphVersion"
                          WHERE n."agentBlockId" = 'e189baac-8c20-45a1-94a7-55177ea42565' AND n."constantInput"->>'graph_id' = g."id" AND parent."organizationId" NOT IN (SELECT "id" FROM gone)))
    -- OAuth apps there: one any account holds a live token of moves to its
    -- owner's personal organization, unless it names no owner or its owner
    -- has no live personal organization (it stays); the rest are deleted.
    UNION ALL SELECT 'OAuthApplication there in use (moved to the owner''s personal organization)', count(*)
        FROM apps_there a WHERE a.in_use AND a.has_home
    UNION ALL SELECT 'OAuthApplication there in use that can''t move (no owner, or no live personal organization; stays)', count(*)
        FROM apps_there a WHERE a.in_use AND NOT a.has_home
    UNION ALL SELECT 'OAuthApplication there not in use (deleted, with its tokens)', count(*)
        FROM apps_there a WHERE NOT a.in_use
)
SELECT 'A2 gone orgs' AS section, item, n FROM counts WHERE n > 0 OR item = 'organizations gone, still named';

-- B. Skill owner keys (20261222120100, 20261222120101): short keys that take
-- their row's organization, pairs merged first, and rows that keep the short
-- form (no organization). Sizes, for the rewrite's batches of 5000.
SELECT 'B owner keys' AS section, 'SkillHead short key with an org (rewritten)' AS item, count(*) AS n FROM "SkillHead" WHERE "ownerKey" NOT LIKE 'org:%' AND "organizationId" IS NOT NULL
UNION ALL SELECT 'B owner keys', 'SkillHead short key without an org (kept short)', count(*) FROM "SkillHead" WHERE "ownerKey" NOT LIKE 'org:%' AND "organizationId" IS NULL
UNION ALL SELECT 'B owner keys', 'SkillHead pairs in both forms (merged)', count(*)
    FROM "SkillHead" s JOIN "SkillHead" f
      ON f."userId" = s."userId" AND f."skillName" = s."skillName"
     AND f."ownerKey" = 'org:' || s."organizationId" || ':' || s."ownerKey"
    WHERE s."organizationId" IS NOT NULL AND s."ownerKey" NOT LIKE 'org:%'
UNION ALL SELECT 'B owner keys', 'SkillVersion rows of merged heads (renumbered)', count(*)
    FROM "SkillVersion" v
    WHERE v."headId" IN (
        SELECT s."id" FROM "SkillHead" s JOIN "SkillHead" f
          ON f."userId" = s."userId" AND f."skillName" = s."skillName"
         AND f."ownerKey" = 'org:' || s."organizationId" || ':' || s."ownerKey"
        WHERE s."organizationId" IS NOT NULL AND s."ownerKey" NOT LIKE 'org:%'
        UNION
        SELECT f."id" FROM "SkillHead" s JOIN "SkillHead" f
          ON f."userId" = s."userId" AND f."skillName" = s."skillName"
         AND f."ownerKey" = 'org:' || s."organizationId" || ':' || s."ownerKey"
        WHERE s."organizationId" IS NOT NULL AND s."ownerKey" NOT LIKE 'org:%')
UNION ALL SELECT 'B owner keys', 'must be 0: SkillVersion with a negative version (the merge flips every negative one)', count(*) FROM "SkillVersion" WHERE "version" < 0
UNION ALL SELECT 'B owner keys', 'SkillSuppression short key with an org (rewritten)', count(*) FROM "SkillSuppression" WHERE "ownerKey" NOT LIKE 'org:%' AND "organizationId" IS NOT NULL
UNION ALL SELECT 'B owner keys', 'SkillSuppression short key without an org (kept short)', count(*) FROM "SkillSuppression" WHERE "ownerKey" NOT LIKE 'org:%' AND "organizationId" IS NULL
UNION ALL SELECT 'B owner keys', 'SkillSuppression pairs in both forms (merged)', count(*)
    FROM "SkillSuppression" s JOIN "SkillSuppression" f
      ON f."userId" = s."userId" AND f."skillName" = s."skillName"
     AND f."behaviorFingerprint" = s."behaviorFingerprint"
     AND f."ownerKey" = 'org:' || s."organizationId" || ':' || s."ownerKey"
    WHERE s."organizationId" IS NOT NULL AND s."ownerKey" NOT LIKE 'org:%'
UNION ALL SELECT 'B owner keys', 'SkillLearningSource short key with an org (rewritten in batches)', count(*) FROM "SkillLearningSource" WHERE "ownerKey" NOT LIKE 'org:%' AND "organizationId" IS NOT NULL
UNION ALL SELECT 'B owner keys', 'SkillLearningReview short key with an org (rewritten in batches)', count(*) FROM "SkillLearningReview" WHERE "ownerKey" NOT LIKE 'org:%' AND "organizationId" IS NOT NULL
UNION ALL SELECT 'B owner keys', 'SkillVersion short key with an org (rewritten in batches)', count(*) FROM "SkillVersion" WHERE "ownerKey" NOT LIKE 'org:%' AND "organizationId" IS NOT NULL
UNION ALL SELECT 'B owner keys', 'SkillUseEvent short key with an org (rewritten in batches)', count(*) FROM "SkillUseEvent" WHERE "ownerKey" NOT LIKE 'org:%' AND "organizationId" IS NOT NULL
UNION ALL SELECT 'B owner keys', 'SkillLearningSource rows (all)', count(*) FROM "SkillLearningSource"
UNION ALL SELECT 'B owner keys', 'SkillLearningReview rows (all)', count(*) FROM "SkillLearningReview"
UNION ALL SELECT 'B owner keys', 'SkillVersion rows (all)', count(*) FROM "SkillVersion"
UNION ALL SELECT 'B owner keys', 'SkillUseEvent rows (all)', count(*) FROM "SkillUseEvent"
UNION ALL SELECT 'B owner keys', 'SkillHead rows (all)', count(*) FROM "SkillHead";

-- C. General team (20261222120201): company default teams renamed from
-- "Default", the ones kept because another team is already General, role
-- fixes, and active members put back. The name compare is the migration's.
WITH names AS (
    SELECT t."id", t."orgId", t."name", t."isDefault", t."archivedAt",
           lower(btrim(regexp_replace(normalize(t."name", NFKC),
               '[\U00000000-\U0000001F\U0000007F-\U0000009F\U000000AD-\U000000AD'
               '\U0000034F-\U0000034F\U00000600-\U00000605\U0000061C-\U0000061C'
               '\U000006DD-\U000006DD\U0000070F-\U0000070F\U00000890-\U00000891'
               '\U000008E2-\U000008E2\U0000115F-\U00001160\U000017B4-\U000017B5'
               '\U0000180B-\U0000180F\U0000200B-\U0000200F\U0000202A-\U0000202E'
               '\U00002060-\U0000206F\U00002800-\U00002800\U00003164-\U00003164'
               '\U0000FE00-\U0000FE0F\U0000FEFF-\U0000FEFF\U0000FFA0-\U0000FFA0'
               '\U0000FFF0-\U0000FFFB\U000110BD-\U000110BD\U000110CD-\U000110CD'
               '\U00013430-\U0001343F\U0001BCA0-\U0001BCA3\U0001D173-\U0001D17A'
               '\U000E0000-\U000E0FFF]', '', 'g'),
               chr(32) || chr(5760) || chr(8232) || chr(8233))) AS normalized
    FROM "Team" t
),
company_defaults AS (
    SELECT n.* FROM names n JOIN "Organization" o ON o."id" = n."orgId"
    WHERE NOT o."isPersonal" AND o."deletedAt" IS NULL
      AND n."isDefault" AND n."archivedAt" IS NULL
)
SELECT 'C general team' AS section, 'company default teams named Default, renamed General' AS item, count(*) AS n
    FROM company_defaults d
    WHERE d."name" = 'Default'
      AND NOT EXISTS (SELECT 1 FROM names x WHERE x."orgId" = d."orgId" AND x.normalized = 'general')
UNION ALL SELECT 'C general team', 'company default teams named Default, kept (a team is already General; listed in a notice)', count(*)
    FROM company_defaults d
    WHERE d."name" = 'Default'
      AND EXISTS (SELECT 1 FROM names x WHERE x."orgId" = d."orgId" AND x.normalized = 'general')
UNION ALL SELECT 'C general team', 'default-team members active in the company whose admin or billing role differs from their org role (fixed)', count(*)
    FROM "TeamMember" m
    JOIN company_defaults d ON d."id" = m."teamId"
    JOIN "OrgMember" om ON om."orgId" = d."orgId" AND om."userId" = m."userId"
    WHERE om."status" = 'ACTIVE'
      AND (m."isAdmin" <> (om."isOwner" OR om."isAdmin")
           OR m."isBillingManager" <> om."isBillingManager")
UNION ALL SELECT 'C general team', 'active company members missing from the default team (put back)', count(*)
    FROM "OrgMember" om
    JOIN company_defaults d ON d."orgId" = om."orgId"
    WHERE om."status" = 'ACTIVE'
      AND NOT EXISTS (SELECT 1 FROM "TeamMember" m WHERE m."teamId" = d."id" AND m."userId" = om."userId")
UNION ALL SELECT 'C general team', 'companies the migration changes (renamed, a role fixed or a member put back: the org locks it takes)', count(DISTINCT changed."orgId")
    FROM (
        SELECT d."orgId" FROM company_defaults d
        WHERE d."name" = 'Default'
          AND NOT EXISTS (SELECT 1 FROM names x WHERE x."orgId" = d."orgId" AND x.normalized = 'general')
        UNION
        SELECT d."orgId" FROM "TeamMember" m
        JOIN company_defaults d ON d."id" = m."teamId"
        JOIN "OrgMember" om ON om."orgId" = d."orgId" AND om."userId" = m."userId"
        WHERE om."status" = 'ACTIVE'
          AND (m."isAdmin" <> (om."isOwner" OR om."isAdmin")
               OR m."isBillingManager" <> om."isBillingManager")
        UNION
        SELECT d."orgId" FROM "OrgMember" om
        JOIN company_defaults d ON d."orgId" = om."orgId"
        WHERE om."status" = 'ACTIVE'
          AND NOT EXISTS (SELECT 1 FROM "TeamMember" m WHERE m."teamId" = d."id" AND m."userId" = om."userId")
    ) changed;

-- D. Checks validated by 20261222120300_tenancy_keys_validate, and rows
-- whose team is another organization's. Each "must be 0" line about a check
-- or a key stops that migration (the deploy fails and retries) if it is not.
-- A row whose team is another organization's passes the keys, but its team
-- key would refuse that organization's delete. The guards
-- (20261222120202_tenancy_guards) refuse new rows of six of those tables, so
-- their six lines must be 0 before these migrations run. Runs and chats get
-- no guard, and account erasure moves one off the team before it deletes
-- the organization, so their two lines are information. These lines also
-- count a leftover of an organization that no longer exists that the
-- clean-up deletes before the validation (one nobody outside uses): that
-- errs on the side of stopping, and asking, before an upgrade that would go
-- through.
SELECT 'D validate' AS section, 'must be 0: AgentGraph_owner_matches_placement violators' AS item, count(*) AS n
    FROM "AgentGraph"
    WHERE NOT (("ownerType" = 'USER' AND "userId" IS NOT NULL)
            OR ("ownerType" = 'TEAM' AND "userId" IS NULL AND "organizationId" IS NOT NULL AND "teamId" IS NOT NULL)
            OR ("ownerType" = 'ORG' AND "userId" IS NULL AND "organizationId" IS NOT NULL AND "teamId" IS NULL))
UNION ALL SELECT 'D validate', 'must be 0: LibraryAgent_owner_matches_placement violators', count(*)
    FROM "LibraryAgent"
    WHERE NOT (("ownerType" = 'USER' AND "userId" IS NOT NULL)
            OR ("ownerType" = 'TEAM' AND "userId" IS NULL AND "organizationId" IS NOT NULL AND "teamId" IS NOT NULL)
            OR ("ownerType" = 'ORG' AND "userId" IS NULL AND "organizationId" IS NOT NULL AND "teamId" IS NULL))
UNION ALL SELECT 'D validate', 'must be 0: LibraryAgent_shared_entry_has_no_folder violators', count(*)
    FROM "LibraryAgent" WHERE NOT ("ownerType" = 'USER' OR "folderId" IS NULL)
UNION ALL SELECT 'D validate', 'must be 0: IntegrationWebhook teamId naming no Team', count(*) FROM "IntegrationWebhook" r WHERE r."teamId" IS NOT NULL AND NOT EXISTS (SELECT 1 FROM "Team" t WHERE t."id" = r."teamId")
UNION ALL SELECT 'D validate', 'must be 0: AgentPreset teamId naming no Team', count(*) FROM "AgentPreset" r WHERE r."teamId" IS NOT NULL AND NOT EXISTS (SELECT 1 FROM "Team" t WHERE t."id" = r."teamId")
UNION ALL SELECT 'D validate', 'must be 0: LibraryFolder teamId naming no Team', count(*) FROM "LibraryFolder" r WHERE r."teamId" IS NOT NULL AND NOT EXISTS (SELECT 1 FROM "Team" t WHERE t."id" = r."teamId")
UNION ALL SELECT 'D validate', 'must be 0: Expert teamId naming no Team', count(*) FROM "Expert" r WHERE r."teamId" IS NOT NULL AND NOT EXISTS (SELECT 1 FROM "Team" t WHERE t."id" = r."teamId")
UNION ALL SELECT 'D validate', 'must be 0: LibraryAgent teamId naming no Team', count(*) FROM "LibraryAgent" r WHERE r."teamId" IS NOT NULL AND NOT EXISTS (SELECT 1 FROM "Team" t WHERE t."id" = r."teamId")
UNION ALL SELECT 'D validate', 'must be 0: AgentGraph teamId naming no Team', count(*) FROM "AgentGraph" r WHERE r."teamId" IS NOT NULL AND NOT EXISTS (SELECT 1 FROM "Team" t WHERE t."id" = r."teamId")
UNION ALL SELECT 'D validate', 'must be 0: ChatSession teamId naming no Team', count(*) FROM "ChatSession" r WHERE r."teamId" IS NOT NULL AND NOT EXISTS (SELECT 1 FROM "Team" t WHERE t."id" = r."teamId")
UNION ALL SELECT 'D validate', 'must be 0: AgentGraphExecution teamId naming no Team', count(*) FROM "AgentGraphExecution" r WHERE r."teamId" IS NOT NULL AND NOT EXISTS (SELECT 1 FROM "Team" t WHERE t."id" = r."teamId")
UNION ALL SELECT 'D validate', 'must be 0: IntegrationWebhook rows whose team is in another organization (they would block that organization''s erasure)', count(*)
    FROM "IntegrationWebhook" r JOIN "Team" t ON t."id" = r."teamId" WHERE t."orgId" <> r."organizationId"
UNION ALL SELECT 'D validate', 'must be 0: AgentPreset rows whose team is in another organization (they would block that organization''s erasure)', count(*)
    FROM "AgentPreset" r JOIN "Team" t ON t."id" = r."teamId" WHERE t."orgId" <> r."organizationId"
UNION ALL SELECT 'D validate', 'must be 0: LibraryFolder rows whose team is in another organization (they would block that organization''s erasure)', count(*)
    FROM "LibraryFolder" r JOIN "Team" t ON t."id" = r."teamId" WHERE t."orgId" <> r."organizationId"
UNION ALL SELECT 'D validate', 'must be 0: Expert rows whose team is in another organization (they would block that organization''s erasure)', count(*)
    FROM "Expert" r JOIN "Team" t ON t."id" = r."teamId" WHERE t."orgId" <> r."organizationId"
UNION ALL SELECT 'D validate', 'must be 0: LibraryAgent rows whose team is in another organization (they would block that organization''s erasure)', count(*)
    FROM "LibraryAgent" r JOIN "Team" t ON t."id" = r."teamId" WHERE t."orgId" <> r."organizationId"
UNION ALL SELECT 'D validate', 'must be 0: AgentGraph rows whose team is in another organization (they would block that organization''s erasure)', count(*)
    FROM "AgentGraph" r JOIN "Team" t ON t."id" = r."teamId" WHERE t."orgId" <> r."organizationId"
UNION ALL SELECT 'D validate', 'ChatSession rows whose team is in another organization (information: account erasure moves them off that team)', count(*)
    FROM "ChatSession" r JOIN "Team" t ON t."id" = r."teamId" WHERE t."orgId" <> r."organizationId"
UNION ALL SELECT 'D validate', 'AgentGraphExecution rows whose team is in another organization (information: account erasure moves them off that team)', count(*)
    FROM "AgentGraphExecution" r JOIN "Team" t ON t."id" = r."teamId" WHERE t."orgId" <> r."organizationId"
UNION ALL SELECT 'D validate', 'team foreign keys already ON DELETE RESTRICT (of 8)', count(*)
    FROM pg_constraint c JOIN pg_class r ON r.oid = c.conrelid JOIN pg_namespace s ON s.oid = r.relnamespace
    WHERE s.nspname = current_schema() AND c.contype = 'f' AND c.confdeltype = 'r'
      AND c.conname IN ('IntegrationWebhook_teamId_fkey', 'AgentPreset_teamId_fkey', 'LibraryFolder_teamId_fkey', 'Expert_teamId_fkey',
                        'LibraryAgent_teamId_fkey', 'AgentGraph_teamId_fkey', 'ChatSession_teamId_fkey', 'AgentGraphExecution_teamId_fkey');

-- D (gate, continued). Workflows in organizations that no longer exist that
-- someone outside uses, with the sub-workflows they run there, that the
-- clean-up keeps but can't move to their owner's personal organization: one
-- that names no person, or whose owner has no live personal organization.
-- Each would keep naming the gone organization, and a team's, its team gone,
-- stops the deploy at 20261222120300_tenancy_keys_validate.
-- "Someone outside uses" is the clean-up's rule (gone_workflow_in_use), as in
-- section A2. Account erasure's copy for a member who leaves
-- (shared_agents._LEAVING_MEMBER_GRAPHS_OTHERS_USE) keeps less, and
-- backend/data/account_erasure/outside_use_rule_test.py checks that all of
-- them read the same kinds of use.
WITH RECURSIVE gone AS (
    SELECT ids."id" FROM (
        SELECT DISTINCT "organizationId" AS "id" FROM "AgentGraph"
        UNION SELECT DISTINCT "organizationId" FROM "LibraryAgent"
        UNION SELECT DISTINCT "organizationId" FROM "LibraryFolder"
        UNION SELECT DISTINCT "organizationId" FROM "AgentPreset"
        UNION SELECT DISTINCT "organizationId" FROM "AgentGraphExecution"
        UNION SELECT DISTINCT "organizationId" FROM "ChatSession"
        UNION SELECT DISTINCT "organizationId" FROM "IntegrationWebhook"
        UNION SELECT DISTINCT "organizationId" FROM "Expert"
        UNION SELECT DISTINCT "organizationId" FROM "ExpertPod"
        UNION SELECT DISTINCT "organizationId" FROM "UserWorkspaceFile"
        UNION SELECT DISTINCT "organizationId" FROM "UserWorkspaceFolder"
        UNION SELECT DISTINCT "organizationId" FROM "PendingHumanReview"
        UNION SELECT DISTINCT "organizationId" FROM "AlertCondition"
        UNION SELECT DISTINCT "organizationId" FROM "BuilderSearchHistory"
        UNION SELECT DISTINCT "organizationId" FROM "ActivityEvent"
        UNION SELECT DISTINCT "organizationId" FROM "UserNotificationBatch"
        UNION SELECT DISTINCT "organizationId" FROM "APIKey"
        UNION SELECT DISTINCT "organizationId" FROM "OAuthApplication"
        UNION SELECT DISTINCT "organizationId" FROM "SkillHead"
        UNION SELECT DISTINCT "organizationId" FROM "SkillVersion"
        UNION SELECT DISTINCT "organizationId" FROM "SkillLearningSource"
        UNION SELECT DISTINCT "organizationId" FROM "SkillLearningReview"
        UNION SELECT DISTINCT "organizationId" FROM "SkillSuppression"
        UNION SELECT DISTINCT "organizationId" FROM "SkillUseEvent"
        UNION SELECT DISTINCT "organizationId" FROM "SkillListing"
        UNION SELECT DISTINCT "organizationId" FROM "SkillListingVersion"
        UNION SELECT DISTINCT "organizationId" FROM "StoreListingVersion"
    ) ids
    WHERE ids."id" IS NOT NULL
      AND NOT EXISTS (SELECT 1 FROM "Organization" o WHERE o."id" = ids."id")
),
in_use ("id") AS (
    SELECT DISTINCT g."id"
    FROM "AgentGraph" g
    WHERE g."organizationId" IN (SELECT "id" FROM gone)
      AND (EXISTS (SELECT 1 FROM "LibraryAgent" la WHERE la."agentGraphId" = g."id" AND la."organizationId" NOT IN (SELECT "id" FROM gone))
           OR EXISTS (SELECT 1 FROM "AgentPreset" p WHERE p."agentGraphId" = g."id" AND p."organizationId" NOT IN (SELECT "id" FROM gone))
           OR EXISTS (SELECT 1 FROM "AgentGraphExecution" e WHERE e."agentGraphId" = g."id" AND e."organizationId" NOT IN (SELECT "id" FROM gone))
           OR EXISTS (SELECT 1 FROM "StoreListingVersion" v WHERE v."agentGraphId" = g."id")
           OR EXISTS (SELECT 1 FROM "AgentGraphGrant" gr WHERE gr."agentGraphId" = g."id")
           OR EXISTS (SELECT 1 FROM "AgentNode" n JOIN "AgentGraph" parent ON parent."id" = n."agentGraphId" AND parent."version" = n."agentGraphVersion"
                      WHERE n."agentBlockId" = 'e189baac-8c20-45a1-94a7-55177ea42565' AND n."constantInput"->>'graph_id' = g."id" AND parent."organizationId" NOT IN (SELECT "id" FROM gone)))
    UNION
    SELECT sub."id"
    FROM in_use s
    JOIN "AgentNode" n ON n."agentGraphId" = s."id" AND n."agentBlockId" = 'e189baac-8c20-45a1-94a7-55177ea42565'
    JOIN "AgentGraph" sub ON sub."id" = n."constantInput"->>'graph_id' AND sub."organizationId" IN (SELECT "id" FROM gone)
)
SELECT 'D validate' AS section,
       'must be 0: workflows in organizations that no longer exist that someone outside uses and the clean-up can''t move (no person, or an owner without a live personal organization)' AS item,
       count(DISTINCT g."id") AS n
FROM "AgentGraph" g
WHERE g."id" IN (SELECT "id" FROM in_use)
  AND g."organizationId" IN (SELECT "id" FROM gone)
  AND (g."userId" IS NULL OR NOT EXISTS (
      SELECT 1 FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
      WHERE m."userId" = g."userId" AND m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL));

-- E. What the guards (20261222120202_tenancy_guards) refuse from now on, for
-- rows that are already so
-- (each refused only when its owner columns change; counted, not changed):
-- a restricted API key whose other team is another organization's, a store
-- listing version placed apart from its workflow or listing, an owned
-- library entry placed apart from its workflow. Rows whose team is another
-- organization's are gated in D.
SELECT 'E guards' AS section, 'API keys whose other team column names a team of another organization' AS item, count(*) AS n
    FROM "APIKey" k JOIN "Team" t ON t."id" = k."teamId"
    WHERE k."teamIdRestriction" IS NOT NULL AND k."teamId" <> k."teamIdRestriction"
      AND t."orgId" <> k."organizationId"
UNION ALL SELECT 'E guards', 'StoreListingVersion apart from its workflow (org or team) or listing (org)', count(*)
    FROM "StoreListingVersion" v
    JOIN "AgentGraph" g ON g."id" = v."agentGraphId" AND g."version" = v."agentGraphVersion"
    JOIN "StoreListing" l ON l."id" = v."storeListingId"
    WHERE v."organizationId" IS DISTINCT FROM g."organizationId"
       OR v."teamId" IS DISTINCT FROM g."teamId"
       OR v."organizationId" IS DISTINCT FROM l."owningOrgId"
UNION ALL SELECT 'E guards', 'owned library entries (isCreatedByUser) apart from their workflow', count(*)
    FROM "LibraryAgent" la
    JOIN "AgentGraph" g ON g."id" = la."agentGraphId" AND g."version" = la."agentGraphVersion"
    WHERE la."isCreatedByUser"
      AND (la."userId" IS DISTINCT FROM g."userId"
           OR la."organizationId" IS DISTINCT FROM g."organizationId"
           OR la."teamId" IS DISTINCT FROM g."teamId")
UNION ALL SELECT 'E guards', 'person-owned workflows whose owner is not an active member of their (live) org', count(*)
    FROM "AgentGraph" g JOIN "Organization" o ON o."id" = g."organizationId"
    WHERE g."userId" IS NOT NULL AND o."deletedAt" IS NULL
      AND NOT EXISTS (SELECT 1 FROM "OrgMember" m WHERE m."orgId" = g."organizationId" AND m."userId" = g."userId" AND m."status" = 'ACTIVE');

-- F. Erasure (account_erasure/other_members.py): team organizations with
-- exactly one active member where someone not active (suspended, removed,
-- invited) still holds rows. Erasing that one member's account clears the
-- others' part first, by the removal's rule.
WITH sole AS (
    SELECT o."id"
    FROM "Organization" o
    WHERE NOT o."isPersonal" AND o."deletedAt" IS NULL
      AND (SELECT count(*) FROM "OrgMember" m WHERE m."orgId" = o."id" AND m."status" = 'ACTIVE') = 1
),
active AS (
    SELECT m."orgId", m."userId" FROM "OrgMember" m WHERE m."status" = 'ACTIVE' AND m."orgId" IN (SELECT "id" FROM sole)
),
others AS (
    SELECT "organizationId" AS org_id, "userId" AS user_id FROM "AgentGraph" WHERE "organizationId" IN (SELECT "id" FROM sole) AND "userId" IS NOT NULL
    UNION SELECT "organizationId", "userId" FROM "LibraryAgent" WHERE "organizationId" IN (SELECT "id" FROM sole) AND "userId" IS NOT NULL
    UNION SELECT "organizationId", "userId" FROM "LibraryFolder" WHERE "organizationId" IN (SELECT "id" FROM sole)
    UNION SELECT "organizationId", "userId" FROM "AgentPreset" WHERE "organizationId" IN (SELECT "id" FROM sole)
    UNION SELECT "organizationId", "userId" FROM "AgentGraphExecution" WHERE "organizationId" IN (SELECT "id" FROM sole)
    UNION SELECT "organizationId", "userId" FROM "ChatSession" WHERE "organizationId" IN (SELECT "id" FROM sole)
    UNION SELECT "organizationId", "userId" FROM "IntegrationWebhook" WHERE "organizationId" IN (SELECT "id" FROM sole)
    UNION SELECT "organizationId", "ownerUserId" FROM "Expert" WHERE "organizationId" IN (SELECT "id" FROM sole)
)
SELECT 'F erasure' AS section, 'team orgs with one active member' AS item, (SELECT count(*) FROM sole) AS n
UNION ALL SELECT 'F erasure', 'of those, where someone not active holds rows', count(DISTINCT x.org_id)
    FROM others x WHERE NOT EXISTS (SELECT 1 FROM active a WHERE a."orgId" = x.org_id AND a."userId" = x.user_id)
UNION ALL SELECT 'F erasure', '(org, person not active) pairs holding rows there', count(*)
    FROM others x WHERE NOT EXISTS (SELECT 1 FROM active a WHERE a."orgId" = x.org_id AND a."userId" = x.user_id);

ROLLBACK;
