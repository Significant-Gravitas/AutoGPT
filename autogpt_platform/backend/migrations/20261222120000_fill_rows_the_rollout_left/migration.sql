-- A clean-up before the tenancy checks and guards that follow it. First,
-- rows that a server older than 20261219120000_base_keys_and_views wrote
-- while those migrations rolled out, and that nothing placed, are filled as
-- 20261219130000_data_step_1 filled the rows it found. Those migrations
-- placed such rows as they were written (20261219120000_base_keys_and_views
-- for workspace files and folders, 20261219125900 for learned skills,
-- 20261219125901 for experts, expert pods and skill listings, and
-- personal_routine_organization for routines), except where the owner had no
-- personal organization yet. Those are filled here if they can be now.
--
-- Every fill touches only rows still empty (or a memory row still missing),
-- and the last part only rows whose organization no longer exists, so the
-- file can run again and leaves every row the current code wrote as it is.
--
-- It runs first: the workspace guard of 20261222120202_tenancy_guards makes
-- a workspace row's scope immutable, after which nothing could place one;
-- the rewrite of the skill owner keys (20261222120100) needs each row's
-- organization; and the library scope key becomes required (20261222120200).
--
-- A workspace row whose owner still has no personal organization stays set
-- aside ("__legacy_quarantine__"), as it is now.

-- Fail rather than queue every query on a table behind a long transaction,
-- and stop a fill that runs far longer than a rehearsal's.
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30min';

-- Workspace files and folders still unplaced, by the rules of
-- 20261219130000_data_step_1 (lines 48-160): a file under /skills/ becomes
-- its user's own config; a file under /sessions/<chat>/ takes that chat's
-- organization and team; every other file, and a folder whose files don't
-- share one scope, goes to its owner's personal organization and its default
-- team; a folder whose files all share one scope goes there.

UPDATE "UserWorkspaceFile" file
SET "scopeResolved" = true,
    "isUserGlobalConfig" = true,
    "scopeKey" = '__user_global__'
WHERE file.path LIKE '/skills/%'
  AND NOT file."scopeResolved";

WITH session_files AS (
    SELECT
        file.id,
        session.id AS session_id,
        session."organizationId" AS organization_id,
        COALESCE(session."teamId", personal_default.id) AS team_id
    FROM "UserWorkspaceFile" file
    JOIN "UserWorkspace" workspace ON workspace.id = file."workspaceId"
    JOIN "ChatSession" session
      ON session.id = substring(file.path FROM '^/sessions/([^/]+)/')
     AND session."userId" = workspace."userId"
    LEFT JOIN LATERAL (
        SELECT team.id
        FROM "Organization" org
        JOIN "Team" team
          ON team."orgId" = org.id
         AND team."isDefault"
         AND team."archivedAt" IS NULL
        WHERE org.id = session."organizationId"
          AND org."isPersonal"
          AND org."deletedAt" IS NULL
          AND session."teamId" IS NULL
        ORDER BY team."createdAt", team.id
        LIMIT 1
    ) personal_default ON true
    WHERE file.path ~ '^/sessions/[^/]+/'
      AND NOT file."scopeResolved"
)
UPDATE "UserWorkspaceFile" file
SET "organizationId" = session_files.organization_id,
    "teamId" = session_files.team_id,
    "sessionId" = session_files.session_id,
    "scopeResolved" = true,
    "scopeKey" = COALESCE(session_files.organization_id, '__personal__')
        || ':' || COALESCE(session_files.team_id, '__org__')
FROM session_files
WHERE file.id = session_files.id;

WITH owner_scopes AS (
    SELECT DISTINCT ON (workspace.id)
        workspace.id AS workspace_id,
        member."orgId" AS organization_id,
        team.id AS team_id
    FROM "UserWorkspace" workspace
    JOIN "OrgMember" member
      ON member."userId" = workspace."userId" AND member."isOwner"
    JOIN "Organization" org
      ON org.id = member."orgId" AND org."isPersonal" AND org."deletedAt" IS NULL
    JOIN "Team" team
      ON team."orgId" = org.id AND team."isDefault" AND team."archivedAt" IS NULL
    ORDER BY workspace.id, member."createdAt", member.id, team."createdAt", team.id
)
UPDATE "UserWorkspaceFile" file
SET "organizationId" = owner_scopes.organization_id,
    "teamId" = owner_scopes.team_id,
    "sessionId" = NULL,
    "scopeResolved" = true,
    "scopeKey" = owner_scopes.organization_id || ':' || owner_scopes.team_id
FROM owner_scopes
WHERE file."workspaceId" = owner_scopes.workspace_id
  AND NOT file."scopeResolved";

WITH compatible_folders AS (
    SELECT
        "folderId",
        MIN("organizationId") AS organization_id,
        MIN("teamId") AS team_id,
        MIN("scopeKey") AS scope_key
    FROM "UserWorkspaceFile"
    WHERE "folderId" IS NOT NULL
    GROUP BY "folderId"
    HAVING BOOL_AND("scopeResolved")
       AND BOOL_AND(NOT "isUserGlobalConfig")
       AND COUNT(DISTINCT "scopeKey") = 1
)
UPDATE "UserWorkspaceFolder" folder
SET "organizationId" = compatible_folders.organization_id,
    "teamId" = compatible_folders.team_id,
    "scopeKey" = compatible_folders.scope_key,
    "scopeResolved" = true
FROM compatible_folders
WHERE folder.id = compatible_folders."folderId"
  AND NOT folder."scopeResolved";

WITH owner_scopes AS (
    SELECT DISTINCT ON (workspace.id)
        workspace.id AS workspace_id,
        member."orgId" AS organization_id,
        team.id AS team_id
    FROM "UserWorkspace" workspace
    JOIN "OrgMember" member
      ON member."userId" = workspace."userId" AND member."isOwner"
    JOIN "Organization" org
      ON org.id = member."orgId" AND org."isPersonal" AND org."deletedAt" IS NULL
    JOIN "Team" team
      ON team."orgId" = org.id AND team."isDefault" AND team."archivedAt" IS NULL
    ORDER BY workspace.id, member."createdAt", member.id, team."createdAt", team.id
)
UPDATE "UserWorkspaceFolder" folder
SET "organizationId" = owner_scopes.organization_id,
    "teamId" = owner_scopes.team_id,
    "scopeResolved" = true,
    "scopeKey" = owner_scopes.organization_id || ':' || owner_scopes.team_id
FROM owner_scopes
WHERE folder."workspaceId" = owner_scopes.workspace_id
  AND NOT folder."scopeResolved";

-- A user's own config under /skills/ goes into their personal organization's
-- default team, as 20261219140000_data_step_2 (lines 33-44) moved it. Only a
-- row placed above, or set aside as config while its owner had no personal
-- organization, is still there: the current code stores such a file in a
-- team.
UPDATE "UserWorkspaceFile" f
SET "organizationId" = m."orgId", "teamId" = t."id", "isUserGlobalConfig" = false,
    "scopeKey" = m."orgId" || ':' || t."id", "scopeResolved" = true
FROM "UserWorkspace" w JOIN (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m ON m."userId" = w."userId"
JOIN "Team" t ON t."orgId" = m."orgId" AND t."isDefault" AND t."archivedAt" IS NULL
WHERE f."workspaceId" = w."id" AND f."isUserGlobalConfig"
AND (f."path" LIKE '/skills/%' OR f."path" ~ '^/experts/[^/]+/skills/');

-- A file in a folder of another scope goes to the top level of its own
-- (20261219130000_data_step_1, lines 162-166), where its scope lists it.
UPDATE "UserWorkspaceFile" file
SET "folderId" = NULL
FROM "UserWorkspaceFolder" folder
WHERE file."folderId" = folder.id
  AND file."scopeKey" <> folder."scopeKey";

-- Experts, learned skills, expert pods and skill listings still without an
-- organization (20261219130000_data_step_1, lines 172-273): an expert takes
-- its owner's personal organization and its default team; a chat's learning
-- source (and its reviews) the chat's organization; every other row its
-- owner's personal organization.

UPDATE "Expert" e SET "organizationId" = m."orgId", "teamId" = t."id"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
JOIN "Team" t ON t."orgId" = m."orgId" AND t."isDefault" AND t."archivedAt" IS NULL
WHERE e."ownerUserId" = m."userId" AND e."organizationId" IS NULL AND NOT e."isTemplate";

UPDATE "SkillLearningSource" r SET "organizationId" = c."organizationId"
FROM "ChatSession" c WHERE r."sourceKind" = 'chat_session'
AND r."sourceId" = c."id" AND r."userId" = c."userId"
AND c."organizationId" IS NOT NULL AND r."organizationId" IS NULL;
UPDATE "SkillLearningSource" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId" AND r."organizationId" IS NULL;

UPDATE "SkillLearningReview" r SET "organizationId" = s."organizationId"
FROM "SkillLearningSource" s WHERE r."sourceId" = s."id"
AND r."organizationId" IS NULL AND s."organizationId" IS NOT NULL;
UPDATE "SkillLearningReview" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId" AND r."organizationId" IS NULL;

UPDATE "SkillHead" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId" AND r."organizationId" IS NULL;

UPDATE "SkillVersion" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId" AND r."organizationId" IS NULL;

UPDATE "SkillSuppression" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId" AND r."organizationId" IS NULL;

UPDATE "SkillUseEvent" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId" AND r."organizationId" IS NULL;

UPDATE "ExpertPod" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId" AND r."organizationId" IS NULL;

UPDATE "SkillListing" s SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE s."owningUserId" = m."userId" AND s."organizationId" IS NULL;

-- Private memory (20261219130000_data_step_1, lines 279-301): each user's
-- original personal organization, and the memory scopes of the user and of
-- their experts in it, where still missing. Only an expert in that
-- organization: the code registers one in another organization under that
-- organization's scope, on first use. A personal routine without an
-- organization takes the personal one; 20261219130000_data_step_1 rewrote
-- every personal routine, which personal_routine_organization refuses for one
-- already placed elsewhere.

INSERT INTO "PersonalMemoryOrganization" ("userId", "organizationId")
SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
ORDER BY m."userId", m."createdAt", m."id"
ON CONFLICT DO NOTHING;

INSERT INTO "MemoryScopeRegistry" ("scopeKey", "userId", "groupId")
SELECT "userId", "userId", 'user_' || "userId" FROM "PersonalMemoryOrganization"
ON CONFLICT DO NOTHING;

INSERT INTO "MemoryScopeRegistry" ("scopeKey", "userId", "expertId", "groupId")
SELECT 'expert_' || encode(sha256(convert_to(e."id", 'UTF8')), 'hex'),
       e."ownerUserId", e."id", 'expert_' || encode(sha256(convert_to(e."id", 'UTF8')), 'hex')
FROM "Expert" e JOIN "PersonalMemoryOrganization" p ON p."userId" = e."ownerUserId"
WHERE NOT e."isTemplate" AND e."organizationId" = p."organizationId"
ON CONFLICT DO NOTHING;

UPDATE "ExpertRoutine" r SET "organizationId" = p."organizationId"
FROM "PersonalMemoryOrganization" p
WHERE r."userId" = p."userId" AND r."expertId" IS NULL
  AND r."organizationId" IS NULL;

-- Library entries still without a scope key, which 20261222120200 makes
-- required (20261219115900_library_agent_scope_key_fill's fill).
UPDATE "LibraryAgent"
SET "scopeKey" = COALESCE("organizationId", '__personal__')
    || ':' || COALESCE("teamId", '__org__')
WHERE "scopeKey" IS NULL;

-- Rows whose organization is gone. Erasing an account deletes the
-- organizations it was the last active member of. Until erasure cleared the
-- other members' parts first (backend/data/account_erasure/other_members.py),
-- what a suspended or removed member still had in one stayed: it names an
-- organization that no longer exists, and its team, deleted with it, is
-- NULL. It goes here by the rule removing the member follows, keeping more
-- (below): what someone outside still uses is kept, and the rest is deleted,
-- in an order the foreign keys accept. The stored contents of the deleted
-- workspace files and the memory graphs are not in this database. The
-- scheduler deletes a schedule whose workflow is gone the next time it fires.
--
-- A kept workflow moves, every version, to its owner's personal organization
-- and that organization's default team, still theirs, as erasure now moves
-- one (shared_agents.hand_over_from_leaving_org), and where the erasure that
-- left it put the same member's store listings. A kept workflow the move
-- can't rehome stays where it is, still naming the gone organization: one
-- that names no person (a team's or the organization's), or whose owner has
-- no live personal organization. A team's, its team gone too, fails
-- AgentGraph_owner_matches_placement, so the deploy stops at
-- 20261222120300_tenancy_keys_validate. The read-only check
-- backend/scripts/check_before_tenancy_keys.sql counts both kinds in its
-- section D, which must be 0 before these migrations run.
--
-- Each list below is a temporary table, analyzed once filled: autovacuum
-- never analyzes one, and without statistics the planner guesses a few
-- thousand rows and can scan AgentGraphExecution whole for each statement
-- that reads it, where the organization index finds the few rows there are.

DROP TABLE IF EXISTS pg_temp.gone_organization;
CREATE TEMP TABLE gone_organization ("id" TEXT PRIMARY KEY) ON COMMIT DROP;

-- Every table whose organization column has no foreign key: the others went
-- with the organization.
INSERT INTO gone_organization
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
  AND NOT EXISTS (SELECT 1 FROM "Organization" o WHERE o."id" = ids."id");
ANALYZE gone_organization;

-- The workflows there that someone outside still uses, and the sub-workflows
-- they run (AgentExecutorBlock) that are there too. The rule is erasure's
-- (backend/data/account_erasure/shared_agents.py,
-- _LEAVING_MEMBER_GRAPHS_OTHERS_USE), outside being any organization that
-- still exists: a library entry, preset or run there counts, and so does a
-- workflow there that runs it as a sub-workflow. It keeps more in two places:
-- - Any store listing version of the workflow counts, its owner's own too,
--   where erasure counts only one of another account's listings (or an
--   expert's use of one). The erasure that left these rows moved the
--   members' listings to their personal organizations and kept them live,
--   and a listing version holds its workflow (ON DELETE RESTRICT), so the
--   workflow joins its listing there rather than taking the listing with it.
-- - Any grant left on the workflow counts, where erasure leaves out grants to
--   the member and to the organization's own members and teams. A gone
--   organization's grants went with it (their organization key cascades), so
--   one still here names a live organization.
-- The check to run before these migrations counts with the same rule
-- (scripts/check_before_tenancy_keys.sql, sections A2 and D), and
-- backend/data/account_erasure/outside_use_rule_test.py checks that the three
-- copies read the same kinds of use.
DROP TABLE IF EXISTS pg_temp.gone_workflow_in_use;
CREATE TEMP TABLE gone_workflow_in_use ("id" TEXT PRIMARY KEY) ON COMMIT DROP;

INSERT INTO gone_workflow_in_use
WITH RECURSIVE in_use ("id") AS (
    SELECT DISTINCT g."id"
    FROM "AgentGraph" g
    WHERE g."organizationId" IN (SELECT "id" FROM gone_organization)
      AND (
          EXISTS (
              SELECT 1 FROM "LibraryAgent" la
              WHERE la."agentGraphId" = g."id"
                AND la."organizationId" NOT IN (SELECT "id" FROM gone_organization)
          )
          OR EXISTS (
              SELECT 1 FROM "AgentPreset" p
              WHERE p."agentGraphId" = g."id"
                AND p."organizationId" NOT IN (SELECT "id" FROM gone_organization)
          )
          OR EXISTS (
              SELECT 1 FROM "AgentGraphExecution" e
              WHERE e."agentGraphId" = g."id"
                AND e."organizationId" NOT IN (SELECT "id" FROM gone_organization)
          )
          OR EXISTS (
              SELECT 1 FROM "StoreListingVersion" v WHERE v."agentGraphId" = g."id"
          )
          OR EXISTS (
              SELECT 1 FROM "AgentGraphGrant" gr WHERE gr."agentGraphId" = g."id"
          )
          OR EXISTS (
              SELECT 1 FROM "AgentNode" n
              JOIN "AgentGraph" parent
                ON parent."id" = n."agentGraphId"
               AND parent."version" = n."agentGraphVersion"
              -- AgentExecutorBlock (backend/blocks/agent.py)
              WHERE n."agentBlockId" = 'e189baac-8c20-45a1-94a7-55177ea42565'
                AND n."constantInput"->>'graph_id' = g."id"
                AND parent."organizationId" NOT IN (SELECT "id" FROM gone_organization)
          )
      )
    UNION
    SELECT sub."id"
    FROM in_use s
    JOIN "AgentNode" n
      ON n."agentGraphId" = s."id"
     -- AgentExecutorBlock (backend/blocks/agent.py)
     AND n."agentBlockId" = 'e189baac-8c20-45a1-94a7-55177ea42565'
    JOIN "AgentGraph" sub
      ON sub."id" = n."constantInput"->>'graph_id'
     AND sub."organizationId" IN (SELECT "id" FROM gone_organization)
)
SELECT "id" FROM in_use;
ANALYZE gone_workflow_in_use;

UPDATE "AgentGraph" g
SET "organizationId" = home."orgId", "teamId" = home."teamId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId",
           (SELECT t."id" FROM "Team" t
            WHERE t."orgId" = m."orgId" AND t."isDefault" AND t."archivedAt" IS NULL
            ORDER BY t."createdAt", t."id"
            LIMIT 1) AS "teamId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
      AND m."userId" IN (
          SELECT "userId" FROM "AgentGraph"
          WHERE "id" IN (SELECT "id" FROM gone_workflow_in_use)
      )
    ORDER BY m."userId", m."createdAt", m."id"
) home
WHERE g."userId" = home."userId"
  AND g."id" IN (SELECT "id" FROM gone_workflow_in_use)
  AND g."organizationId" IN (SELECT "id" FROM gone_organization);

-- A store listing version sits where its workflow does
-- (enforce_store_listing_version_tenancy).
UPDATE "StoreListingVersion" v
SET "organizationId" = g."organizationId", "teamId" = g."teamId"
FROM "AgentGraph" g
WHERE g."id" = v."agentGraphId" AND g."version" = v."agentGraphVersion"
  AND (v."organizationId" IN (SELECT "id" FROM gone_organization)
       OR v."agentGraphId" IN (SELECT "id" FROM gone_workflow_in_use))
  AND g."organizationId" NOT IN (SELECT "id" FROM gone_organization)
  AND (v."organizationId", v."teamId")
      IS DISTINCT FROM (g."organizationId", g."teamId");

-- The rest, in the order removing a member deletes it
-- (backend/data/account_erasure/org_segment.py, _ROWS). Learned skills:
-- reviews go with their sources, versions with their heads.
DELETE FROM "SkillLearningSource"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
DELETE FROM "SkillHead"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
DELETE FROM "SkillSuppression"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
DELETE FROM "SkillUseEvent"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
-- A review or version whose source or head lives on takes its organization.
UPDATE "SkillLearningReview" r SET "organizationId" = s."organizationId"
FROM "SkillLearningSource" s
WHERE s."id" = r."sourceId"
  AND r."organizationId" IN (SELECT "id" FROM gone_organization);
UPDATE "SkillVersion" v SET "organizationId" = h."organizationId"
FROM "SkillHead" h
WHERE h."id" = v."headId"
  AND v."organizationId" IN (SELECT "id" FROM gone_organization);

-- Search entries of what goes below, while they can still be found.
DELETE FROM "UnifiedContentEmbedding"
WHERE "contentType" = 'CHAT_SESSION' AND "contentId" IN (
    SELECT "id" FROM "ChatSession"
    WHERE "organizationId" IN (SELECT "id" FROM gone_organization)
);
DELETE FROM "UnifiedContentEmbedding"
WHERE "contentType" = 'WORKSPACE_FILE' AND "contentId" IN (
    SELECT "id" FROM "UserWorkspaceFile"
    WHERE "organizationId" IN (SELECT "id" FROM gone_organization)
);
DELETE FROM "UnifiedContentEmbedding"
WHERE "contentType" = 'LIBRARY_AGENT' AND "contentId" IN (
    SELECT "id" FROM "LibraryAgent"
    WHERE "organizationId" IN (SELECT "id" FROM gone_organization)
);

-- Messages, participants, shared files and links go with their chat.
DELETE FROM "ChatSession"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);

-- Library entries, presets and grants hold a workflow (ON DELETE RESTRICT),
-- so they go before it; an entry elsewhere filed in a folder that goes
-- leaves it (LibraryAgent_folderId_fkey is RESTRICT too).
UPDATE "LibraryAgent" SET "folderId" = NULL
WHERE "folderId" IN (
    SELECT "id" FROM "LibraryFolder"
    WHERE "organizationId" IN (SELECT "id" FROM gone_organization)
)
  AND "organizationId" NOT IN (SELECT "id" FROM gone_organization);
DELETE FROM "LibraryAgent"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
-- A preset's saved inputs would outlive it (ON DELETE SET NULL).
DELETE FROM "AgentNodeExecutionInputOutput"
WHERE "agentPresetId" IN (
    SELECT "id" FROM "AgentPreset"
    WHERE "organizationId" IN (SELECT "id" FROM gone_organization)
);
DELETE FROM "AgentPreset"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
DELETE FROM "NotificationEvent"
WHERE "userNotificationBatchId" IN (
    SELECT "id" FROM "UserNotificationBatch"
    WHERE "organizationId" IN (SELECT "id" FROM gone_organization)
);
DELETE FROM "UserNotificationBatch"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
DELETE FROM "IntegrationWebhook"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
-- Node runs, shared run files and links go with their run.
DELETE FROM "AgentGraphExecution"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
-- Nodes go with their workflow; one in use stays (above).
DELETE FROM "AgentGraph"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization)
  AND "id" NOT IN (SELECT "id" FROM gone_workflow_in_use);
DELETE FROM "LibraryFolder"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
-- An expert's routines, skill listings and credentials go with it.
DELETE FROM "Expert"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
DELETE FROM "ExpertPod"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
-- Shared chat and run files go with their file.
DELETE FROM "UserWorkspaceFile"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
DELETE FROM "UserWorkspaceFolder"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
DELETE FROM "PendingHumanReview"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
DELETE FROM "AlertCondition"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
DELETE FROM "BuilderSearchHistory"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
DELETE FROM "ActivityEvent"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
-- Versions, their files and the experts' installs go with the listing.
DELETE FROM "SkillListing"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
-- A version of a listing that lives on takes the listing's organization.
UPDATE "SkillListingVersion" v SET "organizationId" = s."organizationId"
FROM "SkillListing" s
WHERE s."id" = v."skillListingId"
  AND v."organizationId" IN (SELECT "id" FROM gone_organization);
-- An OAuth app any account still holds a live token of, its owner's own
-- included, moves to its owner's personal organization, out of any team of
-- the gone one; the rest go, their tokens and codes with them. Erasure keeps
-- one of a leaving member's only when another account holds the token
-- (other_members.py), as a removal does; this keeps the owner's own too, as
-- with listings above. One in use that can't move (it names no owner, or its
-- owner has no live personal organization) stays where it is: no key refers
-- to its organization. The read-only check counts each kind.
--
-- An app's tokens act in its organization, for active members there only
-- (backend/api/external/middleware.py, _refuse_former_member): in a gone
-- organization each one is refused. After the move other accounts' are still
-- refused, and the owner's own, issued for the gone organization, are revoked
-- in the same statement, their unused authorization codes deleted: acting in
-- the personal organization takes a fresh consent. What the move keeps is the
-- app (its client ID, secret and redirect URIs) with its owner, rather than
-- deleting it and every token for good; clearing its organization instead
-- would let each holder's token act in their own personal organization,
-- which none of them granted.
WITH moved AS (
UPDATE "OAuthApplication" a
SET "organizationId" = home."orgId", "teamIdRestriction" = NULL
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
      AND m."userId" IN (
          SELECT "ownerId" FROM "OAuthApplication"
          WHERE "organizationId" IN (SELECT "id" FROM gone_organization)
      )
    ORDER BY m."userId", m."createdAt", m."id"
) home
WHERE a."ownerId" = home."userId"
  AND a."organizationId" IN (SELECT "id" FROM gone_organization)
  AND a."isActive"
  AND (
      EXISTS (
          SELECT 1 FROM "OAuthAccessToken" t
          WHERE t."applicationId" = a."id"
            AND t."revokedAt" IS NULL AND t."expiresAt" > now()
      )
      OR EXISTS (
          SELECT 1 FROM "OAuthRefreshToken" t
          WHERE t."applicationId" = a."id"
            AND t."revokedAt" IS NULL AND t."expiresAt" > now()
      )
  )
RETURNING a."id", a."ownerId"
), owners_access AS (
    UPDATE "OAuthAccessToken" t SET "revokedAt" = now()
    FROM moved
    WHERE t."applicationId" = moved."id" AND t."userId" = moved."ownerId"
      AND t."revokedAt" IS NULL
), owners_refresh AS (
    UPDATE "OAuthRefreshToken" t
    SET "revokedAt" = COALESCE(t."revokedAt", now()), "familyRevokedAt" = now()
    FROM moved
    WHERE t."applicationId" = moved."id" AND t."userId" = moved."ownerId"
      AND t."familyRevokedAt" IS NULL
)
DELETE FROM "OAuthAuthorizationCode" c
USING moved
WHERE c."applicationId" = moved."id" AND c."userId" = moved."ownerId";
DELETE FROM "OAuthApplication" a
WHERE a."organizationId" IN (SELECT "id" FROM gone_organization)
  AND NOT (
      a."isActive"
      AND (
          EXISTS (
              SELECT 1 FROM "OAuthAccessToken" t
              WHERE t."applicationId" = a."id"
                AND t."revokedAt" IS NULL AND t."expiresAt" > now()
          )
          OR EXISTS (
              SELECT 1 FROM "OAuthRefreshToken" t
              WHERE t."applicationId" = a."id"
                AND t."revokedAt" IS NULL AND t."expiresAt" > now()
          )
      )
  );
DELETE FROM "APIKey"
WHERE "organizationId" IN (SELECT "id" FROM gone_organization);
