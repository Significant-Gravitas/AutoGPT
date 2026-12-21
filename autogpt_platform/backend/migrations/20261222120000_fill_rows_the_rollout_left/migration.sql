-- Release D's clean-up, before its checks and guards: what an older server
-- wrote while release C rolled out and nothing placed, filled as data step 1
-- (20261219130000_data_step_1) filled the rows it found. Release C placed
-- such rows as they were written (20261219120000_base_keys_and_views for
-- workspace files and folders, 20261219125900 for learned skills,
-- 20261219125901 for experts, expert pods and skill listings, and
-- personal_routine_organization for routines), except where the owner had no
-- personal organization yet. Those are filled here if they can be now.
--
-- Every statement touches only rows still empty (or a memory row still
-- missing), so the file can run again and leaves every row this release's
-- code wrote as it is.
--
-- It runs first: data step 4's workspace guard
-- (20261222120202_tenancy_guards) makes a workspace row's scope immutable,
-- after which nothing could place one; the rewrite of the skill owner keys
-- (20261222120100) needs each row's organization; and the library scope key
-- becomes required (20261222120200).
--
-- A workspace row whose owner still has no personal organization stays set
-- aside ("__legacy_quarantine__"), as it is now.

-- Fail rather than queue every query on a table behind a long transaction,
-- and stop a fill that runs far longer than a rehearsal's.
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30min';

-- Workspace files and folders still unplaced, by data step 1's rules
-- (20261219130000_data_step_1, lines 48-160): a file under /skills/ becomes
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
-- default team, as data step 2 (20261219140000_data_step_2, lines 33-44)
-- moved it. Only a row placed above, or set aside as config while its owner
-- had no personal organization, is still there: this release's code stores
-- such a file in a team.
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
-- (data step 1, lines 162-166), where its scope lists it.
UPDATE "UserWorkspaceFile" file
SET "folderId" = NULL
FROM "UserWorkspaceFolder" folder
WHERE file."folderId" = folder.id
  AND file."scopeKey" <> folder."scopeKey";

-- Experts, learned skills, expert pods and skill listings still without an
-- organization (data step 1, lines 172-273): an expert takes its owner's
-- personal organization and its default team; a chat's learning source (and
-- its reviews) the chat's organization; every other row its owner's
-- personal organization.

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

-- Private memory (data step 1, lines 279-301): each user's original personal
-- organization, and the memory scopes of the user and of their experts in
-- it, where still missing. Only an expert in that organization: one of this
-- release's in another is registered under that organization's scope by the
-- code, on first use. A personal routine without an organization takes the
-- personal one; data step 1 rewrote every personal routine, which
-- personal_routine_organization refuses for one already placed elsewhere.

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
