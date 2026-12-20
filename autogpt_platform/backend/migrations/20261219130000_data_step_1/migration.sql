-- Data step 1: fills.
--
-- Moved here from the branch's own migrations when it took the landed
-- additive schema (20261218120000 to 20261218120313). Each part names the
-- branch migration it came from; the statements are that migration's own,
-- except where a comment says what changed.
--
-- Not written yet, though the landing plan's data step 1 has them: alerts and
-- briefings to their owner's personal organization (the branch deleted them,
-- 20260826210000 lines 10-18), stray team organizations home, activity events,
-- and sign-in apps.
--
-- It can run again, as the release with data steps 3 and 4 runs it first for
-- what an older server wrote while this one rolled out: each fill touches
-- only rows whose organization (or workspace scope) is still empty, and the
-- memory rows go in ON CONFLICT DO NOTHING, as the code adds a missing one on
-- first use.

-- Fail rather than queue every query on a table behind a long transaction,
-- and stop a fill that runs far longer than a rehearsal's.
SET LOCAL lock_timeout = '5s';
SET LOCAL statement_timeout = '30min';

-- From 20260826180000_scope_workspace_artifacts, lines 16-70, changed so that
-- what a chat doesn't place goes to its owner's personal organization instead
-- of being set aside, and a file keeps its folder.
--
-- Every workspace file and folder already there is placed, so none disappears:
-- - a file under /skills/ becomes the user's own config (data step 2 moves it
--   into the personal organization's default team);
-- - a file under /sessions/<chat>/ takes that chat's organization and team. A
--   chat in a personal organization with no team counts as its default team's,
--   as data step 2's triggers make every later write there; a chat in a team
--   organization with no team stays at the organization's home;
-- - every other file (uploads from the Files page or the API, the files of
--   runs started outside a chat) goes to its owner's personal organization and
--   its default team: private to the owner, never an organization others share;
-- - a folder goes where its files go: with files all in one scope, to that
--   scope; otherwise (and when empty) to the owner's personal organization's
--   default team.
-- A file keeps its folder unless the two ended up in different scopes (a
-- chat's file in a folder of the owner's uploads); then it moves to the top
-- level of its own scope. Only a workspace whose owner has no personal
-- organization stays unplaced. Each statement touches only rows still
-- unplaced (the last, only rows whose folder is in another scope), so the step
-- can run again.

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

UPDATE "UserWorkspaceFile" file
SET "folderId" = NULL
FROM "UserWorkspaceFolder" folder
WHERE file."folderId" = folder.id
  AND file."scopeKey" <> folder."scopeKey";

-- From 20261016173000_private_experts_skills_org, lines 8-18.

-- Match the personal-memory anchor: the oldest owned, non-deleted personal org.
-- Membership in someone else's personal org never grants it the owner's data.
UPDATE "Expert" e SET "organizationId" = m."orgId", "teamId" = t."id"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
JOIN "Team" t ON t."orgId" = m."orgId" AND t."isDefault"
WHERE e."ownerUserId" = m."userId" AND e."organizationId" IS NULL AND NOT e."isTemplate";

-- From 20261016173000_private_experts_skills_org, lines 39-52, 57-66, 71-78,
-- 83-90, 95-102, 107-114.
-- and 119-126: the fills of the columns the additive schema added.

-- Source eligibility stays attached to the saved conversation, including
-- conversations already attributed to a non-personal organization; every
-- other source goes to its user's personal organization. (The retired
-- migration filled the personal organization first and then overwrote it
-- with the chat's; filling the chat's first, only where still empty, ends
-- the same and lets the step run again.)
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

-- A review goes with its source, as above: the source's first, then the
-- personal organization, each only where still empty.
UPDATE "SkillLearningReview" r SET "organizationId" = s."organizationId"
FROM "SkillLearningSource" s WHERE r."sourceId" = s."id"
AND r."organizationId" IS NULL;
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

-- From 20261016173500_skill_submission_org, lines 2-9.

UPDATE "SkillListing" s SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE s."owningUserId" = m."userId" AND s."organizationId" IS NULL;

-- From 20261016180000_org_private_memory, lines 6-10 and 21-28.

-- ON CONFLICT DO NOTHING (added): the code adds a missing row on first use,
-- and the step can run again.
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
WHERE NOT e."isTemplate"
ON CONFLICT DO NOTHING;

-- From 20261016220000_personal_routine_organization, lines 6-8.

UPDATE "ExpertRoutine" r SET "organizationId" = p."organizationId"
FROM "PersonalMemoryOrganization" p
WHERE r."userId" = p."userId" AND r."expertId" IS NULL;
