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
-- Before this step is cut into its own pull request into dev, where the base's
-- code will have written rows by then: fill only rows whose organizationId is
-- still null, and insert the memory rows ON CONFLICT DO NOTHING, as the code
-- adds a missing one on first use.

-- From 20260826180000_scope_workspace_artifacts, lines 16-70.

UPDATE "UserWorkspaceFile"
SET "scopeResolved" = true,
    "isUserGlobalConfig" = true,
    "scopeKey" = '__user_global__'
WHERE path LIKE '/skills/%';

WITH session_files AS (
    SELECT
        file.id,
        session.id AS session_id,
        session."organizationId" AS organization_id,
        session."teamId" AS team_id
    FROM "UserWorkspaceFile" file
    JOIN "UserWorkspace" workspace ON workspace.id = file."workspaceId"
    JOIN "ChatSession" session
      ON session.id = substring(file.path FROM '^/sessions/([^/]+)/')
     AND session."userId" = workspace."userId"
    WHERE file.path ~ '^/sessions/[^/]+/'
      AND file."isUserGlobalConfig" = false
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
       AND COUNT(DISTINCT "scopeKey") = 1
)
UPDATE "UserWorkspaceFolder" folder
SET "organizationId" = compatible_folders.organization_id,
    "teamId" = compatible_folders.team_id,
    "scopeKey" = compatible_folders.scope_key,
    "scopeResolved" = true
FROM compatible_folders
WHERE folder.id = compatible_folders."folderId";

UPDATE "UserWorkspaceFile" file
SET "folderId" = NULL
FROM "UserWorkspaceFolder" folder
WHERE file."folderId" = folder.id
  AND folder."scopeResolved" = false;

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

UPDATE "SkillLearningSource" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId";
-- Source eligibility stays attached to the saved conversation, including
-- conversations already attributed to a non-personal organization.
UPDATE "SkillLearningSource" r SET "organizationId" = c."organizationId"
FROM "ChatSession" c WHERE r."sourceKind" = 'chat_session'
AND r."sourceId" = c."id" AND r."userId" = c."userId"
AND c."organizationId" IS NOT NULL;

UPDATE "SkillLearningReview" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId";
UPDATE "SkillLearningReview" r SET "organizationId" = s."organizationId"
FROM "SkillLearningSource" s WHERE r."sourceId" = s."id";

UPDATE "SkillHead" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId";

UPDATE "SkillVersion" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId";

UPDATE "SkillSuppression" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId";

UPDATE "SkillUseEvent" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId";

UPDATE "ExpertPod" r SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE r."userId" = m."userId";

-- From 20261016173500_skill_submission_org, lines 2-9.

UPDATE "SkillListing" s SET "organizationId" = m."orgId"
FROM (
    SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
    FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
    WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
    ORDER BY m."userId", m."createdAt", m."id"
) m
WHERE s."owningUserId" = m."userId";

-- From 20261016180000_org_private_memory, lines 6-10 and 21-28.

INSERT INTO "PersonalMemoryOrganization" ("userId", "organizationId")
SELECT DISTINCT ON (m."userId") m."userId", m."orgId"
FROM "OrgMember" m JOIN "Organization" o ON o."id" = m."orgId"
WHERE m."isOwner" AND o."isPersonal" AND o."deletedAt" IS NULL
ORDER BY m."userId", m."createdAt", m."id";

INSERT INTO "MemoryScopeRegistry" ("scopeKey", "userId", "groupId")
SELECT "userId", "userId", 'user_' || "userId" FROM "PersonalMemoryOrganization";

INSERT INTO "MemoryScopeRegistry" ("scopeKey", "userId", "expertId", "groupId")
SELECT 'expert_' || encode(sha256(convert_to(e."id", 'UTF8')), 'hex'),
       e."ownerUserId", e."id", 'expert_' || encode(sha256(convert_to(e."id", 'UTF8')), 'hex')
FROM "Expert" e JOIN "PersonalMemoryOrganization" p ON p."userId" = e."ownerUserId"
WHERE NOT e."isTemplate";

-- From 20261016220000_personal_routine_organization, lines 6-8.

UPDATE "ExpertRoutine" r SET "organizationId" = p."organizationId"
FROM "PersonalMemoryOrganization" p
WHERE r."userId" = p."userId" AND r."expertId" IS NULL;
