-- Data step 3: skill owner keys take their organization, then the old unique
-- keys go, now that the base's keys stand beside them.
--
-- Moved here from the branch's own migrations when it took the landed
-- additive schema (20261218120000 to 20261218120313). Each part names the
-- branch migration it came from; the statements are that migration's own,
-- except where a comment says what changed.
-- The old keys are dropped IF EXISTS.
--
-- Before this step is cut into its own pull request into dev: rewrite only the
-- owner keys not yet prefixed, as the base's code writes them prefixed.

-- From 20261016173000_private_experts_skills_org, lines 53-54, 67-68, 79-80,
-- 91-92, 103-104, 115-116.

UPDATE "SkillLearningSource" SET "ownerKey" = 'org:' || "organizationId" || ':' || "ownerKey"
WHERE "organizationId" IS NOT NULL;

UPDATE "SkillLearningReview" SET "ownerKey" = 'org:' || "organizationId" || ':' || "ownerKey"
WHERE "organizationId" IS NOT NULL;

UPDATE "SkillHead" SET "ownerKey" = 'org:' || "organizationId" || ':' || "ownerKey"
WHERE "organizationId" IS NOT NULL;

UPDATE "SkillVersion" SET "ownerKey" = 'org:' || "organizationId" || ':' || "ownerKey"
WHERE "organizationId" IS NOT NULL;

UPDATE "SkillSuppression" SET "ownerKey" = 'org:' || "organizationId" || ':' || "ownerKey"
WHERE "organizationId" IS NOT NULL;

UPDATE "SkillUseEvent" SET "ownerKey" = 'org:' || "organizationId" || ':' || "ownerKey"
WHERE "organizationId" IS NOT NULL;

-- From 20260826120000_org_single_owner, line 75.
DROP INDEX IF EXISTS "LibraryAgent_userId_agentGraphId_agentGraphVersion_key";

-- From 20260827120000_share_tenancy_validation_locks, line 1.
DROP INDEX IF EXISTS "UserWorkspaceFolder_workspaceId_name_root_key";

-- From 20261016120000_scope_live_workspace_names, line 2.
DROP INDEX IF EXISTS "UserWorkspaceFile_workspaceId_path_live_key";

-- From 20261016120000_scope_live_workspace_names, line 5.
DROP INDEX IF EXISTS "UserWorkspaceFolder_workspaceId_parentId_name_live_key";

-- From 20261016173000_private_experts_skills_org, line 4.
DROP INDEX IF EXISTS "Expert_ownerUserId_sourceTemplateId_key";

-- From 20261016173000_private_experts_skills_org, line 128.
DROP INDEX IF EXISTS "ExpertPod_userId_name_key";

-- From 20261101130000_library_folder_root_name_per_scope, line 8.
DROP INDEX IF EXISTS "LibraryFolder_userId_name_root_live_key";
