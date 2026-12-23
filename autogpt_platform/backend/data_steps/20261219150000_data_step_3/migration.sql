-- Data step 3: the old unique keys go, now that the base's keys stand beside
-- them. Not applied by `prisma migrate deploy`: it runs in a release after the
-- code that needs it is in production, as an older server's writes rely on
-- these keys. The skill owner keys' rewrite is beside it, in
-- 20261219150000_data_step_3_owner_keys.
-- The old keys are dropped IF EXISTS.

-- Fail rather than queue every query on a table behind a long transaction.
SET LOCAL lock_timeout = '5s';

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
