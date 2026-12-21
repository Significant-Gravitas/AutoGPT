-- The last step: the triggers that placed what a server older than
-- 20261219120000_base_keys_and_views wrote while those migrations rolled out
-- go, now that every server writes those rows in their place and the guards and
-- checks before this refuse one that isn't:
-- - the workspace placing triggers (20261219120000_base_keys_and_views), now
--   that enforce_workspace_artifact_scope and enforce_workspace_folder_scope
--   (20261222120202_tenancy_guards) key every row;
-- - fill_owner_organization on Expert, ExpertPod and SkillListing
--   (20261219125901_expert_and_listing_rows_take_an_organization).
-- fill_skill_row_organization (20261219125900) stays: the learned-skill
-- tables have no guard, and it keeps a row written without an organization
-- in the one the fills would give it.
--
-- After the guards, so no write lands with neither. Dropping a trigger takes
-- an ACCESS EXCLUSIVE lock on its table until the commit, so the least
-- written tables come first and the busiest last, and a short lock timeout
-- bounds each wait: a table busy past it fails the migration, which can run
-- again.

-- Fail rather than queue every query on the tables already locked.
SET LOCAL lock_timeout = '2s';

-- From 20261219125901_expert_and_listing_rows_take_an_organization.

DROP TRIGGER IF EXISTS a00_fill_owner_organization ON "SkillListing";
DROP TRIGGER IF EXISTS a00_fill_owner_organization ON "ExpertPod";
DROP TRIGGER IF EXISTS a00_fill_owner_organization ON "Expert";
DROP FUNCTION IF EXISTS fill_owner_organization();

-- From 20261219120000_base_keys_and_views.

DROP TRIGGER IF EXISTS b_resolve_unscoped_workspace_folder ON "UserWorkspaceFolder";
DROP TRIGGER IF EXISTS b_resolve_unscoped_workspace_file ON "UserWorkspaceFile";
DROP FUNCTION IF EXISTS resolve_unscoped_workspace_file();
DROP FUNCTION IF EXISTS resolve_unscoped_workspace_folder();
DROP FUNCTION IF EXISTS personal_default_scope_of_workspace(TEXT);
