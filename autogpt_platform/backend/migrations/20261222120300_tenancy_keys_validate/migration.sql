-- Data step 4 (release D): validates the team keys (20261222120203 to
-- 20261222120210) and the owner checks (20261222120211, 20261222120212)
-- added NOT VALID, in this transaction of their own: each scan holds a SHARE
-- UPDATE EXCLUSIVE lock on its table (and, for a key, a ROW SHARE lock on
-- "Team"), so reads and writes of both go on. AgentGraphExecution's scan is
-- the long one (about 1.5 million rows, 3 GB, on production), so it is last.
-- A row that fails a check stops the migration before anything here holds;
-- the release's SQL counts them first.

-- A scan of a large table can outlast the role's statement timeout.
SET LOCAL statement_timeout = '30min';
SET LOCAL lock_timeout = '10s';

-- From 20260827180000_assert_tenant_integrity, lines 176-207, and
-- 20261207120001_validate_team_owned_workflows lines 6-8.

ALTER TABLE "AgentGraph" VALIDATE CONSTRAINT "AgentGraph_owner_matches_placement";
ALTER TABLE "LibraryAgent" VALIDATE CONSTRAINT "LibraryAgent_owner_matches_placement";
ALTER TABLE "LibraryAgent" VALIDATE CONSTRAINT "LibraryAgent_shared_entry_has_no_folder";
ALTER TABLE "IntegrationWebhook" VALIDATE CONSTRAINT "IntegrationWebhook_teamId_fkey";
ALTER TABLE "AgentPreset" VALIDATE CONSTRAINT "AgentPreset_teamId_fkey";
ALTER TABLE "LibraryFolder" VALIDATE CONSTRAINT "LibraryFolder_teamId_fkey";
ALTER TABLE "Expert" VALIDATE CONSTRAINT "Expert_teamId_fkey";
ALTER TABLE "LibraryAgent" VALIDATE CONSTRAINT "LibraryAgent_teamId_fkey";
ALTER TABLE "AgentGraph" VALIDATE CONSTRAINT "AgentGraph_teamId_fkey";
ALTER TABLE "ChatSession" VALIDATE CONSTRAINT "ChatSession_teamId_fkey";
ALTER TABLE "AgentGraphExecution" VALIDATE CONSTRAINT "AgentGraphExecution_teamId_fkey";
