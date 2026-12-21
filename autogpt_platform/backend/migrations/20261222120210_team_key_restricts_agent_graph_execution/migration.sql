-- AgentGraphExecution's team key refuses a team's delete while the team still
-- holds the row (ON DELETE RESTRICT, as schema.prisma says). The app archives a
-- deleted team and keeps its rows there, and account erasure clears what is in
-- an organization's teams before it deletes them
-- (backend/data/account_erasure).
--
-- Added NOT VALID here and validated in 20261222120300_tenancy_keys_validate:
-- the swap takes an ACCESS EXCLUSIVE lock on "AgentGraphExecution" and on
-- "Team" (the old key's triggers live on both), held only until this commit, so
-- each table's swap is in a file of its own and reads nothing. A short lock
-- timeout bounds the wait: a table busy past it fails the migration, which can
-- run again.

-- Fail rather than queue every query on the two tables behind a long
-- transaction.
SET LOCAL lock_timeout = '2s';

-- From 20260827180000_assert_tenant_integrity, lines 176-207.

ALTER TABLE "AgentGraphExecution"
  DROP CONSTRAINT IF EXISTS "AgentGraphExecution_teamId_fkey",
  ADD CONSTRAINT "AgentGraphExecution_teamId_fkey"
    FOREIGN KEY ("teamId") REFERENCES "Team"("id") ON DELETE RESTRICT ON UPDATE CASCADE NOT VALID;
