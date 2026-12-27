-- AgentGraphExecution's team key refuses a team's delete while the team still
-- holds the row (ON DELETE RESTRICT, as schema.prisma says). The app archives a
-- deleted team and keeps its rows there, and account erasure clears what is in
-- an organization's teams before it deletes them
-- (backend/data/account_erasure).
--
-- Added NOT VALID here and validated in 20261222120300_tenancy_keys_validate:
-- the swap takes an ACCESS EXCLUSIVE lock on "AgentGraphExecution" and on
-- "Team" (the old key's triggers live on both), held only until this commit, so
-- each table's swap is in a file of its own and reads nothing.

-- Each try waits at most half a second for a lock, well under Postgres's 1 s
-- deadlock check, so that when the file and a write of the app's wait on each
-- other, the file gives way and the write goes on. A lock not granted in time
-- rolls the try back, which frees what it locked, and the file tries again half
-- a second later. After 40 tries, about 40 s, it stops with nothing changed:
-- end the transaction that holds the table, mark this migration rolled back
-- (prisma migrate resolve --rolled-back) and deploy again.
DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN
SET LOCAL lock_timeout = '500ms';

-- From 20260827180000_assert_tenant_integrity, lines 176-207.

ALTER TABLE "AgentGraphExecution"
  DROP CONSTRAINT IF EXISTS "AgentGraphExecution_teamId_fkey",
  ADD CONSTRAINT "AgentGraphExecution_teamId_fkey"
    FOREIGN KEY ("teamId") REFERENCES "Team"("id") ON DELETE RESTRICT ON UPDATE CASCADE NOT VALID;

RETURN;
EXCEPTION WHEN lock_not_available OR deadlock_detected THEN
  IF attempt = 40 THEN RAISE; END IF;
END;
PERFORM pg_sleep(0.5);
END LOOP; END $retry$;
