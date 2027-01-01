-- A library entry's scope key becomes required.
-- sync_library_agent_scope (20261219120000_base_keys_and_views) sets it on
-- every write, and 20261222120000_fill_rows_the_rollout_left filled any entry
-- still without one; the fill is here again, in this transaction, so no entry
-- written in between is left.
--
-- In a file of its own: SET NOT NULL reads the whole table under an
-- ACCESS EXCLUSIVE lock, held until the commit, so nothing else here holds
-- it longer (about 13,000 rows on production).

-- Each try waits at most half a second for a lock, well under Postgres's 1 s
-- deadlock check, so that when the file and a write of the app's wait on each
-- other, the file gives way and the write goes on. A lock not granted in time
-- rolls the try back, which frees what it locked, and the file tries again half
-- a second later. After 40 tries, about 40 s, it stops with nothing changed:
-- end the transaction that holds the table, mark this migration rolled back
-- (prisma migrate resolve --rolled-back) and deploy again.
DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN
SET LOCAL lock_timeout = '500ms';

UPDATE "LibraryAgent"
SET "scopeKey" = COALESCE("organizationId", '__personal__')
    || ':' || COALESCE("teamId", '__org__')
WHERE "scopeKey" IS NULL;

-- From 20260826120000_org_single_owner, lines 71 and 73.

ALTER TABLE "LibraryAgent"
ALTER COLUMN "scopeKey" SET NOT NULL;

RETURN;
EXCEPTION WHEN lock_not_available OR deadlock_detected THEN
  IF attempt = 40 THEN RAISE; END IF;
END;
PERFORM pg_sleep(0.5);
END LOOP; END $retry$;
