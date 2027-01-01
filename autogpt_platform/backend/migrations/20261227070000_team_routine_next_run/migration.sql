-- When a routine of a team's expert runs next. Null for every row there is: a
-- person's own routine has jobs in the scheduler instead, and one of a team's
-- expert that is on already gets its next time from the first check that finds it.
--
-- This only changes the catalog and builds an index on a small table. It takes an
-- ACCESS EXCLUSIVE lock on "ExpertRoutine" until it commits.
--
-- Each try waits at most half a second for a lock, well under Postgres's 1 s
-- deadlock check. A lock not granted in time rolls the try back, and the file
-- tries again half a second later. After 40 tries it stops with nothing changed:
-- end the transaction that holds the table, mark this migration rolled back
-- (prisma migrate resolve --rolled-back) and deploy again.
DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN
SET LOCAL lock_timeout = '500ms';

-- AlterTable
ALTER TABLE "ExpertRoutine" ADD COLUMN "nextRunAt" TIMESTAMP(3);

-- CreateIndex
CREATE INDEX "ExpertRoutine_nextRunAt_idx" ON "ExpertRoutine"("nextRunAt");

RETURN;
EXCEPTION WHEN lock_not_available OR deadlock_detected THEN
  IF attempt = 40 THEN RAISE; END IF;
END;
PERFORM pg_sleep(0.5);
END LOOP; END $retry$;
