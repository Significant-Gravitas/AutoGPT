-- A team's expert has routines. responsibleUserId says which of the team's
-- managers switched one on: it runs on their usage in the organization. timezone
-- is the one its times are in, that of whoever set them. Both are null for every
-- row there is, and responsibleUserId again once that person's account is erased.
--
-- The columns are null and the key finds nothing to check, so this only changes the
-- catalog. It takes an ACCESS EXCLUSIVE lock on "ExpertRoutine" and a SHARE ROW
-- EXCLUSIVE lock on "User" until this commits.
--
-- Each try waits at most half a second for a lock, well under Postgres's 1 s
-- deadlock check. A lock not granted in time rolls the try back, and the file
-- tries again half a second later. After 40 tries it stops with nothing changed:
-- end the transaction that holds the table, mark this migration rolled back
-- (prisma migrate resolve --rolled-back) and deploy again.
DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN
SET LOCAL lock_timeout = '500ms';

-- AlterTable
ALTER TABLE "ExpertRoutine"
    ADD COLUMN "timezone" TEXT,
    ADD COLUMN "responsibleUserId" TEXT;

-- CreateIndex
CREATE INDEX "ExpertRoutine_responsibleUserId_idx" ON "ExpertRoutine"("responsibleUserId");

-- AddForeignKey
ALTER TABLE "ExpertRoutine"
    ADD CONSTRAINT "ExpertRoutine_responsibleUserId_fkey" FOREIGN KEY ("responsibleUserId")
    REFERENCES "User"("id") ON DELETE SET NULL ON UPDATE CASCADE;

RETURN;
EXCEPTION WHEN lock_not_available OR deadlock_detected THEN
  IF attempt = 40 THEN RAISE; END IF;
END;
PERFORM pg_sleep(0.5);
END LOOP; END $retry$;
