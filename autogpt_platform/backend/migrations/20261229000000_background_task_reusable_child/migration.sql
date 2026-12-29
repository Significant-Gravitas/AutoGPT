-- A resumed teammate thread can run more than one background task over time.
-- Completed records stay for follow-up delivery; only one in-flight task may
-- own a child session at once.
--
-- Each try waits at most half a second for the lock, well under Postgres's 1 s
-- deadlock check. A lock not granted in time rolls the try back, and the file
-- tries again half a second later. After 40 tries it stops with nothing changed:
-- end the transaction that holds the table, mark this migration rolled back
-- (prisma migrate resolve --rolled-back) and deploy again.
DO $retry$ BEGIN FOR attempt IN 1..40 LOOP BEGIN
SET LOCAL lock_timeout = '500ms';

ALTER TABLE "ChatBackgroundTask" DROP CONSTRAINT IF EXISTS "ChatBackgroundTask_childSessionId_key";
DROP INDEX IF EXISTS "ChatBackgroundTask_childSessionId_key";
CREATE INDEX "ChatBackgroundTask_childSessionId_idx" ON "ChatBackgroundTask"("childSessionId");
CREATE UNIQUE INDEX "ChatBackgroundTask_childSessionId_inflight_key"
ON "ChatBackgroundTask"("childSessionId") WHERE outcome IS NULL;

RETURN;
EXCEPTION WHEN lock_not_available OR deadlock_detected THEN
  IF attempt = 40 THEN RAISE; END IF;
END;
PERFORM pg_sleep(0.5);
END LOOP; END $retry$;
