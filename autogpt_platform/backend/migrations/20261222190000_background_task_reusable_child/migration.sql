-- A resumed teammate thread can run more than one background task over time.
-- Completed records stay for follow-up delivery; only one in-flight task may
-- own a child session at once.
SET LOCAL lock_timeout = '5s';

ALTER TABLE "ChatBackgroundTask" DROP CONSTRAINT IF EXISTS "ChatBackgroundTask_childSessionId_key";
DROP INDEX IF EXISTS "ChatBackgroundTask_childSessionId_key";
CREATE INDEX "ChatBackgroundTask_childSessionId_idx" ON "ChatBackgroundTask"("childSessionId");
CREATE UNIQUE INDEX "ChatBackgroundTask_childSessionId_inflight_key"
ON "ChatBackgroundTask"("childSessionId") WHERE outcome IS NULL;
