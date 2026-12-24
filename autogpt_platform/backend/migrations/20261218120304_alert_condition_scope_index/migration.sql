-- CreateIndex
-- A person's alerts in one organization and team. Nothing queries it yet.
-- CONCURRENTLY and alone in its file, as 20261218120300 explains, which also
-- says how to recover from an interrupted build.
CREATE INDEX CONCURRENTLY IF NOT EXISTS "AlertCondition_userId_organizationId_teamId_status_idx" ON "AlertCondition"("userId", "organizationId", "teamId", "status");
