-- CreateIndex
-- A person's routines in one organization. Nothing queries it yet.
-- CONCURRENTLY and alone in its file, as 20261218120300 explains, which also
-- says how to recover from an interrupted build.
CREATE INDEX CONCURRENTLY IF NOT EXISTS "ExpertRoutine_userId_organizationId_idx" ON "ExpertRoutine"("userId", "organizationId");
