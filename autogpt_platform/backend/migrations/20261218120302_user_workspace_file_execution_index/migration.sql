-- CreateIndex
-- A run's workspace files. Nothing queries it yet.
-- CONCURRENTLY and alone in its file, as 20261218120300 explains, which also
-- says how to recover from an interrupted build.
CREATE INDEX CONCURRENTLY IF NOT EXISTS "UserWorkspaceFile_executionId_idx" ON "UserWorkspaceFile"("executionId");
