-- CreateIndex
-- The workflow versions a person saved. Nothing queries it yet.
-- CONCURRENTLY and alone in its file, as 20261218120300 explains, which also
-- says how to recover from an interrupted build.
CREATE INDEX CONCURRENTLY IF NOT EXISTS "AgentGraph_createdByUserId_idx" ON "AgentGraph"("createdByUserId");
