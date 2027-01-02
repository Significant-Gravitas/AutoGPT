-- CreateIndex
-- CONCURRENTLY and alone in its file, as 20261211120000 explains, which also
-- says how to recover from an interrupted build.
CREATE INDEX CONCURRENTLY IF NOT EXISTS "ChatSession_expertId_updatedAt_idx" ON "ChatSession"("expertId", "updatedAt");
