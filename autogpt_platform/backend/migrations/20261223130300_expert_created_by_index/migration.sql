-- CreateIndex
-- The team experts a person hired: erasing their account clears the column.
-- CONCURRENTLY and alone in its file, as 20261223130200 explains, which also
-- says how to recover from an interrupted build.
CREATE INDEX CONCURRENTLY IF NOT EXISTS "Expert_createdByUserId_idx" ON "Expert"("createdByUserId");
