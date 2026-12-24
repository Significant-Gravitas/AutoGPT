-- CreateIndex
-- Which experts have a library entry: asked when a team's entry is hidden,
-- archived or made a favorite, and by the foreign key when one is deleted.
-- CONCURRENTLY and alone in its file, as 20261223130200 explains, which also
-- says how to recover from an interrupted build.
CREATE INDEX CONCURRENTLY IF NOT EXISTS "ExpertWorkflow_libraryAgentId_idx" ON "ExpertWorkflow"("libraryAgentId");
