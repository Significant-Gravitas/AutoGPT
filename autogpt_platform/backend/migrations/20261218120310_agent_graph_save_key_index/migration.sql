-- CreateIndex
-- One version per save of a workflow: two sends of one save insert it once,
-- and the second is refused here and finds the first. Nothing writes a save
-- key yet. NULLs are distinct, so the versions saved without one, which are
-- all of them until then, are never refused.
-- CONCURRENTLY and alone in its file, as 20261218120300 explains, which also
-- says how to recover from an interrupted build.
CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS "AgentGraph_id_saveKey_key" ON "AgentGraph"("id", "saveKey");
