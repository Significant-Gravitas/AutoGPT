-- The grant's foreign key to the workflow version it shares. "AgentGraph" is
-- the one table in use this migration locks, for as long and in the way
-- 20261218120100 explains.
SET LOCAL lock_timeout = '2s';

-- AddForeignKey
ALTER TABLE "AgentGraphGrant" ADD CONSTRAINT "AgentGraphGrant_agentGraphId_agentGraphVersion_fkey" FOREIGN KEY ("agentGraphId", "agentGraphVersion") REFERENCES "AgentGraph"("id", "version") ON DELETE RESTRICT ON UPDATE CASCADE;
