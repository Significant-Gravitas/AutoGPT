-- A key of the base's (20261219120000_base_keys_and_views), built
-- CONCURRENTLY, so reads and writes go on during the build, which is why this
-- is the only statement in the file: Prisma sends a migration's statements
-- together, and a second one would put both in a transaction.
--
-- An interrupted build leaves an INVALID index of this name, which IF NOT
-- EXISTS then skips. To recover: DROP INDEX CONCURRENTLY "LibraryAgent_shared_agentGraphId_agentGraphVersion_scopeKey_key", mark this
-- migration rolled back (prisma migrate resolve --rolled-back 20261219120011_library_agent_shared_scope_key) and
-- deploy again.
--
-- From 20261207120000_team_owned_workflows, lines 24-38, and
-- 20261207120001_validate_team_owned_workflows line 5.
-- A team's or organization's library entry is one per workflow version and
-- place; a person's entries are already unique per person
-- (LibraryAgent_userId_agentGraphId_agentGraphVersion_scopeKey_key), which
-- counts no two null userIds as equal.
-- AddForeignKey
-- NOT VALID keeps the ACCESS EXCLUSIVE window on AgentGraph to a catalog
-- update; 20261207120001 validates it in its own transaction. Every existing
-- row has a null createdByUserId.
CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS "LibraryAgent_shared_agentGraphId_agentGraphVersion_scopeKey_key"
    ON "LibraryAgent"("agentGraphId", "agentGraphVersion", "scopeKey")
    WHERE "userId" IS NULL;
