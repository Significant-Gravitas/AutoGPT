-- CreateIndex
-- A workspace's live folders in one organization and team. Nothing queries
-- it yet.
-- CONCURRENTLY and alone in its file, as 20261218120300 explains, which also
-- says how to recover from an interrupted build.
CREATE INDEX CONCURRENTLY IF NOT EXISTS "UserWorkspaceFolder_workspaceId_organizationId_teamId_isDel_idx" ON "UserWorkspaceFolder"("workspaceId", "organizationId", "teamId", "isDeleted");
