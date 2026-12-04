-- The schema has indexed these organization (and one team) columns since
-- organizations came in, but no migration created the indexes.
CREATE INDEX IF NOT EXISTS "APIKey_organizationId_idx" ON "APIKey"("organizationId");
CREATE INDEX IF NOT EXISTS "AgentGraph_organizationId_idx" ON "AgentGraph"("organizationId");
CREATE INDEX IF NOT EXISTS "AgentGraphExecution_organizationId_idx" ON "AgentGraphExecution"("organizationId");
CREATE INDEX IF NOT EXISTS "AgentPreset_organizationId_idx" ON "AgentPreset"("organizationId");
CREATE INDEX IF NOT EXISTS "BuilderSearchHistory_organizationId_idx" ON "BuilderSearchHistory"("organizationId");
CREATE INDEX IF NOT EXISTS "ChatSession_organizationId_idx" ON "ChatSession"("organizationId");
CREATE INDEX IF NOT EXISTS "IntegrationWebhook_organizationId_idx" ON "IntegrationWebhook"("organizationId");
CREATE INDEX IF NOT EXISTS "LibraryAgent_organizationId_idx" ON "LibraryAgent"("organizationId");
CREATE INDEX IF NOT EXISTS "LibraryFolder_organizationId_idx" ON "LibraryFolder"("organizationId");
CREATE INDEX IF NOT EXISTS "OAuthApplication_organizationId_idx" ON "OAuthApplication"("organizationId");
CREATE INDEX IF NOT EXISTS "OrgCreditTransaction_teamId_idx" ON "OrgCreditTransaction"("teamId");
CREATE INDEX IF NOT EXISTS "PendingHumanReview_organizationId_idx" ON "PendingHumanReview"("organizationId");
CREATE INDEX IF NOT EXISTS "StoreListingVersion_organizationId_idx" ON "StoreListingVersion"("organizationId");
CREATE INDEX IF NOT EXISTS "UserNotificationBatch_organizationId_idx" ON "UserNotificationBatch"("organizationId");

-- Postgres cut these names at 63 characters; give them the names the schema
-- expects.
ALTER INDEX IF EXISTS "UserWorkspaceFile_workspaceId_organizationId_teamId_isDeleted_i" RENAME TO "UserWorkspaceFile_workspaceId_organizationId_teamId_isDelet_idx";
ALTER INDEX IF EXISTS "UserWorkspaceFolder_workspaceId_organizationId_teamId_isDeleted" RENAME TO "UserWorkspaceFolder_workspaceId_organizationId_teamId_isDel_idx";
