-- Not for dev. The 14 organization indexes that #16963 builds CONCURRENTLY
-- (20261211120000 to 20261211120013). The branch has had them since
-- 20261204120000; this keeps them until #16963 reaches dev and this branch.
-- Delete this file then.
-- From 20261204120000_add_org_scope_indexes, lines 1-16.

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
