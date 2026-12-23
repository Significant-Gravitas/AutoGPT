-- CreateIndex
-- A member's own charges within an organization. Nothing queries it yet.
-- CONCURRENTLY and alone in its file, as 20261218120300 explains, which also
-- says how to recover from an interrupted build.
CREATE INDEX CONCURRENTLY IF NOT EXISTS "OrgCreditTransaction_orgId_initiatedByUserId_createdAt_idx" ON "OrgCreditTransaction"("orgId", "initiatedByUserId", "createdAt");
