-- Not for dev. The tenancy guard on AgentGraphExecution and ChatSession, which
-- the branch has had since 20260826120000. The landing carries guard triggers
-- on low-write tables only, so these two stay on the branch.
-- From 20260826120000_org_single_owner, lines 396-426, for these two tables.

DROP TRIGGER IF EXISTS enforce_live_tenant_owner ON "ChatSession";
CREATE TRIGGER enforce_live_tenant_owner
BEFORE INSERT OR UPDATE OF "userId", "organizationId", "teamId"
ON "ChatSession" FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner();

DROP TRIGGER IF EXISTS enforce_live_tenant_owner ON "AgentGraphExecution";
CREATE TRIGGER enforce_live_tenant_owner
BEFORE INSERT OR UPDATE OF "userId", "organizationId", "teamId", "executionStatus"
ON "AgentGraphExecution" FOR EACH ROW EXECUTE FUNCTION enforce_live_tenant_resource_owner();
