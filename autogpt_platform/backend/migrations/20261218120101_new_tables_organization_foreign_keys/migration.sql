-- The new tables' foreign keys to "Organization", the one table in use that
-- this migration locks, for as long and in the way 20261218120100 explains.
SET LOCAL lock_timeout = '2s';

-- AddForeignKey
ALTER TABLE "AgentGraphGrant" ADD CONSTRAINT "AgentGraphGrant_organizationId_fkey" FOREIGN KEY ("organizationId") REFERENCES "Organization"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "PersonalMemoryOrganization" ADD CONSTRAINT "PersonalMemoryOrganization_organizationId_fkey" FOREIGN KEY ("organizationId") REFERENCES "Organization"("id") ON DELETE RESTRICT ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "MemoryScopeRegistry" ADD CONSTRAINT "MemoryScopeRegistry_organizationId_fkey" FOREIGN KEY ("organizationId") REFERENCES "Organization"("id") ON DELETE CASCADE ON UPDATE CASCADE;
