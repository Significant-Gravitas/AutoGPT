-- A key of the base's (20261219120000_base_keys_and_views), built
-- CONCURRENTLY, so reads and writes go on during the build, which is why this
-- is the only statement in the file: Prisma sends a migration's statements
-- together, and a second one would put both in a transaction.
--
-- An interrupted build leaves an INVALID index of this name, which IF NOT
-- EXISTS then skips. To recover: DROP INDEX CONCURRENTLY "Expert_ownerUserId_organizationId_sourceTemplateId_key", mark this
-- migration rolled back (prisma migrate resolve --rolled-back 20261219120008_expert_org_template_key) and
-- deploy again.
--
-- From 20261016173000_private_experts_skills_org, lines 3 and 5-6.
-- Each organization may hire its own copy of the same template.
CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS "Expert_ownerUserId_organizationId_sourceTemplateId_key"
ON "Expert" ("ownerUserId", "organizationId", "sourceTemplateId");
