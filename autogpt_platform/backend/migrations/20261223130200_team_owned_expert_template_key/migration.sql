-- A team hires each roster template once. Only for the experts a team owns: a
-- person's hires sit in a team too (the organization's General), where each
-- member may have their own copy.
--
-- Built CONCURRENTLY, so reads and writes go on during the build, which is why
-- this is the only statement in the file: Prisma sends a migration's statements
-- together, and a second one would put both in a transaction.
--
-- An interrupted build leaves an INVALID index of this name, which IF NOT
-- EXISTS then skips. To recover: DROP INDEX CONCURRENTLY
-- "Expert_teamId_sourceTemplateId_team_owned_key", mark this migration rolled
-- back (prisma migrate resolve --rolled-back
-- 20261223130200_team_owned_expert_template_key) and deploy again.
CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS "Expert_teamId_sourceTemplateId_team_owned_key"
    ON "Expert"("teamId", "sourceTemplateId")
    WHERE "ownerType" = 'TEAM';
