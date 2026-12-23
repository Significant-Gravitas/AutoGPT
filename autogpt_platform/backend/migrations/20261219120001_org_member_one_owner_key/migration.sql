-- A key of the base's (20261219120000_base_keys_and_views), built
-- CONCURRENTLY, so reads and writes go on during the build, which is why this
-- is the only statement in the file: Prisma sends a migration's statements
-- together, and a second one would put both in a transaction.
--
-- An interrupted build leaves an INVALID index of this name, which IF NOT
-- EXISTS then skips. To recover: DROP INDEX CONCURRENTLY "OrgMember_one_owner_per_org", mark this
-- migration rolled back (prisma migrate resolve --rolled-back 20261219120001_org_member_one_owner_key) and
-- deploy again.
--
-- From 20260826120000_org_single_owner, lines 1-61.
CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS "OrgMember_one_owner_per_org"
ON "OrgMember" ("orgId")
WHERE "isOwner" = true;
