-- A key of the base's (20261219120000_base_keys_and_views), built
-- CONCURRENTLY, so reads and writes go on during the build, which is why this
-- is the only statement in the file: Prisma sends a migration's statements
-- together, and a second one would put both in a transaction.
--
-- An interrupted build leaves an INVALID index of this name, which IF NOT
-- EXISTS then skips. To recover: DROP INDEX CONCURRENTLY "OrgInvitation_one_pending_per_email", mark this
-- migration rolled back (prisma migrate resolve --rolled-back 20261219120002_org_invitation_one_pending_key) and
-- deploy again.
--
-- From 20260826120000_org_single_owner, lines 1-61.
CREATE UNIQUE INDEX CONCURRENTLY IF NOT EXISTS "OrgInvitation_one_pending_per_email"
ON "OrgInvitation" ("orgId", LOWER(email))
WHERE "acceptedAt" IS NULL AND "revokedAt" IS NULL;
