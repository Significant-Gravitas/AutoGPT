-- Pages and collections belong to the organization and team they were made in.
-- A row made before this takes its owner's personal organization and that
-- organization's default team, as backend/data/org_migration.py tags the older
-- tables; without a default team it is an org-home row. A row whose owner has
-- no personal organization yet stops the migration rather than guess one.

-- AlterTable
ALTER TABLE "Page" ADD COLUMN "organizationId" TEXT, ADD COLUMN "teamId" TEXT;
ALTER TABLE "Collection" ADD COLUMN "organizationId" TEXT, ADD COLUMN "teamId" TEXT;

UPDATE "Page" t
SET "organizationId" = o."id", "teamId" = w."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
LEFT JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault"
WHERE t."userId" = om."userId" AND om."isOwner" AND t."organizationId" IS NULL;
UPDATE "Collection" t
SET "organizationId" = o."id", "teamId" = w."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
LEFT JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault"
WHERE t."userId" = om."userId" AND om."isOwner" AND t."organizationId" IS NULL;

DO $$
DECLARE
    remaining text;
BEGIN
    SELECT string_agg(format('%s: %s', tbl, n), ', ') INTO remaining
    FROM (
        SELECT 'Page', count(*) FROM "Page" WHERE "organizationId" IS NULL
        UNION ALL SELECT 'Collection', count(*) FROM "Collection" WHERE "organizationId" IS NULL
    ) AS untagged(tbl, n)
    WHERE n > 0;
    IF remaining IS NOT NULL THEN
        RAISE EXCEPTION 'Rows without an organization remain (%). Their owners have no personal organization yet. Mark this migration rolled back (prisma migrate resolve --rolled-back 20261214140000_add_page_collection_organization), start the previous release once so its startup creates them, then deploy this one again.', remaining;
    END IF;
END $$;

ALTER TABLE "Page" ALTER COLUMN "organizationId" SET NOT NULL;
ALTER TABLE "Collection" ALTER COLUMN "organizationId" SET NOT NULL;

-- DropIndex
DROP INDEX "Collection_userId_nameKey_key";

-- CreateIndex
CREATE UNIQUE INDEX "Collection_organizationId_userId_nameKey_key" ON "Collection"("organizationId", "userId", "nameKey");
CREATE INDEX "Collection_userId_idx" ON "Collection"("userId");
CREATE INDEX "Collection_teamId_idx" ON "Collection"("teamId");
CREATE INDEX "Page_organizationId_userId_idx" ON "Page"("organizationId", "userId");
CREATE INDEX "Page_teamId_idx" ON "Page"("teamId");

-- AddForeignKey
ALTER TABLE "Page" ADD CONSTRAINT "Page_teamId_fkey" FOREIGN KEY ("teamId") REFERENCES "Team"("id") ON DELETE SET NULL ON UPDATE CASCADE;
ALTER TABLE "Collection" ADD CONSTRAINT "Collection_teamId_fkey" FOREIGN KEY ("teamId") REFERENCES "Team"("id") ON DELETE SET NULL ON UPDATE CASCADE;
