-- Every row of these tables now belongs to an organization: step 1 of 2.
-- The app's startup bootstrap (backend/data/org_migration.py) gives untagged
-- rows their owner's personal organization and its default team; this tags
-- any it has not reached yet the same way, refuses to go on if a row's owner
-- has no personal organization or two listings in one organization share a
-- slug, and adds each NOT NULL as a NOT VALID check.
-- 20261211120200 validates the checks and sets the columns NOT NULL in its own
-- transaction, so the scan of existing rows holds no lock that blocks writes.
-- teamId stays nullable: NULL is an org-home row, and deleting a team sets it.

-- Fail rather than queue every query on a table behind a long transaction.
-- Mark it rolled back and deploy again. The checks below wait less.
SET LOCAL lock_timeout = '10s';

-- Tag rows the startup bootstrap has not reached with the owner's personal org
-- and its default team; without a default team the row is an org-home row,
-- as the bootstrap leaves it.
UPDATE "AgentGraph" t
SET "organizationId" = o."id", "teamId" = w."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
LEFT JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault"
WHERE t."userId" = om."userId" AND om."isOwner" AND t."organizationId" IS NULL;
UPDATE "AgentGraphExecution" t
SET "organizationId" = o."id", "teamId" = w."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
LEFT JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault"
WHERE t."userId" = om."userId" AND om."isOwner" AND t."organizationId" IS NULL;
UPDATE "ChatSession" t
SET "organizationId" = o."id", "teamId" = w."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
LEFT JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault"
WHERE t."userId" = om."userId" AND om."isOwner" AND t."organizationId" IS NULL;
UPDATE "AgentPreset" t
SET "organizationId" = o."id", "teamId" = w."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
LEFT JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault"
WHERE t."userId" = om."userId" AND om."isOwner" AND t."organizationId" IS NULL;
UPDATE "LibraryAgent" t
SET "organizationId" = o."id", "teamId" = w."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
LEFT JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault"
WHERE t."userId" = om."userId" AND om."isOwner" AND t."organizationId" IS NULL;
UPDATE "LibraryFolder" t
SET "organizationId" = o."id", "teamId" = w."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
LEFT JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault"
WHERE t."userId" = om."userId" AND om."isOwner" AND t."organizationId" IS NULL;
UPDATE "IntegrationWebhook" t
SET "organizationId" = o."id", "teamId" = w."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
LEFT JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault"
WHERE t."userId" = om."userId" AND om."isOwner" AND t."organizationId" IS NULL;
UPDATE "APIKey" t
SET "organizationId" = o."id", "teamId" = w."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
LEFT JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault"
WHERE t."userId" = om."userId" AND om."isOwner" AND t."organizationId" IS NULL;
UPDATE "UserNotificationBatch" t
SET "organizationId" = o."id", "teamId" = w."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
LEFT JOIN "Team" w ON w."orgId" = o."id" AND w."isDefault"
WHERE t."userId" = om."userId" AND om."isOwner" AND t."organizationId" IS NULL;
UPDATE "BuilderSearchHistory" t
SET "organizationId" = o."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
WHERE t."userId" = om."userId" AND om."isOwner" AND t."organizationId" IS NULL;
UPDATE "PendingHumanReview" t
SET "organizationId" = o."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
WHERE t."userId" = om."userId" AND om."isOwner" AND t."organizationId" IS NULL;
UPDATE "StoreListing" sl
SET "owningOrgId" = o."id"
FROM "OrgMember" om
JOIN "Organization" o ON o."id" = om."orgId" AND o."isPersonal" AND o."deletedAt" IS NULL
WHERE sl."owningUserId" = om."userId" AND om."isOwner" AND sl."owningOrgId" IS NULL;
UPDATE "StoreListingVersion" v
SET "organizationId" = sl."owningOrgId"
FROM "StoreListing" sl
WHERE sl."id" = v."storeListingId" AND v."organizationId" IS NULL AND sl."owningOrgId" IS NOT NULL;

-- A row still untagged here belongs to a user with no personal org, which only
-- the app's startup creates: an install upgrading straight from a release
-- before organizations. Stop rather than guess one.
DO $$
DECLARE
    remaining text;
BEGIN
    SELECT string_agg(format('%s: %s', tbl, n), ', ') INTO remaining
    FROM (
        SELECT 'AgentGraph', count(*) FROM "AgentGraph" WHERE "organizationId" IS NULL
        UNION ALL SELECT 'AgentGraphExecution', count(*) FROM "AgentGraphExecution" WHERE "organizationId" IS NULL
        UNION ALL SELECT 'ChatSession', count(*) FROM "ChatSession" WHERE "organizationId" IS NULL
        UNION ALL SELECT 'AgentPreset', count(*) FROM "AgentPreset" WHERE "organizationId" IS NULL
        UNION ALL SELECT 'LibraryAgent', count(*) FROM "LibraryAgent" WHERE "organizationId" IS NULL
        UNION ALL SELECT 'LibraryFolder', count(*) FROM "LibraryFolder" WHERE "organizationId" IS NULL
        UNION ALL SELECT 'IntegrationWebhook', count(*) FROM "IntegrationWebhook" WHERE "organizationId" IS NULL
        UNION ALL SELECT 'APIKey', count(*) FROM "APIKey" WHERE "organizationId" IS NULL
        UNION ALL SELECT 'UserNotificationBatch', count(*) FROM "UserNotificationBatch" WHERE "organizationId" IS NULL
        UNION ALL SELECT 'BuilderSearchHistory', count(*) FROM "BuilderSearchHistory" WHERE "organizationId" IS NULL
        UNION ALL SELECT 'PendingHumanReview', count(*) FROM "PendingHumanReview" WHERE "organizationId" IS NULL
        UNION ALL SELECT 'StoreListingVersion', count(*) FROM "StoreListingVersion" WHERE "organizationId" IS NULL
        UNION ALL SELECT 'StoreListing', count(*) FROM "StoreListing" WHERE "owningOrgId" IS NULL
    ) AS untagged(tbl, n)
    WHERE n > 0;
    IF remaining IS NOT NULL THEN
        RAISE EXCEPTION 'Rows without an organization remain (%). Their owners have no personal organization yet. Mark this migration rolled back (prisma migrate resolve --rolled-back 20261211120100_org_tenancy_required), start the previous release once so its startup creates them, then deploy this one again.', remaining;
    END IF;
END $$;

-- A listing's slug was unique per creator; below it becomes unique within its
-- organization too, so two members of one organization may already share one.
-- Stop and name them rather than rename a listing whose address people use.
DO $$
DECLARE
    shared text;
BEGIN
    SELECT string_agg(
        format('%L in %L (%s)', c.slug, o."name", c."owningOrgId"),
        ', ' ORDER BY c."owningOrgId", c.slug
    )
    INTO shared
    FROM (
        SELECT "owningOrgId", slug FROM "StoreListing"
        GROUP BY "owningOrgId", slug
        HAVING count(*) > 1
    ) AS c
    LEFT JOIN "Organization" o ON o."id" = c."owningOrgId";
    IF shared IS NOT NULL THEN
        RAISE EXCEPTION 'Listings share a slug within an organization (%). Give all but one listing of each a new slug, mark this migration rolled back (prisma migrate resolve --rolled-back 20261211120100_org_tenancy_required), then deploy again.', shared;
    END IF;
END $$;

-- CreateIndex
-- A listing's slug is unique within its organization. The per-user key stays:
-- the marketplace still finds a listing by its creator's username and slug.
-- Built before the checks below lock the busy tables, so they don't wait on it.
CREATE UNIQUE INDEX "StoreListing_owningOrgId_slug_key" ON "StoreListing"("owningOrgId", "slug");

-- AddCheckConstraint
-- NOT VALID: checked for new rows from here on, existing rows in 20261211120200.
-- Each check holds its table's ACCESS EXCLUSIVE lock until the commit, so a
-- table locked early stays blocked while the later locks are waited for: each
-- wait is short, and the busiest tables come last, locked for the least time.
SET LOCAL lock_timeout = '2s';
ALTER TABLE "UserNotificationBatch" ADD CONSTRAINT "UserNotificationBatch_organizationId_not_null" CHECK ("organizationId" IS NOT NULL) NOT VALID;
ALTER TABLE "BuilderSearchHistory" ADD CONSTRAINT "BuilderSearchHistory_organizationId_not_null" CHECK ("organizationId" IS NOT NULL) NOT VALID;
ALTER TABLE "LibraryFolder" ADD CONSTRAINT "LibraryFolder_organizationId_not_null" CHECK ("organizationId" IS NOT NULL) NOT VALID;
ALTER TABLE "IntegrationWebhook" ADD CONSTRAINT "IntegrationWebhook_organizationId_not_null" CHECK ("organizationId" IS NOT NULL) NOT VALID;
ALTER TABLE "AgentPreset" ADD CONSTRAINT "AgentPreset_organizationId_not_null" CHECK ("organizationId" IS NOT NULL) NOT VALID;
ALTER TABLE "StoreListingVersion" ADD CONSTRAINT "StoreListingVersion_organizationId_not_null" CHECK ("organizationId" IS NOT NULL) NOT VALID;
ALTER TABLE "StoreListing" ADD CONSTRAINT "StoreListing_owningOrgId_not_null" CHECK ("owningOrgId" IS NOT NULL) NOT VALID;
ALTER TABLE "APIKey" ADD CONSTRAINT "APIKey_organizationId_not_null" CHECK ("organizationId" IS NOT NULL) NOT VALID;
ALTER TABLE "LibraryAgent" ADD CONSTRAINT "LibraryAgent_organizationId_not_null" CHECK ("organizationId" IS NOT NULL) NOT VALID;
ALTER TABLE "AgentGraph" ADD CONSTRAINT "AgentGraph_organizationId_not_null" CHECK ("organizationId" IS NOT NULL) NOT VALID;
ALTER TABLE "PendingHumanReview" ADD CONSTRAINT "PendingHumanReview_organizationId_not_null" CHECK ("organizationId" IS NOT NULL) NOT VALID;
ALTER TABLE "ChatSession" ADD CONSTRAINT "ChatSession_organizationId_not_null" CHECK ("organizationId" IS NOT NULL) NOT VALID;
ALTER TABLE "AgentGraphExecution" ADD CONSTRAINT "AgentGraphExecution_organizationId_not_null" CHECK ("organizationId" IS NOT NULL) NOT VALID;
