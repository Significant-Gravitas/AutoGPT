-- A team organization an admin has switched on; see
-- backend/data/organization_access.py.
CREATE TABLE "OrganizationAccess" (
    "organizationId" TEXT NOT NULL,
    "grantedByUserId" TEXT NOT NULL,
    "viaUserId" TEXT,
    "note" TEXT,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT "OrganizationAccess_pkey" PRIMARY KEY ("organizationId")
);

ALTER TABLE "OrganizationAccess" ADD CONSTRAINT "OrganizationAccess_organizationId_fkey"
    FOREIGN KEY ("organizationId") REFERENCES "Organization"("id")
    ON DELETE CASCADE ON UPDATE CASCADE;

-- Every team organization that is on today stays on: those whose active
-- owner holds a grant. Archived ones are included, so unarchiving restores them.
INSERT INTO "OrganizationAccess" ("organizationId", "grantedByUserId", "viaUserId", "note", "createdAt")
SELECT o."id", g."grantedByUserId", g."userId", g."note", g."createdAt"
FROM "Organization" o
JOIN "OrgMember" m ON m."orgId" = o."id" AND m."isOwner" = true AND m."status" = 'ACTIVE'
JOIN "OrgAccessGrant" g ON g."userId" = m."userId"
WHERE o."isPersonal" = false AND o."deletedAt" IS NULL
ON CONFLICT ("organizationId") DO NOTHING;
