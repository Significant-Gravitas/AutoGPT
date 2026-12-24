-- Who may use organizations: an admin's grant to one account
-- (backend/data/org_access.py), and a team organization switched on for the
-- people in it (backend/data/organization_access.py). Both tables are new and
-- start empty; nothing reads them until the organization gate does.
--
-- The access check also finds the invitations sent to an account, by its id
-- or by its email without regard to case, so OrgInvitation gets an index for
-- each. The second is on an expression, which schema.prisma can't declare.
-- OrgInvitation is written only by organization invitations, so the brief
-- lock CREATE INDEX takes reaches nobody else.

-- CreateTable
CREATE TABLE "OrgAccessGrant" (
    "userId" TEXT NOT NULL,
    "grantedByUserId" TEXT NOT NULL,
    "note" TEXT,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "OrgAccessGrant_pkey" PRIMARY KEY ("userId")
);

-- CreateTable
CREATE TABLE "OrganizationAccess" (
    "organizationId" TEXT NOT NULL,
    "grantedByUserId" TEXT NOT NULL,
    "viaUserId" TEXT,
    "note" TEXT,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "OrganizationAccess_pkey" PRIMARY KEY ("organizationId")
);

-- AddForeignKey
ALTER TABLE "OrgAccessGrant" ADD CONSTRAINT "OrgAccessGrant_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "OrganizationAccess" ADD CONSTRAINT "OrganizationAccess_organizationId_fkey" FOREIGN KEY ("organizationId") REFERENCES "Organization"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- CreateIndex
CREATE INDEX "OrgInvitation_targetUserId_idx" ON "OrgInvitation"("targetUserId");

-- CreateIndex
CREATE INDEX "OrgInvitation_email_lower_idx" ON "OrgInvitation"(lower("email"));
