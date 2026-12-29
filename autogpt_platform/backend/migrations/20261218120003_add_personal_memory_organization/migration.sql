-- The personal organization a person's private memory belongs to, recorded
-- once so it never follows the organization they happen to be working in.
-- Nothing reads or writes this table yet. It only creates things, as
-- 20261218120000 explains; its foreign keys come in 20261218120100 and
-- 20261218120101. "organizationId" is indexed so that deleting an
-- organization, or changing its id, checks this table without scanning it.

-- CreateTable
CREATE TABLE "PersonalMemoryOrganization" (
    "userId" TEXT NOT NULL,
    "organizationId" TEXT NOT NULL,

    CONSTRAINT "PersonalMemoryOrganization_pkey" PRIMARY KEY ("userId")
);

-- CreateIndex
CREATE INDEX "PersonalMemoryOrganization_organizationId_idx" ON "PersonalMemoryOrganization"("organizationId");
