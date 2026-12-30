-- Every memory scope (a person's, or one hired expert's) and the group its
-- memory is stored under, so scheduled memory work can find each one.
-- Nothing reads or writes this table yet. It only creates things, as
-- 20261218120000 explains; its foreign keys come in 20261218120100 and
-- 20261218120101. "organizationId" is indexed so that deleting an
-- organization, or changing its id, checks this table without scanning it.

-- CreateTable
CREATE TABLE "MemoryScopeRegistry" (
    "scopeKey" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "organizationId" TEXT,
    "expertId" TEXT,
    "groupId" TEXT NOT NULL,

    CONSTRAINT "MemoryScopeRegistry_pkey" PRIMARY KEY ("scopeKey")
);

-- CreateIndex
CREATE INDEX "MemoryScopeRegistry_userId_idx" ON "MemoryScopeRegistry"("userId");

-- CreateIndex
CREATE INDEX "MemoryScopeRegistry_organizationId_idx" ON "MemoryScopeRegistry"("organizationId");
