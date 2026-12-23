-- "Set up a customer": what an admin sold to a buyer's email address, waiting
-- until it can be put on the buyer's team organization
-- (backend/data/org_customer_setup.py). A row exists only while it waits:
-- applying or canceling a setup deletes it.
--
-- The table is new and starts empty, has no foreign keys, and servers from
-- before it never read it, so this locks nothing anyone uses.

-- Fail rather than queue every query on a table behind a long transaction.
SET LOCAL lock_timeout = '5s';

-- CreateTable
CREATE TABLE "OrgCustomerSetup" (
    "id" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL,
    "email" TEXT NOT NULL,
    "planTier" TEXT NOT NULL,
    "seats" INTEGER NOT NULL,
    "endsAt" TIMESTAMP(3),
    "note" TEXT,
    "credits" INTEGER,
    "creditReference" TEXT,
    "organizationId" TEXT,
    "organizationName" TEXT,
    "setByUserId" TEXT NOT NULL,
    "claimedByUserId" TEXT,
    "gaveAccess" BOOLEAN NOT NULL DEFAULT false,
    "accessRevoked" BOOLEAN NOT NULL DEFAULT false,

    CONSTRAINT "OrgCustomerSetup_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "OrgCustomerSetup_email_key" ON "OrgCustomerSetup"("email");

-- CreateIndex
CREATE INDEX "OrgCustomerSetup_claimedByUserId_idx" ON "OrgCustomerSetup"("claimedByUserId");
