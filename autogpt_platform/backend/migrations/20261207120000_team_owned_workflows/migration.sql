-- A team, or its organization, can own a workflow and its library entry
-- (OwnerType). A row it owns has no userId, so it never goes with a person's
-- account; AgentGraph.createdByUserId keeps who saved each version. Every
-- existing row stays person-owned.

-- CreateEnum
CREATE TYPE "OwnerType" AS ENUM ('USER', 'TEAM', 'ORG');

-- AlterTable
ALTER TABLE "AgentGraph"
    ADD COLUMN "ownerType" "OwnerType" NOT NULL DEFAULT 'USER',
    ADD COLUMN "createdByUserId" TEXT,
    ALTER COLUMN "userId" DROP NOT NULL;

ALTER TABLE "LibraryAgent"
    ADD COLUMN "ownerType" "OwnerType" NOT NULL DEFAULT 'USER',
    ALTER COLUMN "userId" DROP NOT NULL;

-- CreateIndex
-- Deleting an account clears its createdByUserId references; this keeps that
-- from scanning every workflow version.
CREATE INDEX "AgentGraph_createdByUserId_idx" ON "AgentGraph"("createdByUserId");

-- A team's or organization's library entry is one per workflow version and
-- place; a person's entries are already unique per person
-- (LibraryAgent_userId_agentGraphId_agentGraphVersion_scopeKey_key), which
-- counts no two null userIds as equal.
CREATE UNIQUE INDEX "LibraryAgent_shared_agentGraphId_agentGraphVersion_scopeKey_key"
    ON "LibraryAgent"("agentGraphId", "agentGraphVersion", "scopeKey")
    WHERE "userId" IS NULL;

-- AddForeignKey
-- NOT VALID keeps the ACCESS EXCLUSIVE window on AgentGraph to a catalog
-- update; 20261207120001 validates it in its own transaction. Every existing
-- row has a null createdByUserId.
ALTER TABLE "AgentGraph"
    ADD CONSTRAINT "AgentGraph_createdByUserId_fkey" FOREIGN KEY ("createdByUserId")
    REFERENCES "User"("id") ON DELETE SET NULL ON UPDATE CASCADE NOT VALID;

-- Owner and placement agree: a person's row names its person; a team's row
-- lives in that team and names no person; the organization's lives in the
-- org's home. Validated in 20261207120001, like the key above.
ALTER TABLE "AgentGraph"
    ADD CONSTRAINT "AgentGraph_owner_matches_placement" CHECK (
        ("ownerType" = 'USER' AND "userId" IS NOT NULL)
        OR ("ownerType" = 'TEAM' AND "userId" IS NULL
            AND "organizationId" IS NOT NULL AND "teamId" IS NOT NULL)
        OR ("ownerType" = 'ORG' AND "userId" IS NULL
            AND "organizationId" IS NOT NULL AND "teamId" IS NULL)
    ) NOT VALID;

ALTER TABLE "LibraryAgent"
    ADD CONSTRAINT "LibraryAgent_owner_matches_placement" CHECK (
        ("ownerType" = 'USER' AND "userId" IS NOT NULL)
        OR ("ownerType" = 'TEAM' AND "userId" IS NULL
            AND "organizationId" IS NOT NULL AND "teamId" IS NOT NULL)
        OR ("ownerType" = 'ORG' AND "userId" IS NULL
            AND "organizationId" IS NOT NULL AND "teamId" IS NULL)
    ) NOT VALID;

-- Folders are a person's. A team's entry in one would block the folder's
-- delete with its person's account (LibraryAgent_folderId_fkey is RESTRICT).
ALTER TABLE "LibraryAgent"
    ADD CONSTRAINT "LibraryAgent_shared_entry_has_no_folder" CHECK (
        "ownerType" = 'USER' OR "folderId" IS NULL
    ) NOT VALID;
