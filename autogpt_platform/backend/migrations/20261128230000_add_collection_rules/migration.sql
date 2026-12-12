-- Rules that run a workflow when a collection row changes (flag collections). Additive.

-- AlterTable
ALTER TABLE "Collection" ADD COLUMN     "activeRules" INTEGER NOT NULL DEFAULT 0;

-- AlterTable
ALTER TABLE "CollectionRowChange" ADD COLUMN     "causeRuleId" TEXT,
ADD COLUMN     "depth" INTEGER NOT NULL DEFAULT 0,
ADD COLUMN     "meta" JSONB,
ADD COLUMN     "ruleCheck" BOOLEAN NOT NULL DEFAULT false,
ADD COLUMN     "runId" TEXT,
ADD COLUMN     "sessionId" TEXT;

-- CreateTable
CREATE TABLE "CollectionRule" (
    "id" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "collectionId" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "name" TEXT NOT NULL,
    "event" TEXT NOT NULL,
    "field" TEXT,
    "value" JSONB,
    "libraryAgentId" TEXT NOT NULL,
    "inputs" JSONB NOT NULL DEFAULT '{}',
    "credentials" JSONB NOT NULL DEFAULT '{}',
    "enabled" BOOLEAN NOT NULL DEFAULT true,
    "pausedReason" TEXT,
    "hourlyCap" INTEGER NOT NULL DEFAULT 60,
    "dailyCap" INTEGER NOT NULL DEFAULT 500,
    "failedStarts" INTEGER NOT NULL DEFAULT 0,

    CONSTRAINT "CollectionRule_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "CollectionRuleFire" (
    "id" TEXT NOT NULL,
    "at" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "ruleId" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "changeId" TEXT NOT NULL,
    "rowId" TEXT NOT NULL,
    "depth" INTEGER NOT NULL,
    "status" TEXT NOT NULL,
    "runId" TEXT,
    "error" TEXT,

    CONSTRAINT "CollectionRuleFire_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE INDEX "CollectionRule_userId_idx" ON "CollectionRule"("userId");

-- CreateIndex
CREATE UNIQUE INDEX "CollectionRule_collectionId_name_key" ON "CollectionRule"("collectionId", "name");

-- CreateIndex
CREATE INDEX "CollectionRuleFire_ruleId_at_idx" ON "CollectionRuleFire"("ruleId", "at");

-- CreateIndex
CREATE INDEX "CollectionRuleFire_userId_at_idx" ON "CollectionRuleFire"("userId", "at");

-- CreateIndex
CREATE UNIQUE INDEX "CollectionRuleFire_changeId_ruleId_key" ON "CollectionRuleFire"("changeId", "ruleId");

-- CreateIndex
CREATE INDEX "CollectionRowChange_ruleCheck_at_idx" ON "CollectionRowChange"("ruleCheck", "at");

-- AddForeignKey
ALTER TABLE "CollectionRule" ADD CONSTRAINT "CollectionRule_collectionId_fkey" FOREIGN KEY ("collectionId") REFERENCES "Collection"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "CollectionRule" ADD CONSTRAINT "CollectionRule_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "CollectionRuleFire" ADD CONSTRAINT "CollectionRuleFire_ruleId_fkey" FOREIGN KEY ("ruleId") REFERENCES "CollectionRule"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "CollectionRuleFire" ADD CONSTRAINT "CollectionRuleFire_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;
