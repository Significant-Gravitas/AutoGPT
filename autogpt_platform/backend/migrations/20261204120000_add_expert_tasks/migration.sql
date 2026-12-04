-- Tasks and the new Home: the task record, its soft links and its append-only
-- event log. Additive only: new enums, tables, indexes and foreign keys from
-- the new tables; nothing on User, ChatSession or Expert changes.

-- CreateEnum
CREATE TYPE "ExpertTaskStatus" AS ENUM ('WORKING', 'NEEDS_YOU', 'SCHEDULED', 'DONE', 'STUCK', 'CANCELLED');

-- CreateEnum
CREATE TYPE "ExpertTaskOrigin" AS ENUM ('TODO_LIST', 'SCHEDULE', 'WAITING', 'HANDOFF', 'STARTER', 'TRACKED');

-- CreateTable
CREATE TABLE "ExpertTask" (
    "id" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "userId" TEXT NOT NULL,
    "expertId" TEXT,
    "sessionId" TEXT NOT NULL,
    "fromSessionId" TEXT,
    "startMessageId" TEXT,
    "startSequence" INTEGER,
    "originRef" TEXT NOT NULL,
    "title" TEXT NOT NULL,
    "status" "ExpertTaskStatus" NOT NULL DEFAULT 'WORKING',
    "origin" "ExpertTaskOrigin" NOT NULL,
    "steps" JSONB NOT NULL DEFAULT '[]',
    "standing" TEXT,
    "waitingOn" TEXT,
    "result" JSONB,
    "nextStep" JSONB,
    "lastSequence" INTEGER NOT NULL DEFAULT 0,
    "skippedAt" TIMESTAMP(3),
    "seenAt" TIMESTAMP(3),
    "finishedAt" TIMESTAMP(3),
    "lastTurnAt" TIMESTAMP(3),
    "version" INTEGER NOT NULL DEFAULT 0,

    CONSTRAINT "ExpertTask_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "ExpertTaskLink" (
    "id" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "taskId" TEXT NOT NULL,
    "kind" TEXT NOT NULL,
    "refId" TEXT NOT NULL,
    "toolCallId" TEXT NOT NULL DEFAULT '',
    "state" TEXT,
    "data" JSONB NOT NULL DEFAULT '{}',

    CONSTRAINT "ExpertTaskLink_pkey" PRIMARY KEY ("id")
);

-- CreateTable
CREATE TABLE "ExpertTaskEvent" (
    "id" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "seq" SERIAL NOT NULL,
    "taskId" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "kind" TEXT NOT NULL,
    "level" INTEGER,
    "turnId" TEXT,
    "data" JSONB NOT NULL DEFAULT '{}',

    CONSTRAINT "ExpertTaskEvent_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE INDEX "ExpertTask_userId_status_updatedAt_idx" ON "ExpertTask"("userId", "status", "updatedAt");

-- CreateIndex
CREATE INDEX "ExpertTask_sessionId_status_idx" ON "ExpertTask"("sessionId", "status");

-- CreateIndex
CREATE INDEX "ExpertTask_fromSessionId_idx" ON "ExpertTask"("fromSessionId");

-- CreateIndex
CREATE UNIQUE INDEX "ExpertTask_sessionId_originRef_key" ON "ExpertTask"("sessionId", "originRef");

-- CreateIndex
CREATE INDEX "ExpertTaskLink_taskId_idx" ON "ExpertTaskLink"("taskId");

-- CreateIndex
CREATE UNIQUE INDEX "ExpertTaskLink_kind_refId_toolCallId_key" ON "ExpertTaskLink"("kind", "refId", "toolCallId");

-- CreateIndex
CREATE INDEX "ExpertTaskEvent_taskId_createdAt_idx" ON "ExpertTaskEvent"("taskId", "createdAt");

-- AddForeignKey
ALTER TABLE "ExpertTask" ADD CONSTRAINT "ExpertTask_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExpertTask" ADD CONSTRAINT "ExpertTask_expertId_fkey" FOREIGN KEY ("expertId") REFERENCES "Expert"("id") ON DELETE SET NULL ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExpertTask" ADD CONSTRAINT "ExpertTask_sessionId_fkey" FOREIGN KEY ("sessionId") REFERENCES "ChatSession"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExpertTaskLink" ADD CONSTRAINT "ExpertTaskLink_taskId_fkey" FOREIGN KEY ("taskId") REFERENCES "ExpertTask"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExpertTaskEvent" ADD CONSTRAINT "ExpertTaskEvent_taskId_fkey" FOREIGN KEY ("taskId") REFERENCES "ExpertTask"("id") ON DELETE CASCADE ON UPDATE CASCADE;

