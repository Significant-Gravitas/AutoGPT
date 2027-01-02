SET LOCAL lock_timeout = '5s';

-- CreateTable
CREATE TABLE "ExpertIdleInstruction" (
    "id" TEXT NOT NULL,
    "createdAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "updatedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "expertId" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "prompt" TEXT,
    "workflowId" TEXT,
    "idleMinutes" INTEGER NOT NULL DEFAULT 60,
    "cooldownMinutes" INTEGER,
    "pausedAt" TIMESTAMP(3),
    "lastRunAt" TIMESTAMP(3),
    "lastRunSessionId" TEXT,
    "lastSkipReason" TEXT,
    "failureStreak" INTEGER NOT NULL DEFAULT 0,

    CONSTRAINT "ExpertIdleInstruction_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "ExpertIdleInstruction_expertId_key" ON "ExpertIdleInstruction"("expertId");

-- CreateIndex
CREATE INDEX "ExpertIdleInstruction_pausedAt_lastRunAt_idx" ON "ExpertIdleInstruction"("pausedAt", "lastRunAt");

-- CreateIndex
CREATE INDEX "ExpertIdleInstruction_userId_idx" ON "ExpertIdleInstruction"("userId");

-- AddForeignKey
ALTER TABLE "ExpertIdleInstruction" ADD CONSTRAINT "ExpertIdleInstruction_expertId_fkey" FOREIGN KEY ("expertId") REFERENCES "Expert"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExpertIdleInstruction" ADD CONSTRAINT "ExpertIdleInstruction_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "ExpertIdleInstruction" ADD CONSTRAINT "ExpertIdleInstruction_workflowId_fkey" FOREIGN KEY ("workflowId") REFERENCES "ExpertWorkflow"("id") ON DELETE SET NULL ON UPDATE CASCADE;
