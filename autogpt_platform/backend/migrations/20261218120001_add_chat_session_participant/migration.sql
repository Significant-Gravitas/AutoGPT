-- The people in a chat several people share. Nothing reads or writes this
-- table yet. It only creates things, as 20261218120000 explains; its foreign
-- keys come in 20261218120100 and 20261218120103.

-- CreateEnum
CREATE TYPE "ChatParticipantRole" AS ENUM ('OWNER', 'MEMBER');

-- CreateTable
CREATE TABLE "ChatSessionParticipant" (
    "id" TEXT NOT NULL,
    "sessionId" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "role" "ChatParticipantRole" NOT NULL DEFAULT 'MEMBER',
    "addedByUserId" TEXT,
    "joinedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,
    "leftAt" TIMESTAMP(3),

    CONSTRAINT "ChatSessionParticipant_pkey" PRIMARY KEY ("id")
);

-- CreateIndex
CREATE UNIQUE INDEX "ChatSessionParticipant_sessionId_userId_key" ON "ChatSessionParticipant"("sessionId", "userId");

-- CreateIndex
CREATE INDEX "ChatSessionParticipant_userId_leftAt_idx" ON "ChatSessionParticipant"("userId", "leftAt");
