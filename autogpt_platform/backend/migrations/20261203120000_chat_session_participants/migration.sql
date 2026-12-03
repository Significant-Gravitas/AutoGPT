-- Multiplayer chats: several people in one chat with Otto, each turn run as
-- whoever sent it. Additive only: every existing chat stays a one-person chat
-- (isMultiplayer false, no participant rows), and existing messages keep a
-- NULL author, which means the chat's creator.

ALTER TABLE "ChatSession" ADD COLUMN "isMultiplayer" BOOLEAN NOT NULL DEFAULT false;

ALTER TABLE "ChatMessage" ADD COLUMN "authorUserId" TEXT;

ALTER TABLE "ChatMessage"
    ADD CONSTRAINT "ChatMessage_authorUserId_fkey"
    FOREIGN KEY ("authorUserId") REFERENCES "User"("id")
    ON DELETE SET NULL ON UPDATE CASCADE;

CREATE TYPE "ChatParticipantRole" AS ENUM ('OWNER', 'MEMBER');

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

CREATE UNIQUE INDEX "ChatSessionParticipant_sessionId_userId_key"
    ON "ChatSessionParticipant"("sessionId", "userId");

CREATE INDEX "ChatSessionParticipant_userId_leftAt_idx"
    ON "ChatSessionParticipant"("userId", "leftAt");

ALTER TABLE "ChatSessionParticipant"
    ADD CONSTRAINT "ChatSessionParticipant_sessionId_fkey"
    FOREIGN KEY ("sessionId") REFERENCES "ChatSession"("id")
    ON DELETE CASCADE ON UPDATE CASCADE;

ALTER TABLE "ChatSessionParticipant"
    ADD CONSTRAINT "ChatSessionParticipant_userId_fkey"
    FOREIGN KEY ("userId") REFERENCES "User"("id")
    ON DELETE CASCADE ON UPDATE CASCADE;
