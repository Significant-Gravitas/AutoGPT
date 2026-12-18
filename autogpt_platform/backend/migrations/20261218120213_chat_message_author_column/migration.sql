-- Who sent a chat message, so a chat several people share can say who asked.
-- Nullable with no default and read by nothing yet, added the way
-- 20261218120200 explains.
SET LOCAL lock_timeout = '2s';

-- AlterTable
ALTER TABLE "ChatMessage" ADD COLUMN "authorUserId" TEXT;
