-- The idle sweep reads the owner's newest message of each of an expert's chats.
-- Without this it walks every row of a chat the owner never wrote in, and each
-- idle run adds such a chat. CONCURRENTLY, alone in its file, as it cannot run
-- inside a transaction.
CREATE INDEX CONCURRENTLY IF NOT EXISTS "ChatMessage_sessionId_sequence_authored_idx" ON "ChatMessage"("sessionId", "sequence") WHERE "authorUserId" IS NOT NULL;
