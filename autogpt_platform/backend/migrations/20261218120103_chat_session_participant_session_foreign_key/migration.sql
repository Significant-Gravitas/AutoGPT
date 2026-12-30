-- The participant's foreign key to its chat. "ChatSession" is the one table
-- in use this migration locks, for as long and in the way 20261218120100
-- explains.
SET LOCAL lock_timeout = '2s';

-- AddForeignKey
ALTER TABLE "ChatSessionParticipant" ADD CONSTRAINT "ChatSessionParticipant_sessionId_fkey" FOREIGN KEY ("sessionId") REFERENCES "ChatSession"("id") ON DELETE CASCADE ON UPDATE CASCADE;
