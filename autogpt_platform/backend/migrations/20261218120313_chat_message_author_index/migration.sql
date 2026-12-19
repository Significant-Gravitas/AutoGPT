-- CreateIndex
-- A person's chat messages, so the foreign key a later migration adds from
-- "authorUserId" to "User" (deleting an account clears it) finds them without
-- scanning every message. Partial: only rows with an author are indexed, and
-- nothing writes one yet, so the index stays empty until something does.
-- schema.prisma can't declare a partial index; this one is named in a comment
-- on ChatMessage there.
-- CONCURRENTLY and alone in its file, as 20261218120300 explains, which also
-- says how to recover from an interrupted build.
CREATE INDEX CONCURRENTLY IF NOT EXISTS "ChatMessage_authorUserId_partial_idx" ON "ChatMessage"("authorUserId") WHERE "authorUserId" IS NOT NULL;
