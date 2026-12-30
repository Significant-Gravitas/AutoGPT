-- The new tables' foreign keys to "User", the one table in use that this
-- migration locks. Adding a foreign key takes a SHARE ROW EXCLUSIVE lock on
-- the table it names: writes to "User" wait for this migration to commit,
-- reads do not. The new tables are empty, so checking each key reads no rows
-- and the lock is held only for the catalog updates.
--
-- A lock "User" can't give within 2 s fails the migration rather than
-- queueing every write to "User" behind a long transaction. The migration is
-- one transaction, so nothing of it stays: mark it rolled back (prisma migrate
-- resolve --rolled-back 20261218120100_new_tables_user_foreign_keys) and
-- deploy again.
SET LOCAL lock_timeout = '2s';

-- AddForeignKey
ALTER TABLE "ChatSessionParticipant" ADD CONSTRAINT "ChatSessionParticipant_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "PersonalMemoryOrganization" ADD CONSTRAINT "PersonalMemoryOrganization_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;

-- AddForeignKey
ALTER TABLE "MemoryScopeRegistry" ADD CONSTRAINT "MemoryScopeRegistry_userId_fkey" FOREIGN KEY ("userId") REFERENCES "User"("id") ON DELETE CASCADE ON UPDATE CASCADE;
