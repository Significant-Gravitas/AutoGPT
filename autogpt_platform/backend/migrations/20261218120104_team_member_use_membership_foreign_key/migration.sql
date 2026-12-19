-- A team use's foreign key to its membership, so the row goes with it.
-- "TeamMember" is the one table in use this migration locks, for as long and
-- in the way 20261218120100 explains.
SET LOCAL lock_timeout = '2s';

-- AddForeignKey
ALTER TABLE "TeamMemberUse" ADD CONSTRAINT "TeamMemberUse_teamId_userId_fkey" FOREIGN KEY ("teamId", "userId") REFERENCES "TeamMember"("teamId", "userId") ON DELETE CASCADE ON UPDATE CASCADE;
