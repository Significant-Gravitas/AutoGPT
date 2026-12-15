-- When each member last used a team, which orders their teams in the sidebar
-- (`api/features/orgs/team_db.py`). A table of its own, not a column on
-- "TeamMember": every write to a membership row fires
-- a_lock_live_tenancy_change, which takes the organization's exclusive tenancy
-- lock, so recording a use there would wait for every live check in the
-- organization. A row here exists only beside its membership, and is deleted
-- with it.

-- CreateTable
CREATE TABLE "TeamMemberUse" (
    "teamId" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "lastUsedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "TeamMemberUse_pkey" PRIMARY KEY ("teamId","userId")
);

-- AddForeignKey
ALTER TABLE "TeamMemberUse" ADD CONSTRAINT "TeamMemberUse_teamId_userId_fkey" FOREIGN KEY ("teamId", "userId") REFERENCES "TeamMember"("teamId", "userId") ON DELETE CASCADE ON UPDATE CASCADE;
