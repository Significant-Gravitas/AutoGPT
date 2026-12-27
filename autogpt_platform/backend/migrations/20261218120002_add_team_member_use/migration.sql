-- When each member last used a team, which orders their teams in the
-- sidebar. Not a column on "TeamMember", so recording a use never writes the
-- membership row. Nothing reads or writes this table yet. It only creates
-- things, as 20261218120000 explains; its foreign key comes in 20261218120104.

-- CreateTable
CREATE TABLE "TeamMemberUse" (
    "teamId" TEXT NOT NULL,
    "userId" TEXT NOT NULL,
    "lastUsedAt" TIMESTAMP(3) NOT NULL DEFAULT CURRENT_TIMESTAMP,

    CONSTRAINT "TeamMemberUse_pkey" PRIMARY KEY ("teamId","userId")
);
