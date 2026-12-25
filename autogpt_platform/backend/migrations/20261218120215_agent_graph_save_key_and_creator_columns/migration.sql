-- The save that made each workflow version, so a save sent again after its
-- answer was lost can find the version it made instead of adding another; and
-- who saved the version. Nullable with no default and read by nothing yet,
-- added the way 20261218120200 explains.
SET LOCAL lock_timeout = '2s';

-- AlterTable
ALTER TABLE "AgentGraph"
ADD COLUMN "saveKey" TEXT,
ADD COLUMN "createdByUserId" TEXT;
