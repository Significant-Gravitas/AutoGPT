-- The organization, team and run an alert comes from. Nullable with no
-- default and read by nothing yet, added the way 20261218120200 explains.
SET LOCAL lock_timeout = '2s';

-- AlterTable
ALTER TABLE "AlertCondition"
ADD COLUMN "organizationId" TEXT,
ADD COLUMN "teamId" TEXT,
ADD COLUMN "sourceGraphExecutionId" TEXT;
