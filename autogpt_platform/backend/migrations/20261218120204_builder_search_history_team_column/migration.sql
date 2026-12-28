-- The team a builder search was made in. Nullable with no default and read by
-- nothing yet, added the way 20261218120200 explains.
SET LOCAL lock_timeout = '2s';

-- AlterTable
ALTER TABLE "BuilderSearchHistory" ADD COLUMN "teamId" TEXT;
