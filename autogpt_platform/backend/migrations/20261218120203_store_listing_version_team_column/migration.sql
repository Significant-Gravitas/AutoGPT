-- The team of a listing version's workflow. Nullable with no default and read
-- by nothing yet, added the way 20261218120200 explains.
SET LOCAL lock_timeout = '2s';

-- AlterTable
ALTER TABLE "StoreListingVersion" ADD COLUMN "teamId" TEXT;
