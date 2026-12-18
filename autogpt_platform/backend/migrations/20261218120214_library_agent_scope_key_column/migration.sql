-- A library entry's scope (its organization and team) as one key, for the
-- keys that will make an entry unique per place. Nullable with no default and
-- read by nothing yet, added the way 20261218120200 explains.
SET LOCAL lock_timeout = '2s';

-- AlterTable
ALTER TABLE "LibraryAgent" ADD COLUMN "scopeKey" TEXT;
